"""E01: fixed-checkpoint, paired DIFT alignment diagnostic for OurSet-2."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from tools.ourset_protocol import official_rows, validate_manifest


SHIFTS = dict(aligned=(0, 0), north=(-1, 0), south=(1, 0), west=(0, -1), east=(0, 1))
OFF = tuple(SHIFTS)[1:]
EIGHT = np.ones((3, 3), dtype=bool)
FOUR = ndi.generate_binary_structure(2, 1)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_id(row):
    scene = row["scene"]
    city = "Wuhan" if scene.startswith("Wuhan") else scene
    return city, int(row["x"]) // 2048, int(row["y"]) // 2048


def find_gaps(y, counts):
    """Select using GT alone. Never take a detour via the rest of the tile."""
    components, n = ndi.label(y == 2, EIGHT)
    visible, _ = ndi.label(y == 1, EIGHT)
    counts["all"] += n
    for number, box in enumerate(ndi.find_objects(components), 1):
        if any(s.start < 32 or s.stop > size - 32 for s, size in zip(box, y.shape)):
            counts["border"] += 1
            continue
        crop = tuple(slice(s.start - 1, s.stop + 1) for s in box)
        gap = components[crop] == number
        ring = ndi.binary_dilation(gap, EIGHT) & (visible[crop] > 0)
        ids = np.unique(visible[crop][ring])
        if len(ids) != 2:
            counts["other_than_two_visible_components"] += 1
            continue
        a, b = [ring & (visible[crop] == k) for k in ids]
        if min(a.sum(), b.sum()) < 3 or any(ndi.label(m, EIGHT)[1] != 1 for m in (a, b)):
            counts["small_or_fragmented_contact"] += 1
            continue
        span = float(np.linalg.norm(np.argwhere(a).mean(0) - np.argwhere(b).mean(0)))
        if span < 8:
            counts["span_below_8"] += 1
            continue
        counts["eligible"] += 1
        yield number, crop, gap, a, b, span


def bridge(mask, gap, a, b, structure=EIGHT):
    """An occupied gap component must touch predicted road on BOTH visible contacts."""
    parts, n = ndi.label(mask & gap, structure)
    if not n:
        return 0
    hits = []
    for side in (a, b):
        adjacent = ndi.binary_dilation(side & mask, structure) & gap
        hits.append(set(parts[adjacent]) - {0})
    return int(bool(hits[0] & hits[1]))


def measure_tile(y, classes, binary, meta, counts, prob_change=None):
    semantic = classes > 0
    masks = {"C": semantic}
    for k, pred in binary.items():
        masks["B_" + k] = pred
        masks["F_" + k] = pred | semantic
    occ = y == 2
    vis = y == 1
    bg = y == 0
    near = ndi.maximum_filter(occ, size=17) & bg
    tile = dict(meta, occ=int(occ.sum()), vis=int(vis.sum()), bg=int(bg.sum()),
                near_bg=int(near.sum()), occ_as_vis=int((occ & (classes == 1)).sum()),
                occ_as_bg=int((occ & ~semantic).sum()))
    if prob_change is not None:
        for key, region in (("vis", vis), ("occ", occ), ("bg", bg)):
            tile["abs_change_" + key] = float(prob_change[region].sum(dtype=np.float64))
    for key, mask in masks.items():
        for group, region in [("occ", occ), ("vis", vis), ("bg", bg), ("near_bg", near)]:
            tile[key + "_" + group] = int((mask & region).sum())
    rows = []
    for number, crop, gap, a, b, span in find_gaps(y, counts):
        row = dict(meta, component=number, top=crop[0].start + 1, left=crop[1].start + 1,
                   area=int(gap.sum()), span_px=span)
        for key, mask in masks.items():
            row[key] = bridge(mask[crop], gap, a, b)
            if key.startswith("F_"):
                row["four_" + key] = bridge(mask[crop], gap, a, b, FOUR)
        rows.append(row)
    tile["gaps"] = len(rows)
    return tile, rows


def paired(rows, prefix):
    if not rows:
        return {"n": 0, "delta_pp": None, "ci95_pp": None}
    x = np.array([[r[prefix + k] for k in SHIFTS] for r in rows], dtype=float)
    diff = x[:, 0] - x[:, 1:].mean(axis=1)
    return dict(n=len(rows), aligned_pct=100 * x[:, 0].mean(),
                shifted_pct=100 * x[:, 1:].mean(), delta_pp=100 * diff.mean(),
                wins_pct=100 * np.maximum(diff, 0).mean(),
                losses_pct=100 * np.maximum(-diff, 0).mean(),
                by_direction_pct={k: 100 * col.mean() for k, col in zip(SHIFTS, x.T)})


def bootstrap(rows, repetitions=2000):
    """Paired block resampling within cities. Keep whole gaps and Wuhan dates together."""
    grouped = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    for r in rows:
        city, x, y = block_id(r)
        d = r["F_aligned"] - sum(r["F_" + k] for k in OFF) / len(OFF)
        grouped[city][x, y] += (d, 1)
    n = sum(map(len, grouped.values()))
    if n < 2 or all(len(g) == 1 for g in grouped.values()):
        return n, None
    rng = np.random.default_rng(197)
    total = np.zeros((repetitions, 2))
    for city in sorted(grouped):
        blocks = grouped[city]
        values = np.array([blocks[b] for b in sorted(blocks)])
        idx = rng.integers(len(values), size=(repetitions, len(values)))
        total += values[idx].sum(axis=1)
    return n, np.percentile(100 * total[:, 0] / total[:, 1], [2.5, 97.5]).tolist()


def summarize(tiles, rows, counts):
    def ratio(n, d):
        return 100 * n / d if d else None

    totals = {k: sum(t[k] for t in tiles) for k in tiles[0] if k not in
              ("patch_id", "scene", "split", "x", "y")}
    pixel = {}
    for name in ["C"] + [p + k for p in ("B_", "F_") for k in SHIFTS]:
        tp = totals[name + "_vis"] + totals[name + "_occ"]
        fp = totals[name + "_bg"]
        pixel[name] = {region + "_pct": ratio(totals[name + "_" + region], totals[region])
                       for region in ("occ", "vis", "bg", "near_bg")}
        pixel[name].update(precision_pct=ratio(tp, tp + fp),
                           f1_pct=ratio(2 * tp, tp + fp + totals["occ"] + totals["vis"]))
    missed = totals["occ_as_vis"] + totals["occ_as_bg"]
    rescued = totals["F_aligned_occ"] - totals["C_occ"]
    primary = paired(rows, "F_")
    primary["blocks"], primary["ci95_pp"] = bootstrap(rows)
    primary["tiles"] = sum(t["gaps"] > 0 for t in tiles)
    deltas = {}
    for p in ("B_", "F_"):
        deltas[p[0]] = {}
        for k, orig in pixel[p + "aligned"].items():
            others = [pixel[p + s][k] for s in OFF]
            deltas[p[0]][k] = (orig - sum(others) / len(OFF)
                               if orig is not None and None not in others else None)
        # Compare visible/occluded sensitivity within tiles, not between different cities.
        contrasts = []
        for t in tiles:
            if not (t["occ"] and t["vis"]):
                continue
            def delta(group):
                off = sum(t[p + s + "_" + group] for s in OFF) / len(OFF)
                return 100 * (t[p + "aligned_" + group] - off) / t[group]
            contrasts.append(delta("occ") - delta("vis"))
        deltas[p[0]]["within_tile_occ_minus_vis"] = np.mean(contrasts) if contrasts else None
        deltas[p[0]]["mixed_tiles_n"] = len(contrasts)
    change = {k: ratio(totals["abs_change_" + k], totals[k]) for k in ("occ", "vis", "bg")
              if "abs_change_" + k in totals}
    return dict(primary=primary, binary=paired(rows, "B_"), binary_mean_abs_prob_change_pp=change,
                semantic_bridge_pct=ratio(sum(r["C"] for r in rows), len(rows)),
                semantic_disconnected=paired([r for r in rows if not r["C"]], "F_"),
                pixel_aligned_minus_shifted_pp=deltas,
                four_neighbor=paired(rows, "four_F_"), selection=dict(counts),
                occ_class_misses=dict(total=missed, called_visible=totals["occ_as_vis"],
                                      recovered_by_binary=rescued,
                                      still_background=totals["occ_as_bg"] - rescued),
                or_added_pixels={group: totals["F_aligned_" + group] - totals["C_" + group]
                                 for group in ("vis", "occ", "bg")},
                pixel=pixel, by_scene={s: paired([r for r in rows if r["scene"] == s], "F_")
                                       for s in sorted({t["scene"] for t in tiles})},
                by_span={str(lo): paired([r for r in rows if lo <= r["span_px"] < hi], "F_")
                         for lo, hi in [(8, 32), (32, 64), (64, np.inf)]})


def forward_conditions(model, image, feature):
    import torch
    base = None
    binary = {}
    for name, shift in SHIFTS.items():
        f = feature if name == "aligned" else torch.roll(feature, shift, dims=(-2, -1))
        out = model({"img": image, "img_sdpt": [f]})
        logits, prob = out["roadocc_masks"], out["roadwo_masks"]
        if not torch.isfinite(logits).all() or not torch.isfinite(prob).all():
            raise ValueError("Nonfinite output")
        if base is None:
            base = logits.clone()
            aligned = prob[:, 0].clone()
            change = torch.zeros_like(aligned)
        elif not torch.equal(base, logits):
            raise RuntimeError("Classification logits changed. Check determinism and model paths.")
        else:
            change += (aligned - prob[:, 0]).abs() / len(OFF)
        binary[name] = (prob[:, 0] >= .5).cpu().numpy()
    return base.argmax(1).cpu().numpy(), binary, change.cpu().numpy()


def dump_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/ourset/test_ourset2.jsonl"))
    parser.add_argument("--reference", type=Path,
                        default=Path("outputs/ourset2_official_seed197_test/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/e01_alignment"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    checkpoint = Path(ref["checkpoint"])
    manifest_hash = sha256(args.manifest)
    if (ref["manifest_sha256"] != manifest_hash or ref["num_samples"] != 1994
            or ref["num_classes"] != 3 or ref["num_pixels"] != 1994 * 512 ** 2):
        raise ValueError("Reference does not match the full OurSet-2 test protocol")
    records = validate_manifest(args.manifest, "test")
    metadata = {r["patch_id"]: r for r in official_rows("test")}
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from ournet import OurNet
    from ournet.data import RoadDataset

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state.get("config", {})
    if (state.get("epoch") != 100 or cfg.get("protocol") != "official-ourset2"
            or cfg.get("seed") != 197 or cfg.get("checkpoint_selection") != "final"):
        raise ValueError("Expected the reproduced official seed197 epoch 100 checkpoint")
    model = OurNet(3)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval().to("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dataset = RoadDataset(args.manifest, 3)
    loader = DataLoader(dataset, batch_size=ref["batch_size"], shuffle=False, num_workers=args.workers)
    tiles, gaps, counts = [], [], Counter()
    cm, fused = np.zeros((3, 3), dtype=np.int64), np.zeros((2, 2), dtype=np.int64)
    with torch.inference_mode():
        for inputs, targets in tqdm(loader, desc="E01"):
            classes, binary, change = forward_conditions(
                model, inputs["img"].cuda(), inputs["img_sdpt"][0].cuda())
            for i, y in enumerate(targets["label"][:, 0].numpy()):
                key = Path(records[len(tiles)]["image"]).stem
                heads = {k: v[i] for k, v in binary.items()}
                full = (classes[i] > 0) | heads["aligned"]
                cm += np.bincount((3 * y + classes[i]).ravel(), minlength=9).reshape(3, 3)
                fused += np.bincount((2 * (y > 0) + full).ravel(), minlength=4).reshape(2, 2)
                tile, rows = measure_tile(y, classes[i], heads, metadata[key], counts, change[i])
                tiles.append(tile)
                gaps.extend(rows)
    match = (len(tiles) == 1994 and cm.tolist() == ref["confusion_matrix"]
             and fused.tolist() == ref["complete_road_confusion_matrix"])
    report = summarize(tiles, gaps, counts)
    report.update(reference_exact_match=match, confusion_matrix=cm.tolist(),
                  training_commit=cfg.get("git_commit"), evaluation_commit=ref.get("evaluation_git_commit"),
                  train_manifest_sha256=cfg.get("train_manifest_sha256"),
                  complete_road_confusion_matrix=fused.tolist(), checkpoint=str(checkpoint),
                  checkpoint_sha256=sha256(checkpoint), manifest_sha256=manifest_hash,
                  script_sha256=sha256(__file__), reference_sha256=sha256(args.reference),
                  torch_version=str(torch.__version__), shifts_yx=SHIFTS)
    args.output.mkdir(parents=True, exist_ok=True)
    dump_csv(args.output / "tiles.csv", tiles)
    dump_csv(args.output / "gaps.csv", gaps)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
    if not match:
        raise RuntimeError("Quarantine results: baseline matrices differ. Check summary.json and reference.")
    print("Reference matched. Primary result:", report["primary"])


if __name__ == "__main__":
    main()
