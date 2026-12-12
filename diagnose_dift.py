"""E02: paired interventions on cached OurSet-2 features. Run from repository root."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import diagnose_gaps as e

SEEDS = (197, 198, 199, 200)
TEST_COUNT = 1994
GROUPS = {"aligned": ["aligned"],
          **{f"shift{d}": [f"shift{d}_{k}" for k in e.OFF] for d in (1, 4)},
          "shuffle": [f"shuffle_{s}" for s in SEEDS],
          "mean": ["mean"],
          **{g: [f"{g}_{s}" for s in SEEDS] for g in ("same", "cross")},
          "zero": ["zero"]}
KEYS = [k for names in GROUPS.values() for k in names]


def donors(meta):
    """One-to-one permutations on sorted IDs, independent of loader order."""
    scenes, cities = defaultdict(list), defaultdict(list)
    for name in sorted(meta):
        scenes[meta[name]["scene"]].append(name)
        cities[e.block_id(meta[name])[0]].append(name)
    largest = max(map(len, cities.values()))
    if 2 * largest > len(meta) or min(map(len, scenes.values())) < 2:
        raise ValueError("No balanced donor assignment possible")
    out = {k: {} for k in meta}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for values in scenes.values():
            order = list(values)
            rng.shuffle(order)
            for name, other in zip(order, order[1:] + order[:1]):
                out[name][f"same_{seed}"] = other
        order = []
        for city in rng.permutation(sorted(cities)):
            part = list(cities[city])
            rng.shuffle(part)
            order.extend(part)
        offset = int(rng.integers(largest, len(order) - largest + 1))
        for name, other in zip(order, order[offset:] + order[:offset]):
            out[name][f"cross_{seed}"] = other
    return out


def variants(f, name, get_other):
    import torch
    for d in (1, 4):
        for k in e.OFF:
            yield f"shift{d}_{k}", torch.roll(f, tuple(d*i for i in e.SHIFTS[k]), (-2, -1))
    for seed in SEEDS:
        raw = hashlib.sha256(f"{name}/{seed}".encode()).digest()[:8]
        idx = np.random.default_rng(int.from_bytes(raw, "big")).permutation(f.size(-1)*f.size(-2))
        yield f"shuffle_{seed}", f.flatten(2).index_select(2, torch.as_tensor(idx, device=f.device)).view_as(f)
    yield "mean", f.mean((-1, -2), keepdim=True).expand_as(f).contiguous()
    for g in ("same", "cross"):
        for k in GROUPS[g]:
            yield k, get_other(k)
    yield "zero", torch.zeros_like(f)


def predict(model, image, f):
    import torch
    out = model({"img": image, "img_sdpt": [f]})
    logits, prob = out["roadocc_masks"], out["roadwo_masks"][0, 0]
    if not torch.isfinite(logits).all() or not torch.isfinite(prob).all():
        raise RuntimeError("Nonfinite prediction")
    return logits, prob


def fingerprint(c, b, y, f):
    h = hashlib.sha256()
    for a in (c, b, y, f):
        h.update(a.tobytes())
    return h.hexdigest()


def run_tile(model, image, f, y, meta, get_other, expected):
    import torch
    logits, base = predict(model, image, f)
    c = logits.argmax(1)[0].cpu().numpy()
    masks = {"aligned": (base >= .5).cpu().numpy()}
    if fingerprint(c, masks["aligned"], y, f.cpu().numpy()) != expected:
        raise RuntimeError("Aligned replay drift: " + meta["patch_id"])
    changes = {}
    regions = {"occ": y == 2, "vis": y == 1, "bg": y == 0}
    for key, feature in variants(f, meta["patch_id"], get_other):
        check, p = predict(model, image, feature)
        if not torch.equal(check, logits):
            raise RuntimeError("Semantic logits changed: " + key)
        masks[key] = (p >= .5).cpu().numpy()
        diff = (p - base).abs().cpu().numpy()
        for region, mask in regions.items():
            changes[key + "_abs_" + region] = float(diff[mask].sum(dtype=np.float64))
    counts = Counter()
    tile, gaps = e.measure_tile(y, c, masks, meta, counts)
    tile.update(changes)
    return tile, gaps, counts


def pct(a, b):
    return 100 * float(a) / b if b else None


def stats(rows, keys, prefix):
    if not rows:
        return {"n": 0, "delta_pp": None, "rate_pct": None}
    base = np.array([r[prefix+"aligned"] for r in rows])
    x = np.array([[r[prefix+k] for k in keys] for r in rows])
    d = base[:, None] - x
    return dict(n=len(rows), rate_pct=100*x.mean(), delta_pp=100*d.mean(),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), pairs=int(d.size),
                changed_gaps=int(np.any(d != 0, axis=1).sum()),
                per_run_pct=dict(zip(keys, 100*x.mean(0))))


def intervals(rows, prefix):
    # Resample blocks, never count directions or seeds as separate gaps.
    blocks = defaultdict(lambda: defaultdict(list))
    for r in rows:
        city, x, y = e.block_id(r)
        blocks[city][x, y].append([r[prefix+"aligned"] - sum(r[prefix+k] for k in names)/len(names)
                                   for names in GROUPS.values()] + [1])
    if not any(len(b) > 1 for b in blocks.values()):
        return dict.fromkeys(GROUPS)
    rng = np.random.default_rng(197)
    total = np.zeros((2000, len(GROUPS)+1))
    for city in sorted(blocks):
        b = blocks[city]
        a = np.array([np.sum(b[k], axis=0) for k in sorted(b)])
        for start in range(0, 2000, 100):
            ids = rng.integers(len(a), size=(100, len(a)))
            total[start:start+100] += a[ids].sum(axis=1)
    ci = np.percentile(100*total[:, :-1]/total[:, -1:], [2.5, 97.5], axis=0)
    return dict(zip(GROUPS, ci.T.tolist()))


def summarize(tiles, gaps, counts):
    total = Counter()
    for t in tiles:
        total.update({k: v for k, v in t.items() if isinstance(v, (int, float))})

    def pixel(key):
        occ, vis, fp, near = [total[key+"_"+k] for k in ("occ", "vis", "bg", "near_bg")]
        tp = occ + vis
        return dict(occ_recall=pct(occ, total["occ"]), vis_recall=pct(vis, total["vis"]),
                    bg_fpr=pct(fp, total["bg"]), near_bg_fpr=pct(near, total["near_bg"]),
                    precision=pct(tp, tp+fp), f1=pct(2*tp, tp+fp+total["vis"]+total["occ"]))

    def mean(values):
        return float(np.mean(values)) if None not in values else None

    groups, table = {}, []
    ci = {p: intervals(gaps, p+"_") for p in ("B", "F")}
    missing = [r for r in gaps if not r["C"]]
    for group, keys in GROUPS.items():
        record = {}
        for head in ("B", "F"):
            runs = {k: pixel(head+"_"+k) for k in keys}
            scores = {m: mean([v[m] for v in runs.values()]) for m in runs[keys[0]]}
            base = pixel(head+"_aligned")
            delta = {m: base[m]-v if v is not None and base[m] is not None else None
                     for m, v in scores.items()}
            record[head] = dict(**stats(gaps, keys, head+"_"), ci95_pp=ci[head][group],
                                pixel_pct=scores, pixel_delta_pp=delta, pixel_runs_pct=runs)
        record["abs_prob_change_pp"] = {r: pct(sum(total[k+"_abs_"+r] for k in keys),
                                             len(keys)*total[r]) for r in ("occ", "vis", "bg")}
        record["semantic_disconnected"] = stats(missing, keys, "F_")
        record["four_neighbor"] = stats(gaps, keys, "four_F_")
        record["by_scene"] = {s: stats([r for r in gaps if r["scene"] == s], keys, "F_")
                              for s in sorted({t["scene"] for t in tiles})}
        record["by_span"] = {str(lo): stats([r for r in gaps if lo <= r["span_px"] < hi], keys, "F_")
                             for lo, hi in ((8, 32), (32, 64), (64, np.inf))}
        groups[group] = record
        b, f = record["B"], record["F"]
        low, high = f["ci95_pp"] or [None, None]
        table.append(dict(group=group, B_grr=b["rate_pct"], B_delta_pp=b["delta_pp"],
                          F_grr=f["rate_pct"], F_delta_pp=f["delta_pp"], low=low, high=high,
                          changed_gaps=f.get("changed_gaps"), **f["pixel_pct"],
                          abs_occ_pp=record["abs_prob_change_pp"]["occ"]))
    return dict(tiles=len(tiles), selection=dict(counts), blocks=len({e.block_id(r) for r in gaps}),
                C_grr=pct(sum(r["C"] for r in gaps), len(gaps)), C_pixel_pct=pixel("C"),
                primary="shuffle.F.delta_pp (aligned minus intervention)", groups=groups), table


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(loader, model, ref):
    from tqdm import tqdm
    cm = np.zeros((3, 3), dtype=np.int64)
    fm = np.zeros((2, 2), dtype=np.int64)
    signatures = []
    for inputs, targets in tqdm(loader, desc="Verify aligned"):
        f = inputs["img_sdpt"][0]
        logits, prob = predict(model, inputs["img"].cuda(), f.cuda())
        c = logits.argmax(1)[0].cpu().numpy()
        b = (prob >= .5).cpu().numpy()
        y = targets["label"][0, 0].numpy()
        signatures.append(fingerprint(c, b, y, f.numpy()))
        cm += np.bincount((3*y+c).ravel(), minlength=9).reshape(3, 3)
        fm += np.bincount((2*(y > 0)+((c > 0) | b)).ravel(), minlength=4).reshape(2, 2)
    if cm.tolist() != ref["confusion_matrix"] or fm.tolist() != ref["complete_road_confusion_matrix"]:
        raise RuntimeError(f"E01 mismatch before interventions: {cm.tolist()}, {fm.tolist()}")
    return signatures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/ourset/test_ourset2.jsonl"))
    parser.add_argument("--e01", type=Path, default=Path("outputs/e01_alignment/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/e02_dependency"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm
    from ournet import OurNet
    from ournet.data import RoadDataset, load_feature

    ref = read(args.e01)
    ckpt = Path(ref["checkpoint"])
    records = e.validate_manifest(args.manifest, "test")
    meta = {r["patch_id"]: r for r in e.official_rows("test")}
    ids = [Path(r["image"]).stem for r in records]
    paths = {name: args.manifest.parent / r["feature"] for name, r in zip(ids, records)}
    out = args.output
    if out.exists() and any(out.iterdir()) and not args.resume:
        parser.error("Use --resume or a new output directory")
    for k, path in (("checkpoint_sha256", ckpt), ("manifest_sha256", args.manifest),
                    ("script_sha256", e.__file__)):
        if e.sha256(path) != ref[k]:
            raise ValueError("E01 hash mismatch: " + k)
    if len(ids) != TEST_COUNT or str(torch.__version__) != ref["torch_version"]:
        raise ValueError("Expected E01 environment and full test split")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    plan = donors(meta)
    config = dict(sha256=e.sha256(__file__), e01_sha256=e.sha256(args.e01),
                  model_sha256=e.sha256(Path(__file__).parent/"ournet/model.py"),
                  torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                  cudnn=torch.backends.cudnn.version(), seeds=list(SEEDS), groups=GROUPS,
                  checkpoint_sha256=ref["checkpoint_sha256"], manifest_sha256=ref["manifest_sha256"],
                  original_reference_exact_match=ref["reference_exact_match"])
    out.mkdir(parents=True, exist_ok=True)
    cfg = out/"config.json"
    if cfg.exists():
        if read(cfg) != config:
            raise ValueError("Resume configuration changed; use a new output directory")
    elif any(out.iterdir()):
        raise ValueError("Unknown output directory")
    else:
        write(cfg, config)
    dataset = RoadDataset(args.manifest, 3)
    model = OurNet(3)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval().cuda()
    with torch.inference_mode():
        signatures = verify(DataLoader(dataset, batch_size=1, num_workers=args.workers), model, ref)
        proof = out/"verified.json"
        if proof.exists() and read(proof) != signatures:
            raise ValueError("Inputs or predictions changed since previous run")
        write(proof, signatures)
        print("Aligned predictions match E01 matrices. Original E01 vs evaluate.py exact match:",
              ref["reference_exact_match"], flush=True)
        if args.verify_only:
            return
        e.dump_csv(out/"donors.csv", [dict(patch_id=k, **plan[k]) for k in ids])
        parts = out/"parts"
        parts.mkdir(exist_ok=True)
        indices = [i for i in range(len(ids)) if not (parts/f"{i:04}.json").exists()]
        loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=args.workers)
        for position, (inputs, targets) in enumerate(tqdm(loader, desc="E02")):
            i = indices[position]
            name = ids[i]
            def other(key):
                return load_feature(paths[plan[name][key]]).unsqueeze(0).cuda()
            result = run_tile(model, inputs["img"].cuda(), inputs["img_sdpt"][0].cuda(),
                              targets["label"][0, 0].numpy(), meta[name], other, signatures[i])
            write(parts/f"{i:04}.json", result)
    tiles, gaps, counts = [], [], Counter()
    for i, name in enumerate(ids):
        t, rows, count = read(parts/f"{i:04}.json")
        if t["patch_id"] != name or t["gaps"] != len(rows):
            raise ValueError("Invalid part: " + name)
        tiles.append(t)
        gaps.extend(rows)
        counts.update(count)
    report, table = summarize(tiles, gaps, counts)
    if (dict(counts) != ref["selection"] or len(gaps) != ref["primary"]["n"]
            or not np.isclose(report["groups"]["aligned"]["F"]["rate_pct"],
                              ref["primary"]["aligned_pct"], rtol=0, atol=1e-9)
            or not np.isclose(report["groups"]["shift1"]["F"]["delta_pp"],
                              ref["primary"]["delta_pp"], rtol=0, atol=1e-9)):
        raise RuntimeError("Gap cohort or shift1 does not reproduce E01. Inspect parts.")
    e.dump_csv(out/"tiles.csv", tiles)
    e.dump_csv(out/"gaps.csv", gaps)
    e.dump_csv(out/"results.csv", table)
    write(out/"summary.json", dict(report, config=config, e01_matched=True))
    print("Completed:", out/"results.csv", "shuffle F delta pp:", report["groups"]["shuffle"]["F"]["delta_pp"])


if __name__ == "__main__":
    main()
