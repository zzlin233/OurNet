"""Compare saved E01 matrices offline. Optional one-condition deterministic replay."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(result, reference):
    exact = True
    for key, n in (("confusion_matrix", 3), ("complete_road_confusion_matrix", 2)):
        a, b = result[key], reference[key]
        for matrix in (a, b):
            if (len(matrix) != n or any(len(row) != n for row in matrix)
                    or sum(map(sum, matrix)) != reference["num_pixels"]):
                raise ValueError("Unexpected shape or pixel count: " + key)
        delta = [[x-y for x, y in zip(i, j)] for i, j in zip(a, b)]
        print(key, "E01 minus reference:", delta)
        if any(map(sum, delta)):
            raise ValueError("GT counts differ. Check labels and manifest before replay.")
        print("Minimum changed predictions:", sum(abs(x) for row in delta for x in row)//2)
        for i in range(1, n):
            def f1(m):
                d = sum(m[i]) + sum(r[i] for r in m)
                return 200*m[i][i]/d if d else None
            if None not in (f1(a), f1(b)):
                print("class", i, "F1 difference (pp):", round(f1(a)-f1(b), 9))
        exact &= a == b
    return exact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=Path("outputs/e01_alignment/summary.json"))
    p.add_argument("--reference", type=Path, default=Path("outputs/ourset2_official_seed197_test/metrics.json"))
    p.add_argument("--replay", action="store_true", help="Run evaluate.py with E01 backend settings")
    p.add_argument("--output", type=Path, default=Path("outputs/e01_replay"))
    args = p.parse_args()
    a, b = [json.loads(path.read_text(encoding="utf-8")) for path in (args.summary, args.reference)]
    if digest(args.reference) != a["reference_sha256"] or a["manifest_sha256"] != b["manifest_sha256"]:
        raise ValueError("Reference or manifest hash mismatch. Use the original files.")
    print("Torch E01 / reference:", a["torch_version"], b["torch_version"])
    print("Original exact match:", compare(a, b))
    if not args.replay:
        return
    if digest(b["checkpoint"]) != a["checkpoint_sha256"] or digest(b["manifest"]) != a["manifest_sha256"]:
        raise ValueError("Checkpoint or manifest changed since E01.")
    import torch
    import evaluate
    if str(torch.__version__) != a["torch_version"]:
        raise ValueError("Use the original E01 torch environment.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    replay = evaluate.main(["--manifest", b["manifest"], "--checkpoint", b["checkpoint"],
                            "--batch-size", str(b["batch_size"]), "--expected-samples", "1994",
                            "--output", str(args.output), "--device", "cuda"])
    print("Comparing E01 against deterministic replay")
    if not compare(a, replay):
        raise SystemExit("Replay differs. Keep E01 quarantined.")
    print("E01 aligned matrices verified against deterministic replay. Original records unchanged.")


if __name__ == "__main__":
    main()
