import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diagnose_dift as d
import numpy as np
import torch


class Predictor:
    def __call__(self, inputs):
        p = inputs["img_sdpt"][0][:, :1]
        return {"roadocc_masks": inputs["img"], "roadwo_masks": p}


class DependencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.meta = {r["patch_id"]: r for r in d.e.official_rows("test")}
        self.m = next(iter(self.meta.values()))

    def test_balanced_donors(self):
        pairs = d.donors(self.meta)
        self.assertEqual(pairs, d.donors(dict(reversed(list(self.meta.items())))))
        for group in ("same", "cross"):
            for k in d.GROUPS[group]:
                self.assertEqual({v[k] for v in pairs.values()}, set(self.meta))
                for name, swap in pairs.items():
                    self.assertNotEqual(name, swap[k])
                    a, b = self.meta[name], self.meta[swap[k]]
                    if group == "same":
                        self.assertEqual(a["scene"], b["scene"])
                    else:
                        self.assertNotEqual(d.e.block_id(a)[0], d.e.block_id(b)[0])

    def test_features(self):
        f = torch.arange(512.).reshape(1, 2, 16, 16)
        p = dict(d.variants(f, "Wuhan20_0", lambda k: -f))
        self.assertEqual(["aligned"] + list(p), d.KEYS)
        self.assertEqual(len(p), 22)
        self.assertEqual(p["shift4_east"][0, 0, 0, 4], 0)
        self.assertTrue(torch.equal(p["mean"], f.mean((2, 3), keepdim=True).expand_as(f)))
        self.assertFalse(p["zero"].any())
        for k in d.GROUPS["shuffle"]:
            self.assertTrue(torch.equal(p[k].flatten(2).sort().values, f.flatten(2)))
            self.assertTrue(torch.all(p[k][:, 1] - p[k][:, 0] == 256))
            self.assertFalse(torch.equal(f, p[k]))

    def test_tile_and_paired_statistics(self):
        y = np.zeros((128, 128), dtype=np.int64)
        y[60:68, 10:118] = 1
        y[60:68, 50:78] = 2
        image = torch.zeros(1, 3, 128, 128)
        f = torch.tensor(y > 0).float()[None, None]
        sig = d.fingerprint(np.zeros_like(y), y > 0, y, f.numpy())
        t, rows, cnt = d.run_tile(Predictor(), image, f, y, self.m, lambda k: f, sig)
        self.assertEqual(len(rows), 1)
        r, table = d.summarize([t], rows, cnt)
        self.assertEqual(len(table), 8)
        self.assertEqual(r["groups"]["zero"]["F"]["delta_pp"], 100)
        self.assertEqual(r["groups"]["cross"]["F"]["delta_pp"], 0)
        self.assertEqual(r["groups"]["zero"]["abs_prob_change_pp"]["occ"], 100)
        self.assertEqual(r["groups"]["aligned"]["B"]["pixel_pct"]["f1"], 100)
        self.assertIsNone(r["groups"]["zero"]["F"]["ci95_pp"])
        self.assertEqual(d.intervals(rows+[dict(rows[0], x=99999)], "F_")["zero"], [100, 100])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"part.json"
            d.write(path, [t, rows, cnt])
            self.assertEqual(d.read(path), [t, rows, cnt])
            d.write(path, r)
            self.assertEqual(d.read(path), r)
        with self.assertRaisesRegex(RuntimeError, "drift"):
            d.run_tile(Predictor(), image, f, y, self.m, lambda k: f, "bad")

    def test_bootstrap_and_flips(self):
        r = dict(self.m, F_aligned=1, **{"F_"+k: int(k != "shuffle_197") for k in d.GROUPS["shuffle"]})
        out = d.stats([r], d.GROUPS["shuffle"], "F_")
        self.assertEqual((out["delta_pp"], out["wins"], out["changed_gaps"]), (25, 1, 1))
        self.assertIsNone(d.stats([], [], "B_")["rate_pct"])

    def test_preflight(self):
        x = torch.zeros(1, 3, 2, 2)
        f = torch.zeros(1, 1, 2, 2)
        loader = [({"img": x, "img_sdpt": [f]}, {"label": f.long()})]
        ref = dict(confusion_matrix=[[4,0,0],[0,0,0],[0,0,0]],
                   complete_road_confusion_matrix=[[4,0],[0,0]])
        with patch.object(torch.Tensor, "cuda", lambda self: self):
            self.assertEqual(len(d.verify(loader, Predictor(), ref)), 1)
            ref["confusion_matrix"][0][0] = 3
            with self.assertRaisesRegex(RuntimeError, "E01 mismatch"):
                d.verify(loader, Predictor(), ref)


if __name__ == "__main__":
    unittest.main()
