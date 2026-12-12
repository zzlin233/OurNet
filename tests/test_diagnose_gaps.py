import json
import unittest
from collections import Counter

import numpy as np

import diagnose_gaps as e


def fixture():
    y = np.zeros((128, 128), dtype=np.int64)
    y[60:68, 12:116] = 1
    y[60:68, 52:76] = 2
    return y


def meta(x=0):
    return dict(patch_id="Wuhan13_1", x=x, y=0, scene="Wuhan13", split="test")


class GapTests(unittest.TestCase):
    def test_gaps_require_two_visible_components_and_no_frame(self):
        y = fixture()
        self.assertEqual(len(list(e.find_gaps(y, Counter()))), 1)
        for bad in (np.roll(y, 50, axis=0), np.where(y == 1, 0, y)):
            self.assertFalse(list(e.find_gaps(bad, Counter())))
        y[20:61, 64] = 1
        self.assertFalse(list(e.find_gaps(y, Counter())))

    def test_no_credit_for_detours_or_missing_contact(self):
        y = fixture()
        _, crop, g, a, b, _ = next(e.find_gaps(y, Counter()))
        mask = np.ones_like(g)
        self.assertTrue(e.bridge(mask, g, a, b))
        mask[1:-1, 10] = False
        self.assertFalse(e.bridge(mask, g, a, b))
        self.assertFalse(e.bridge(~a, g, a, b))

    def test_diagonal_sensitivity(self):
        g = np.eye(5, dtype=bool)
        a, b = np.zeros_like(g), np.zeros_like(g)
        a[0, 0] = b[-1, -1] = True
        m = g.copy()
        g &= ~(a | b)
        self.assertEqual(e.bridge(m, g, a, b), 1)
        self.assertEqual(e.bridge(m, g, a, b, e.FOUR), 0)

    def test_fusion_rescue_and_errors(self):
        y = fixture()
        classes = np.where(y == 2, 0, y)
        classes[60, 52] = 1
        binary = {k: np.zeros_like(y, dtype=bool) for k in e.SHIFTS}
        for k in ("aligned", "west"):
            binary[k][y == 2] = True
        binary["aligned"][59, 52] = True
        counts = Counter()
        t, r = e.measure_tile(y, classes, binary, meta(), counts, np.full(y.shape, .125))
        report = e.summarize([t], r, counts)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["primary"]["delta_pp"], 75)
        self.assertEqual(report["binary_mean_abs_prob_change_pp"]["occ"], 12.5)
        self.assertEqual(report["pixel_aligned_minus_shifted_pp"]["F"]["mixed_tiles_n"], 1)
        self.assertEqual(report["binary"]["delta_pp"], 0)
        self.assertEqual(report["occ_class_misses"], dict(total=192, called_visible=1,
                         recovered_by_binary=191, still_background=0))
        self.assertEqual(report["or_added_pixels"], dict(vis=0, occ=191, bg=1))
        self.assertEqual(t["F_aligned_near_bg"], 1)
        self.assertIsNone(report["primary"]["ci95_pp"])

    def test_empty_tile(self):
        y = np.zeros_like(fixture())
        t, r = e.measure_tile(y, y, {k: y > 0 for k in e.SHIFTS}, meta(), Counter())
        report = e.summarize([t], r, Counter())
        self.assertIsNone(report["primary"]["delta_pp"])
        self.assertIsNone(report["pixel"]["F_aligned"]["occ_pct"])
        json.dumps(report, allow_nan=False)

    def test_bootstrap_is_paired_and_groups_wuhan_dates(self):
        rows = []
        for x in (0, 512, 2048):
            for year in ("13", "17", "20"):
                row = meta(x)
                row["scene"] = "Wuhan" + year
                row.update({"F_" + k: int(k == "aligned") for k in e.SHIFTS})
                rows.append(row)
        self.assertEqual(e.bootstrap(rows), (2, [100, 100]))
        self.assertEqual(len({e.block_id(r) for r in e.official_rows("test")}), 506)

    def test_directional_perturbation_and_negative_control(self):
        import torch
        f = torch.zeros(1, 1, 16, 16)
        f[0, 0, 5, 3] = .5

        def predictor(data):
            return {"roadocc_masks": data["img"], "roadwo_masks": data["img_sdpt"][0]}

        image = torch.zeros(1, 3, 16, 16)
        _, binary, change = e.forward_conditions(predictor, image, f)
        self.assertAlmostEqual(change[0, 5, 3], .5)
        for k, (dy, dx) in e.SHIFTS.items():
            self.assertTrue(binary[k][0, 5 + dy, 3 + dx])
            self.assertEqual(binary[k].sum(), 1)
        with self.assertRaisesRegex(RuntimeError, "Classification logits"):
            e.forward_conditions(lambda d: dict(predictor(d), roadocc_masks=d["img_sdpt"][0]), image, f)
