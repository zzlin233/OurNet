"""End-to-end pixel evaluation checks with real files and a small fake network."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import evaluate


class FixedPredictor(torch.nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, inputs):
        if self.training or torch.is_grad_enabled():
            raise AssertionError('Evaluation must disable training and autograd')
        batch, _, height, width = inputs['img'].shape
        logits = inputs['img'].new_zeros(batch, self.num_classes, height, width)
        logits[:, 2, 0, 0] = 1  # background falsely predicted as occluded
        logits[:, 1, 0, 1] = 1  # visible road correctly predicted
        head = inputs['img'].new_zeros(batch, 1, height, width)
        head[:, 0, 0, 0] = .7
        head[:, 0, 0, 2] = .5  # exact threshold recovers a class-head false negative
        return {'roadocc_masks': logits, 'roadwo_masks': head}


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        label = np.zeros((512, 512), dtype=np.uint8)
        label[0, 1], label[0, 2] = 1, 2
        self.rows = []
        for index in range(3):
            Image.new('RGB', (512, 512)).save(self.root / f'image{index}.png')
            Image.fromarray(label).save(self.root / f'label{index}.png')
            torch.save(torch.zeros(1280, 16, 16), self.root / f'feature{index}.pt')
            self.rows.append({'image': f'image{index}.png', 'label': f'label{index}.png',
                              'feature': f'feature{index}.pt'})
        self.manifest = self.root / 'test.jsonl'
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        self.checkpoint = self.root / 'best.pth'
        torch.save({'format_version': 1, 'model': FixedPredictor().state_dict(),
                    'epoch': 12, 'optimizer': {}, 'config': {}}, self.checkpoint)
        self.output = self.root / 'results'
        self.argv = ['--manifest', str(self.manifest), '--checkpoint', str(self.checkpoint),
                     '--output', str(self.output), '--device', 'cpu', '--workers', '0',
                     '--batch-size', '2', '--expected-samples', '3', '--no-progress']

    def run_evaluation(self, argv=None):
        with patch.object(evaluate, 'OurNet', FixedPredictor):
            return evaluate.main(self.argv if argv is None else argv)

    def test_full_checkpoint_real_dataset_global_counts_and_last_batch(self):
        before = self.manifest.read_bytes(), self.checkpoint.read_bytes()
        report = self.run_evaluation()
        actual = json.loads((self.output / 'metrics.json').read_text())
        self.assertEqual(actual, report)
        self.assertEqual(report['num_samples'], 3)
        self.assertEqual(report['num_pixels'], 3 * 512 * 512)
        self.assertEqual(report['confusion_matrix'],
                         [[3 * (512 * 512 - 3), 0, 3], [0, 3, 0], [3, 0, 0]])
        self.assertEqual(report['complete_road_confusion_matrix'],
                         [[3 * (512 * 512 - 3), 3], [0, 6]])
        self.assertEqual(report['metrics']['visible_road']['f1'], 100)
        self.assertEqual(report['metrics']['occluded_road']['f1'], 0)
        self.assertEqual(report['metrics']['complete_road']['precision'], 100 * 2 / 3)
        self.assertEqual(report['metrics']['complete_road']['recall'], 100)
        self.assertEqual(report['metrics']['complete_road']['f1'], 80)
        self.assertAlmostEqual(report['metrics']['complete_road']['iou'], 100 * 2 / 3)
        with (self.output / 'metrics.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]['target'], 'complete_road')
        self.assertEqual(float(rows[-1]['f1']), 80)
        self.assertEqual(before, (self.manifest.read_bytes(), self.checkpoint.read_bytes()))

    def test_released_checkpoint_format_and_five_classes_with_null_metrics(self):
        torch.save({'state_dict': {'module.' + key: value for key, value in
                                  FixedPredictor(5).state_dict().items()}}, self.checkpoint)
        report = self.run_evaluation(self.argv + ['--num-classes', '5'])
        self.assertEqual(len(report['confusion_matrix']), 5)
        self.assertEqual(report['metrics']['complete_road']['f1'], 80)
        self.assertIsNone(report['metrics']['building_occluded']['f1'])
        self.assertIsNone(report['metrics']['other_occluded']['precision'])
        self.assertNotIn('NaN', (self.output / 'metrics.json').read_text())

    def test_reject_wrong_count_duplicates_and_existing_output(self):
        with patch.object(evaluate, 'OurNet') as factory:
            with self.assertRaisesRegex(ValueError, 'Expected 73 samples'):
                evaluate.main(self.argv + ['--expected-samples', '73'])
            factory.assert_not_called()
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in
                                        [self.rows[0], self.rows[0], self.rows[2]]))
        with self.assertRaisesRegex(ValueError, 'duplicate images'):
            self.run_evaluation()
        self.output.mkdir()
        sentinel = self.output / 'existing.json'
        sentinel.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.run_evaluation()
        self.assertEqual(sentinel.read_text(), 'keep')

    def test_nonfinite_predictions_do_not_produce_a_report(self):
        class NonfinitePredictor(FixedPredictor):
            def forward(self, inputs):
                prediction = super().forward(inputs)
                prediction['roadwo_masks'][0, 0, 0, 0] = float('nan')
                return prediction
        with patch.object(evaluate, 'OurNet', NonfinitePredictor):
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite prediction'):
                evaluate.main(self.argv)
        self.assertFalse((self.output / 'metrics.json').exists())


if __name__ == '__main__':
    unittest.main()
