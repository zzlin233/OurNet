"""Cache/resume checks without loading diffusion weights or using a GPU."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('extract_sydney_dift',
                                            ROOT / 'tools/extract_sydney_dift.py')
extraction = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extraction)


class DiftExtractionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.samples = []
        for index in (0, 4):
            image = self.root / f'Sydney_{index}.png'
            Image.new('RGB', (512, 512), (0, 128, 255)).save(image)
            self.samples.append((image, self.root / 'features' / f'Sydney_{index}.pt', index))
        self.argv = ['--manifest', str(self.root / 'train.jsonl')]

    def test_original_train_membership(self):
        import csv
        with (ROOT / 'splits/sydney_research_v1.csv').open(newline='') as stream:
            names = [r['patch_id'] for r in csv.DictReader(stream)
                     if r['source_split'] == 'train']
        rows = []
        for name in names:
            (self.root / f'{name}.png').touch()
            rows.append({'image': f'{name}.png', 'feature': f'features/{name}.pt'})
        manifest = self.root / 'train.jsonl'
        manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.assertEqual(len(extraction.read_samples(manifest)), 290)
        manifest.write_text(''.join(json.dumps(r) + '\n' for r in rows[:-1]))
        with self.assertRaisesRegex(ValueError, 'original 290-tile'):
            extraction.read_samples(manifest)

    def test_interruption_resume_and_settings(self):
        calls = []

        class FakeFeaturizer:
            def forward(inner, tensor, **kwargs):
                calls.append((torch.initial_seed(), kwargs))
                self.assertEqual(tuple(tensor.shape), (3, 512, 512))
                self.assertEqual(tensor.min().item(), -1)
                self.assertEqual(tensor.max().item(), 1)
                if len(calls) == 2:
                    raise RuntimeError('simulated interruption')
                return torch.rand((1,) + extraction.SHAPE)

        with patch.object(extraction, 'read_samples', return_value=self.samples), \
                patch.object(extraction, 'load_featurizer', return_value=FakeFeaturizer()) as factory:
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                extraction.main(self.argv)
            first = self.samples[0][1].read_bytes()
            self.assertFalse(self.samples[1][1].exists())
            self.assertEqual(extraction.main(self.argv), 0)
            self.assertEqual(factory.call_count, 2)  # once per process, not per tile
            self.assertEqual(first, self.samples[0][1].read_bytes())
            generator = torch.Generator().manual_seed(201)
            expected = torch.rand((1,) + extraction.SHAPE, generator=generator).squeeze(0)
            actual = torch.load(self.samples[1][1], weights_only=True)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual([c[0] for c in calls], [197, 201, 201])
            self.assertEqual(calls[-1][1], {'prompt': extraction.PROMPT, 't': 181,
                                          'up_ft_index': 0, 'ensemble_size': 8})
            self.assertEqual(extraction.main(self.argv + ['--check-only']), 0)
            self.assertEqual(extraction.main(self.argv), 0)
            self.assertEqual(factory.call_count, 2)  # all cached: no SD load
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                extraction.main(self.argv + ['--seed', '198'])

    def test_check_only_does_not_load_or_create(self):
        with patch.object(extraction, 'read_samples', return_value=self.samples), \
                patch.object(extraction, 'load_featurizer') as factory:
            self.assertEqual(extraction.main(self.argv + ['--check-only']), 1)
            factory.assert_not_called()
            self.assertFalse((self.root / 'features').exists())

    def test_invalid_or_unrecorded_existing_cache_is_preserved(self):
        feature = self.samples[0][1]
        feature.parent.mkdir()
        torch.save(torch.zeros(3), feature)
        with patch.object(extraction, 'read_samples', return_value=self.samples), \
                patch.object(extraction, 'load_featurizer') as factory:
            with self.assertRaisesRegex(ValueError, 'Invalid existing cache'):
                extraction.main(self.argv)
            self.assertTrue(torch.equal(torch.load(feature, weights_only=True), torch.zeros(3)))
            torch.save(torch.zeros(extraction.SHAPE), feature)
            with self.assertRaisesRegex(ValueError, 'no dift_settings.json'):
                extraction.main(self.argv)
            factory.assert_not_called()


if __name__ == '__main__':
    unittest.main()
