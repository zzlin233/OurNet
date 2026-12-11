import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import train
from tools import ourset_protocol as protocol
from tools import extract_ourset_dift as extraction
from test_training import TinyNet, ToyManifestDataset


class OfficialProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_membership_counts_and_path_alignment(self):
        self.assertEqual(len(protocol.official_rows('train')), 7967)
        self.assertEqual(len(protocol.official_rows('test')), 1994)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / 'train.jsonl'
            rows = []
            for name in ('Boston_0', 'Sydney_0'):
                (root / f'{name}.png').touch()
                (root / f'{name}_2c.png').touch()
                rows.append(dict(image=f'{name}.png', label=f'{name}_2c.png', feature=f'features/{name}.pt'))
            expected = [{'patch_id': Path(row['image']).stem} for row in rows]
            with patch.object(protocol, 'official_rows', return_value=expected):
                manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                self.assertEqual(protocol.validate_manifest(manifest, 'train'), rows)
                manifest.write_text(json.dumps(rows[0]) + '\n' + json.dumps(rows[0]) + '\n')
                with self.assertRaisesRegex(ValueError, 'complete official'):
                    protocol.validate_manifest(manifest, 'train')
                rows[1]['feature'] = rows[0]['feature']
                manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                with self.assertRaisesRegex(ValueError, 'misaligned'):
                    protocol.validate_manifest(manifest, 'train')

    def test_unique_seed_indices_across_scenes_and_splits(self):
        rows = lambda split: [{'patch_id': name} for name in
                             (('Boston_0', 'Sydney_0') if split == 'train' else ('Boston_1',))]
        samples = [{'image': f'{name}.png', 'feature': f'features/{name}.pt'}
                   for name in ('Sydney_0', 'Boston_0')]
        with patch.object(extraction, 'official_rows', side_effect=rows), \
                patch.object(extraction, 'validate_manifest', return_value=samples):
            result = extraction.read_samples(Path('/tmp/train.jsonl'), 'train')
            self.assertEqual([s[0].stem for s in result], ['Boston_0', 'Sydney_0'])
            self.assertEqual([s[2] for s in result], [0, 2])

    def test_full_extractor_resume_and_provenance(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            samples = []
            for name, index in (('Boston_0', 0), ('Sydney_0', 2000)):
                image = root / f'{name}.png'
                Image.new('RGB', (512, 512), (0, 128, 255)).save(image)
                samples.append((image, root / 'features' / f'{name}.pt', index))
            calls = []
            class Fake:
                def forward(inner, tensor, **kwargs):
                    calls.append(torch.initial_seed())
                    self.assertEqual((tensor.min().item(), tensor.max().item()), (-1., 1.))
                    self.assertEqual(kwargs, dict(prompt=extraction.PROMPT, t=181,
                                                 up_ft_index=0, ensemble_size=8))
                    if len(calls) == 2:
                        raise RuntimeError('interrupted')
                    return torch.rand(1, 1280, 16, 16)
            args = ['--manifest', str(root / 'train.jsonl'), '--split', 'train']
            with patch.object(extraction, 'read_samples', return_value=samples), \
                    patch.object(extraction, 'load_featurizer', return_value=Fake()) as factory:
                self.assertEqual(extraction.main(args + ['--check-only']), 1)
                factory.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    extraction.main(args)
                first = samples[0][1].read_bytes()
                self.assertEqual(extraction.main(args), 0)
                self.assertEqual(samples[0][1].read_bytes(), first)
                self.assertEqual(calls, [197, 2197, 2197])
                self.assertEqual(extraction.main(args + ['--check-only']), 0)
                self.assertEqual(extraction.main(args), 0)
                self.assertEqual(factory.call_count, 2)
                with self.assertRaisesRegex(ValueError, 'settings differ'):
                    extraction.main(args + ['--seed', '198'])

    def test_official_training_no_validation_resume_and_schedule(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / 'train.jsonl'
            manifest.write_text(''.join(json.dumps({'image': f'train/{i}.png'}) + '\n' for i in range(3)))
            args = ['--official-ourset2', '--manifest', str(manifest),
                    '--backbone-weights', 'mock-backbone.pth', '--workers', '0',
                    '--device', 'cpu', '--swanlab-mode', 'disabled', '--no-progress']
            original = train.run_epoch
            def interrupted(*positional, **kwargs):
                self.assertIsNotNone(positional[5])  # Every call must be training.
                if positional[4] == 51:
                    raise RuntimeError('interrupted')
                return original(*positional, **kwargs)
            with patch.object(train, 'OurNet', TinyNet), \
                    patch.object(train, 'RoadDataset', side_effect=ToyManifestDataset) as dataset, \
                    patch.object(train, 'validate_manifest') as validate, \
                    patch.object(train, 'load_backbone', return_value={}):
                train.main(args + ['--output', str(root / 'full')])
                with patch.object(train, 'run_epoch', interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        train.main(args + ['--output', str(root / 'resume')])
                train.main(args + ['--output', str(root / 'resume'),
                                   '--resume', str(root / 'resume/last.pth')])
                self.assertEqual(dataset.call_count, 3)
                validate.assert_called_with(manifest.resolve(), 'train')
            records = [json.loads(line) for line in (root / 'resume/train.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in records], list(range(1, 101)))
            for epoch, lr in ((1, 2e-4), (50, 2e-4), (51, 4e-5), (71, 8e-6), (86, 1.6e-6)):
                self.assertAlmostEqual(records[epoch - 1]['lr'], lr)
            self.assertFalse(any(k.startswith('val/') for r in records for k in r))
            self.assertFalse((root / 'resume/best.pth').exists())
            full = torch.load(root / 'full/final.pth', weights_only=True)
            resumed = torch.load(root / 'resume/final.pth', weights_only=True)
            self.assertEqual(resumed['epoch'], 100)
            self.assertEqual(resumed['config']['checkpoint_selection'], 'final')
            self.assertTrue(all(torch.equal(v, resumed['model'][k]) for k, v in full['model'].items()))

    def test_official_arguments_reject_validation_or_changed_budget(self):
        args = ['--official-ourset2', '--manifest', 'train.jsonl', '--output', 'output',
                '--backbone-weights', 'backbone.pth']
        for extra in (['--val-manifest', 'test.jsonl'], ['--epochs', '30'], ['--num-classes', '5']):
            with self.assertRaises(SystemExit):
                train.parse_args(args + extra)


if __name__ == '__main__':
    unittest.main()
