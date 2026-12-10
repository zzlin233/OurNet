import copy
import csv
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import train
from ournet.loss import OurNetLoss
from ournet.metrics import RoadMetrics
from tools.prepare_research_split import prepare, SPEC


class ToyDataset(Dataset):
    def __init__(self, count=5):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        noise = random.random() + np.random.rand() + torch.rand(()).item()
        image = torch.full((3, 8, 8), index / 5 + noise / 10)
        label = (torch.arange(64).reshape(1, 8, 8) + index) % 3
        return {'img': image, 'img_sdpt': [torch.tensor([float(index)])]}, {
            'label': label, 'dist_maps': torch.zeros(1, 8, 8)}


class TinyNet(torch.nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.dropout = torch.nn.Dropout(.3)
        self.conv = torch.nn.Conv2d(3, num_classes + 2, 1)

    def forward(self, inputs):
        value = self.conv(self.dropout(inputs['img']))
        return {'roadocc_masks': value[:, :self.num_classes],
                'roadwo_masks': value[:, self.num_classes:self.num_classes + 1].sigmoid(),
                'roadwo_edge_masks': value[:, self.num_classes + 1:].sigmoid()}


class ToyManifestDataset(ToyDataset):
    def __init__(self, manifest, *args):
        self.path = Path(manifest)
        self.rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        super().__init__(len(self.rows))

    def resolve(self, name):
        return self.path.parent / name


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_loss_components_preserve_value_and_gradients(self):
        criterion = OurNetLoss(num_classes=3)
        prediction = {'roadocc_masks': torch.randn(2, 3, 8, 8, requires_grad=True),
                      'roadwo_masks': torch.full((2, 1, 8, 8), .5, requires_grad=True),
                      'roadwo_edge_masks': torch.full((2, 1, 8, 8), .5, requires_grad=True)}
        target = {'label': torch.randint(0, 3, (2, 1, 8, 8)),
                  'dist_maps': torch.rand(2, 1, 8, 8)}
        reference = (criterion.B2Loss(prediction['roadocc_masks'], target['label'])
                     + criterion.B1Loss(prediction['roadwo_masks'], (target['label'] >= 1).float())
                     + criterion.boundary_loss(prediction['roadwo_edge_masks'], target['dist_maps']))
        parts = criterion(prediction, target, return_components=True)
        self.assertTrue(torch.equal(parts['total'], reference))
        self.assertTrue(torch.equal(criterion(prediction, target), reference))
        first = torch.autograd.grad(reference, tuple(prediction.values()), retain_graph=True)
        second = torch.autograd.grad(parts['total'], tuple(prediction.values()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))

    def test_metrics_keep_classification_and_fused_roads_distinct(self):
        classes = torch.tensor([2, 1, 0])
        logits = torch.nn.functional.one_hot(classes, 3).T[None, :, None, :].float()
        pred = {'roadocc_masks': logits, 'roadwo_masks': torch.tensor([[[[.7, .1, .8]]]])}
        meter = RoadMetrics(3)
        meter.update(pred, torch.tensor([[[[0, 1, 2]]]]))
        self.assertEqual(meter.classes.tolist(), [[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        self.assertEqual(meter.complete.tolist(), [[0, 1], [0, 2]])
        values = meter.compute()
        self.assertEqual(values['visible/f1'], 100.)
        self.assertEqual(values['occluded/f1'], 0.)
        self.assertEqual(values['complete/f1'], 80.)
        self.assertIsNone(RoadMetrics(3).compute()['occluded/f1'])
        meter4 = RoadMetrics(5)
        meter4.update({'roadocc_masks': torch.nn.functional.one_hot(
            torch.tensor([2, 4]), 5).T[None, :, None, :].float(),
            'roadwo_masks': torch.zeros(1, 1, 1, 2)}, torch.tensor([[[[3, 4]]]]))
        self.assertEqual(meter4.compute()['occluded/f1'], 100.)

    def test_fixed_spatial_split_keeps_test_and_original_paths(self):
        with SPEC.open(newline='', encoding='utf-8') as stream:
            tiles = list(csv.DictReader(stream))
        self.assertEqual(sum(t['split'] == 'train' for t in tiles), 234)
        self.assertEqual(sum(t['split'] == 'val' for t in tiles), 56)
        self.assertEqual(sum(t['split'] == 'test' for t in tiles), 73)
        self.assertTrue(all(int(t['x']) < 7680 for t in tiles if t['split'] == 'train'))
        self.assertTrue(all(int(t['x']) >= 7680 for t in tiles if t['split'] == 'val'))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for partition in ('train', 'test'):
                rows = [{'image': f'{partition}/image/{t["patch_id"]}.png',
                         'feature': f'{partition}/features/{t["patch_id"]}.pt',
                         'label': f'{partition}/2c_label/{t["patch_id"]}_2c.png'}
                        for t in tiles if t['source_split'] == partition]
                (root / f'{partition}_ourset2.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in rows))
            before = (root / 'test_ourset2.jsonl').read_bytes()
            prepare(root)
            prepare(root)  # An identical rerun preserves the protocol.
            val = [json.loads(line) for line in (root / 'val_research_ourset2.jsonl').read_text().splitlines()]
            self.assertEqual(len(val), 56)
            self.assertTrue(all(row['feature'].startswith('train/features/') for row in val))
            self.assertEqual(before, (root / 'test_ourset2.jsonl').read_bytes())

    def test_epoch_checkpoint_resume_matches_uninterrupted_training(self):
        for workers in (0, 2):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as folder:
                def build(seed):
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    model = TinyNet()
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [2], gamma=.2)
                    generators = {key: torch.Generator().manual_seed(seed + i)
                                  for i, key in enumerate(('train', 'val'))}
                    loaders = {key: DataLoader(ToyDataset(5 if key == 'train' else 2),
                               batch_size=2, shuffle=key == 'train', num_workers=workers,
                               worker_init_fn=train.seed_worker, generator=generators[key])
                               for key in generators}
                    return model, optimizer, scheduler, generators, loaders

                def epoch(objects, number, step):
                    model, optimizer, scheduler, _, loaders = objects
                    loss, _, step = train.run_epoch(model, loaders['train'], OurNetLoss(num_classes=3),
                        torch.device('cpu'), number, optimizer, step, progress=False)
                    train.run_epoch(model, loaders['val'], OurNetLoss(num_classes=3),
                                    torch.device('cpu'), number, progress=False)
                    scheduler.step()
                    return step, loss

                full = build(197)
                step = 0
                reference_losses = []
                for number in range(1, 4):
                    step, loss = epoch(full, number, step)
                    reference_losses.append(loss)
                reference = copy.deepcopy(full[0].state_dict())
                interrupted = build(197)
                step, _ = epoch(interrupted, 1, 0)
                path = Path(folder) / 'last.pth'
                train.save_checkpoint(path, *interrupted[:4], 1, step, 0., 1,
                                      {'num_classes': 3}, {'mode': 'disabled', 'id': None})
                saved = torch.load(path, map_location='cpu', weights_only=True)
                resumed = build(999)
                train.load_training_state(saved, *resumed[:4])
                for number in (2, 3):
                    step, loss = epoch(resumed, number, step)
                    self.assertEqual(loss, reference_losses[number - 1])
                self.assertEqual(step, 9)
                self.assertTrue(all(torch.equal(reference[k], value)
                                    for k, value in resumed[0].state_dict().items()))
                self.assertEqual(resumed[1].param_groups[0]['lr'], full[1].param_groups[0]['lr'])

    def test_main_saves_best_last_periodic_final_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = []
            for group in ('train', 'val'):
                path = root / f'{group}.jsonl'
                path.write_text(''.join(json.dumps({'image': f'{group}/{i}.png'}) + '\n'
                                        for i in range(3)))
                paths.append(path)
            args = ['--manifest', str(paths[0]), '--val-manifest', str(paths[1]),
                    '--device', 'cpu', '--workers', '0',
                    '--batch-size', '2', '--epochs', '3', '--checkpoint-every', '1',
                    '--swanlab-mode', 'disabled', '--no-progress']
            original_epoch = train.run_epoch
            def controlled_epoch(*positional, **kwargs):
                result = original_epoch(*positional, **kwargs)
                if len(positional) <= 5 and kwargs.get('optimizer') is None:
                    result[1]['occluded/f1'] = [70., 60., 65.][positional[4] - 1]
                return result
            def interrupt_at_second_epoch(*positional, **kwargs):
                if len(positional) > 5 and positional[4] == 2:
                    raise RuntimeError('Simulated interruption')
                return controlled_epoch(*positional, **kwargs)
            with patch.object(train, 'OurNet', TinyNet), patch.object(train, 'RoadDataset', ToyManifestDataset):
                with patch.object(train, 'run_epoch', controlled_epoch):
                    train.main(args + ['--output', str(root / 'full')])
                with patch.object(train, 'run_epoch', interrupt_at_second_epoch):
                    with self.assertRaisesRegex(RuntimeError, 'Simulated interruption'):
                        train.main(args + ['--output', str(root / 'run')])
                self.assertFalse((root / 'run/final.pth').exists())
                with patch.object(train, 'run_epoch', controlled_epoch):
                    train.main(args + ['--output', str(root / 'run'),
                                       '--resume', str(root / 'run/last.pth')])
                for name in ('best.pth', 'last.pth', 'epoch_0001.pth', 'final.pth'):
                    self.assertTrue((root / 'run' / name).is_file())
            records = [json.loads(line) for line in (root / 'run/train.jsonl').read_text().splitlines()]
            record = records[-1]
            self.assertIn('val/occluded/f1', record)
            self.assertIn('train/classification', record)
            self.assertEqual(record['global_step'], 6)
            self.assertEqual([row['epoch'] for row in records], [1, 2, 3])
            best = torch.load(root / 'run/best.pth', weights_only=True)
            final = torch.load(root / 'run/final.pth', weights_only=True)
            full = torch.load(root / 'full/final.pth', weights_only=True)
            self.assertEqual(best['epoch'], 1)
            self.assertEqual(final['best_epoch'], 1)
            self.assertTrue(all(torch.equal(value, full['model'][key])
                                for key, value in final['model'].items()))

    def test_swanlab_resume_reuses_id_and_preserves_rng(self):
        calls = []
        def init(**kwargs):
            calls.append(kwargs)
            random.random(); np.random.rand(); torch.rand(1)
            return SimpleNamespace(id='existing-run')
        args = SimpleNamespace(swanlab_mode='online', swanlab_project='OurNet',
                               swanlab_workspace=None, experiment_name='baseline', output='unused')
        before = train.capture_rng()
        fake = SimpleNamespace(init=init)
        with patch.dict('sys.modules', {'swanlab': fake}):
            module, tracking = train.init_tracking(args, {}, {'mode': 'online', 'id': 'existing-run'})
        self.assertIs(module, fake)
        self.assertEqual(tracking['id'], 'existing-run')
        self.assertEqual(calls[0]['resume'], 'must')
        self.assertEqual(calls[0]['id'], 'existing-run')
        self.assertTrue(torch.equal(before['torch'], train.capture_rng()['torch']))
        self.assertEqual(before['python'], random.getstate())
        np.testing.assert_array_equal(before['numpy'][1].numpy(), np.random.get_state()[1])

    def test_backbone_requires_complete_encoder_weights(self):
        holder = torch.nn.Module()
        holder.backboon = torch.nn.Module()
        holder.backboon.stages = torch.nn.Linear(2, 2)
        holder.backboon.downsample_layers = torch.nn.Linear(2, 2)
        holder.backboon.norm0 = torch.nn.LayerNorm(2)
        weights = {key: torch.ones_like(value) for key, value in holder.backboon.state_dict().items()
                   if not key.startswith('norm0.')}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'backbone.pth'
            torch.save({'model': weights}, path)
            report = train.load_backbone(holder, path)
            self.assertEqual(report['loaded_encoder_keys'], 4)
            self.assertEqual(set(report['missing_keys']), {'norm0.weight', 'norm0.bias'})
            torch.save({'model': {'head.weight': torch.ones(2, 2)}}, path)
            with self.assertRaisesRegex(ValueError, 'encoder keys'):
                train.load_backbone(holder, path)


if __name__ == '__main__':
    unittest.main()
