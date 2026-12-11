"""Evaluate a fixed labeled manifest with training-consistent pixel metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ournet import OurNet
from ournet.checkpoint import load_weights
from ournet.data import RoadDataset
from ournet.metrics import RoadMetrics


def evaluate(model, loader, device, num_classes, progress=True):
    model.eval()
    meter = RoadMetrics(num_classes)
    samples = 0
    with torch.inference_mode():
        for inputs, targets in tqdm(loader, desc='Test', unit='batch', disable=not progress):
            inputs = {'img': inputs['img'].to(device),
                      'img_sdpt': [value.to(device) for value in inputs['img_sdpt']]}
            prediction = model(inputs)
            for key in ('roadocc_masks', 'roadwo_masks'):
                if not torch.isfinite(prediction[key]).all():
                    raise RuntimeError(f'Nonfinite prediction: {key}')
            meter.update(prediction, targets['label'])
            samples += inputs['img'].shape[0]
    return meter, samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--num-classes', choices=(3, 5), type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--expected-samples', type=int,
                        help='Optional fixed-protocol count check; Sydney test uses 73')
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers must be nonnegative')
    if args.expected_samples is not None and args.expected_samples < 1:
        parser.error('expected-samples must be positive')
    manifest, checkpoint, output = (p.resolve() for p in
                                    (args.manifest, args.checkpoint, args.output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a new or empty evaluation output directory: {output}')
    dataset = RoadDataset(manifest, args.num_classes)
    images = [dataset.resolve(row['image']).resolve() for row in dataset.rows]
    if len(set(images)) != len(images):
        raise ValueError('Evaluation manifest contains duplicate images')
    if args.expected_samples is not None and len(dataset) != args.expected_samples:
        raise ValueError(f'Expected {args.expected_samples} samples; got {len(dataset)}')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)
    device = torch.device(args.device)
    print(f'Manifest: {manifest} ({len(dataset)} samples)', flush=True)
    print(f'Loading checkpoint: {checkpoint}', flush=True)
    model = OurNet(args.num_classes)
    # Accept the released weights and full training checkpoints; no optimizer is restored.
    load_weights(model, checkpoint)
    model.to(device)
    meter, samples = evaluate(model, loader, device, args.num_classes,
                              progress=not args.no_progress)
    if samples != len(dataset):
        raise RuntimeError(f'Incomplete evaluation: {samples}/{len(dataset)} samples')
    flat = meter.compute()
    groups = {'visible_road': 'visible', 'occluded_road': 'occluded',
              'complete_road': 'complete'}
    class_names = ['background', 'visible_road', 'occluded_road']
    if args.num_classes == 5:
        groups.update({name: name for name in
                       ('tree_occluded', 'building_occluded', 'other_occluded')})
        class_names = ['background', 'visible_road', 'tree_occluded',
                       'building_occluded', 'other_occluded']
    keys = ('precision', 'recall', 'f1', 'iou')
    metrics = {name: {key: flat[f'{prefix}/{key}'] for key in keys}
               for name, prefix in groups.items()}
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                 cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unknown'
    report = {'manifest': str(manifest),
              'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
              'checkpoint': str(checkpoint), 'evaluation_git_commit': commit,
              'device': str(device), 'torch_version': str(torch.__version__),
              'batch_size': args.batch_size, 'num_samples': samples,
              'num_pixels': int(meter.classes.sum()), 'num_classes': args.num_classes,
              'metric_unit': 'percent', 'aggregation': 'global_pixel_confusion',
              'complete_road_rule': '(argmax(classes)>0) OR (roadwo_masks>=0.5)',
              'class_names': class_names,
              'confusion_matrix_axes': 'rows=ground_truth, columns=prediction',
              'confusion_matrix': meter.classes.tolist(),
              'complete_road_class_names': ['background', 'complete_road'],
              'complete_road_confusion_matrix': meter.complete.tolist(),
              'metrics': metrics}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False)
                                       + '\n', encoding='utf-8')
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['target', *keys])
        for name, scores in metrics.items():
            writer.writerow([name, *(scores[key] for key in keys)])
    print(f'\nEvaluated {samples} samples, {report["num_pixels"]} pixels. Metrics: %')
    for name, scores in metrics.items():
        values = ', '.join(f'{key}={"null" if value is None else f"{value:.2f}"}'
                           for key, value in scores.items())
        print(f'{name}: {values}')
    print(f'Results: {output / "metrics.json"}', flush=True)
    return report


if __name__ == '__main__':
    main()
