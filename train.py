"""Train public ConvNeXt OurNet on the full official split or with validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ournet import OurNet
from ournet.data import RoadDataset
from ournet.loss import OurNetLoss
from ournet.metrics import RoadMetrics
from tools.ourset_protocol import validate_manifest


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def capture_rng():
    state = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'numpy': [state[0], torch.tensor(state[1].astype(np.int64)),
                      state[2], state[3], state[4]],
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    numpy_state = state['numpy']
    np.random.set_state((numpy_state[0], numpy_state[1].numpy().astype(np.uint32),
                         *numpy_state[2:]))
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, model, optimizer, scheduler, generators, epoch,
                    global_step, best_score, best_epoch, config, tracking):
    schedule = scheduler.state_dict()
    # Keep checkpoints compatible with torch.load(weights_only=True).
    schedule['milestones'] = dict(schedule['milestones'])
    state = {'format_version': 1, 'model': model.state_dict(),
             'optimizer': optimizer.state_dict(), 'scheduler': schedule,
             'rng': capture_rng(),
             'loader_rng': {key: value.get_state() for key, value in generators.items()},
             'epoch': epoch, 'global_step': global_step, 'best_score': best_score,
             'best_epoch': best_epoch, 'num_classes': config['num_classes'],
             'config': config, 'tracking': tracking}
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def load_training_state(state, model, optimizer, scheduler, generators):
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    schedule = dict(state['scheduler'])
    schedule['milestones'] = Counter(schedule['milestones'])
    scheduler.load_state_dict(schedule)
    for key, generator in generators.items():
        generator.set_state(state['loader_rng'][key])
    restore_rng(state['rng'])


def load_backbone(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = state.get('model', state)
    required = {key for key in model.backboon.state_dict()
                if key.startswith(('stages.', 'downsample_layers.'))}
    missing = required - set(state)
    if missing:
        raise ValueError(f'Backbone checkpoint lacks {len(missing)} encoder keys; '
                         f'first missing keys: {sorted(missing)[:5]}')
    result = model.backboon.load_state_dict(state, strict=False)
    report = {'loaded_encoder_keys': len(required),
              'missing_keys': list(result.missing_keys),
              'unexpected_keys': list(result.unexpected_keys)}
    print('Backbone loading:', json.dumps(report), flush=True)
    return report


def append_json(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def run_epoch(model, loader, criterion, device, epoch, optimizer=None,
              global_step=0, on_batch=None, progress=True):
    training = optimizer is not None
    model.train(training)
    totals = dict.fromkeys(('total', 'classification', 'complete_road', 'boundary'), 0.)
    samples = 0
    metrics = None if training else RoadMetrics(model.num_classes)
    batches = tqdm(loader, desc=f'{"Train" if training else "Val"} {epoch}',
                   unit='batch', disable=not progress)
    for inputs, targets in batches:
        inputs = {'img': inputs['img'].to(device),
                  'img_sdpt': [value.to(device) for value in inputs['img_sdpt']]}
        targets = {key: value.to(device) for key, value in targets.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(inputs)
            parts = criterion(prediction, targets, return_components=True)
            if not all(torch.isfinite(value).all().item() for value in parts.values()):
                raise RuntimeError('Nonfinite loss component')
            if training:
                parts['total'].backward()
                optimizer.step()
        values = {key: value.detach().item() for key, value in parts.items()}
        size = inputs['img'].shape[0]
        samples += size
        for key, value in values.items():
            totals[key] += value * size
        if metrics is not None:
            metrics.update(prediction, targets['label'])
        if training:
            global_step += 1
            if on_batch is not None:
                on_batch(global_step, values)
        batches.set_postfix(loss=f'{totals["total"] / samples:.4f}',
                            cls=f'{totals["classification"] / samples:.4f}',
                            road=f'{totals["complete_road"] / samples:.4f}',
                            edge=f'{totals["boundary"] / samples:.4f}')
    if not samples:
        raise ValueError('Empty data loader')
    return ({key: value / samples for key, value in totals.items()},
            metrics.compute() if metrics is not None else {}, global_step)


def init_tracking(args, config, saved=None):
    if args.swanlab_mode == 'disabled':
        return None, {'mode': 'disabled', 'id': None}
    try:
        import swanlab
    except ImportError as error:
        raise RuntimeError('Install requirements-train.txt, then run swanlab login') from error
    options = {'project': args.swanlab_project, 'workspace': args.swanlab_workspace,
               'experiment_name': args.experiment_name, 'config': config,
               'mode': args.swanlab_mode, 'logdir': str(Path(args.output) / 'swanlog'),
               'on_online_error': 'raise'}
    if saved and saved.get('id') and saved['mode'] == 'online' and args.swanlab_mode == 'online':
        options.update(id=saved['id'], resume='must')
    # SDK initialization must not change the training random-number stream.
    rng = capture_rng()
    try:
        run = swanlab.init(**options)
    finally:
        restore_rng(rng)
    return swanlab, {'mode': args.swanlab_mode, 'id': run.id}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--val-manifest')
    mode.add_argument('--official-ourset2', action='store_true',
                      help='Complete official training split, no validation, evaluate final.pth')
    parser.add_argument('--output', required=True)
    parser.add_argument('--backbone-weights', help='ConvNeXt-Base initialization; not needed on resume')
    parser.add_argument('--num-classes', type=int, choices=(3, 5), default=3)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--boundary-sigma', type=float, default=3.)
    parser.add_argument('--seed', type=int, default=197)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--best-metric', choices=('occluded/f1', 'complete/f1', 'complete/iou'),
                        default='occluded/f1', help='Validation metric, in percent')
    parser.add_argument('--checkpoint-every', type=int, default=10)
    parser.add_argument('--resume', help='Trusted full training checkpoint, normally OUTPUT/last.pth')
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--swanlab-mode', choices=('online', 'offline', 'disabled'), default='online')
    parser.add_argument('--swanlab-project', default='OurNet')
    parser.add_argument('--swanlab-workspace')
    parser.add_argument('--experiment-name', default='convnext-base-sydney-baseline')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.log_every, args.checkpoint_every) < 1:
        parser.error('epochs, batch-size, log-every and checkpoint-every must be positive')
    if args.workers < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('workers must be nonnegative and lr must be finite and positive')
    if args.official_ourset2:
        if (args.epochs, args.batch_size, args.lr, args.num_classes) != (100, 8, 2e-4, 3):
            parser.error('--official-ourset2 requires epochs=100, batch-size=8, lr=2e-4, num-classes=3')
        if not args.resume and not args.backbone_weights:
            parser.error('--official-ourset2 requires --backbone-weights for pretrained initialization')
    return args


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output).resolve()
    manifest = Path(args.manifest).resolve()
    val_manifest = Path(args.val_manifest).resolve() if args.val_manifest else None
    if args.official_ourset2:
        validate_manifest(manifest, 'train')
    train_data = RoadDataset(manifest, args.num_classes, args.boundary_sigma)
    val_data = RoadDataset(val_manifest, args.num_classes, args.boundary_sigma) if val_manifest else None
    train_ids = {train_data.resolve(row['image']).resolve() for row in train_data.rows}
    val_ids = {val_data.resolve(row['image']).resolve() for row in val_data.rows} if val_data else set()
    if train_ids & val_ids:
        raise ValueError('Training and validation images overlap')
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new output directory or --resume')
    if args.resume and Path(args.resume).resolve().parent != output:
        raise ValueError('--resume checkpoint must belong to --output')
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    config = dict(vars(args))
    config.update(architecture='public-ConvNeXt-Base-OurNet', metric_unit='percent',
                  train_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  val_manifest_sha256=hashlib.sha256(val_manifest.read_bytes()).hexdigest() if val_manifest else None,
                  checkpoint_selection='final' if args.official_ourset2 else args.best_metric,
                  protocol='official-ourset2' if args.official_ourset2 else 'validation')
    try:
        config['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        config['git_commit'] = 'unknown'
    if state is not None:
        if state.get('format_version') != 1:
            raise ValueError('A full training checkpoint is required; released weights cannot resume training')
        for key in ('epochs', 'batch_size', 'workers', 'lr', 'boundary_sigma', 'num_classes',
                    'seed', 'best_metric', 'train_manifest_sha256', 'val_manifest_sha256'):
            if config[key] != state['config'][key]:
                raise ValueError(f'Resume configuration differs: {key}')
        if args.official_ourset2 != state['config'].get('official_ourset2', False):
            raise ValueError('Resume configuration differs: official_ourset2')
        if config['git_commit'] != state['config']['git_commit']:
            raise ValueError('Resume requires the same code commit; start a new run for code changes')
        config['backbone_weights'] = state['config']['backbone_weights']
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    # Match the released training loader's global RNG stream in official mode.
    generators = {} if args.official_ourset2 else {
        name: torch.Generator().manual_seed(args.seed + offset)
        for offset, name in enumerate(('train', 'val'))}
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers,
                              worker_init_fn=None if args.official_ourset2 else seed_worker,
                              generator=generators.get('train'))
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, worker_init_fn=seed_worker,
                            generator=generators['val']) if val_data else None
    print('Initializing public ConvNeXt OurNet...', flush=True)
    model = OurNet(args.num_classes)
    if state is None and args.backbone_weights:
        config['backbone_loading'] = load_backbone(model, args.backbone_weights)
    elif state is None:
        print('No backbone weights supplied: using random initialization.', flush=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    milestones = sorted({int(args.epochs * fraction) for fraction in (.5, .7, .85)
                         if int(args.epochs * fraction) > 0})
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=.2)
    criterion = OurNetLoss(num_classes=args.num_classes)
    start_epoch, global_step, best_score, best_epoch = 1, 0, None, 0
    if state is not None:
        load_training_state(state, model, optimizer, scheduler, generators)
        start_epoch, global_step = state['epoch'] + 1, state['global_step']
        best_score, best_epoch = state['best_score'], state['best_epoch']
        config['backbone_loading'] = state['config'].get('backbone_loading')
    if start_epoch > args.epochs:
        print('This checkpoint has already completed the configured epochs.', flush=True)
        return
    module, tracking = init_tracking(args, config, state.get('tracking') if state else None)
    try:
        if state is None:
            (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        else:
            append_json(output / 'resume.jsonl', {'checkpoint': str(Path(args.resume).resolve()),
                        'start_epoch': start_epoch, 'global_step': global_step, 'tracking': tracking})
        def on_batch(step, values):
            if step % args.log_every:
                return
            record = {f'train_batch/{key}': value for key, value in values.items()}
            record['lr'] = optimizer.param_groups[0]['lr']
            append_json(output / 'batches.jsonl', dict(step=step, **record))
            if module is not None:
                module.log(record, step=step)
        for epoch in range(start_epoch, args.epochs + 1):
            lr = optimizer.param_groups[0]['lr']
            train_loss, _, global_step = run_epoch(model, train_loader, criterion, device, epoch,
                    optimizer, global_step, on_batch, not args.no_progress)
            val_loss, metrics, improved = {}, {}, False
            if val_loader is not None:
                val_loss, metrics, _ = run_epoch(model, val_loader, criterion, device, epoch,
                                                 progress=not args.no_progress)
                score = metrics[args.best_metric]
                if score is None:
                    raise ValueError(f'Validation metric {args.best_metric} is undefined; check the split')
                improved = best_score is None or score > best_score
                if improved:
                    best_score, best_epoch = score, epoch
            record = {'epoch': epoch, 'global_step': global_step, 'lr': lr,
                      'best_score': best_score, 'best_epoch': best_epoch,
                      **{f'train/{key}': value for key, value in train_loss.items()},
                      **{f'val/{key}': value for key, value in val_loss.items()},
                      **{f'val/{key}': value for key, value in metrics.items()}}
            append_json(output / 'train.jsonl', record)
            print(json.dumps(record, allow_nan=False), flush=True)
            if module is not None:
                module.log({key: value for key, value in record.items() if value is not None},
                           step=global_step)
            scheduler.step()
            names = ['last.pth']
            if improved:
                names.append('best.pth')
            if epoch % args.checkpoint_every == 0:
                names.append(f'epoch_{epoch:04d}.pth')
            if epoch == args.epochs:
                names.append('final.pth')
            for name in names:
                save_checkpoint(output / name, model, optimizer, scheduler, generators, epoch,
                                global_step, best_score, best_epoch, config, tracking)
        if val_loader is None:
            print('Training complete. Evaluate final.pth on the fixed official test split.', flush=True)
        else:
            print(f'Training complete. Best {args.best_metric}={best_score:.4f}% at epoch {best_epoch}',
                  flush=True)
    finally:
        if module is not None:
            module.finish()


if __name__ == '__main__':
    main()
