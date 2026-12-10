"""Extract all 290 original Sydney training-tile features with the fixed protocol."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import PILToTensor
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[1]
SHAPE = (1280, 16, 16)
PROMPT = 'A High Resolution Satellite Image of Road'


def read_samples(manifest):
    with (REPO / 'splits/sydney_research_v1.csv').open(newline='') as stream:
        expected = {r['patch_id'] for r in csv.DictReader(stream)
                    if r['source_split'] == 'train'}
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()
            if line.strip()]
    names = [Path(r['image']).stem for r in rows]
    if len(rows) != 290 or len(set(names)) != 290 or set(names) != expected:
        raise ValueError('Use the original 290-tile train_ourset2.jsonl, not the '
                         '234-tile research train, validation, or test manifest.')
    samples = []
    for row in rows:
        image = (manifest.parent / row['image']).resolve()
        feature = (manifest.parent / row['feature']).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        samples.append((image, feature, int(image.stem.rsplit('_', 1)[1])))
    if len({r[1] for r in samples}) != 290:
        raise ValueError('Feature paths must be unique')
    if len({r[1].parent for r in samples}) != 1:
        raise ValueError('Expected one shared train/features directory')
    return sorted(samples, key=lambda r: r[2])


def validate_feature(feature):
    if not isinstance(feature, torch.Tensor):
        raise ValueError('Expected a tensor')
    if tuple(feature.shape) not in (SHAPE, (1,) + SHAPE):
        raise ValueError(f'Expected {SHAPE}; got {tuple(feature.shape)}')
    if not feature.is_floating_point() or not torch.isfinite(feature).all():
        raise ValueError('Expected finite floating-point features')


def load_featurizer(dift_root, model_id):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the active DIFT environment')
    if not (dift_root / 'src/models/dift_sd.py').is_file():
        raise FileNotFoundError(dift_root / 'src/models/dift_sd.py')
    if not (model_id / 'model_index.json').is_file():
        raise FileNotFoundError(model_id / 'model_index.json')
    sys.path.insert(0, str(dift_root))
    from src.models.dift_sd import SDFeaturizer
    from diffusers.models.attention_processor import AttnProcessor2_0

    print('Initializing local SD 2.1 once (FP32, offline, SDPA)...', flush=True)
    featurizer = SDFeaturizer(str(model_id))
    processors = featurizer.pipe.unet.attn_processors.values()
    if not all(isinstance(p, AttnProcessor2_0) for p in processors):
        raise RuntimeError('DIFT must use the existing H200 SDPA patch')
    for module in (featurizer.pipe.unet, featurizer.pipe.vae,
                   featurizer.pipe.text_encoder):
        module.eval()
        if module.dtype != torch.float32:
            raise RuntimeError('Expected FP32 SD modules; autocast is not used')
    print(f'Ready: {torch.cuda.get_device_name(0)}', flush=True)
    return featurizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=REPO / 'data/sydney/train_ourset2.jsonl')
    parser.add_argument('--model-id', type=Path,
                        default=REPO / 'checkpoints/stable-diffusion-2-1')
    parser.add_argument('--dift-root', type=Path, default=REPO / 'dift')
    parser.add_argument('--seed', type=int, default=197,
                        help='Each tile uses seed + its numeric Sydney tile ID')
    parser.add_argument('--check-only', action='store_true',
                        help='Validate cache coverage, shapes, and finite values; no SD load')
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    samples = read_samples(manifest)
    pending = []
    for image, feature, index in tqdm(samples, desc='Checking caches', unit='tile'):
        if feature.exists():
            try:
                validate_feature(torch.load(feature, map_location='cpu', weights_only=True))
            except Exception as error:
                raise ValueError(f'Invalid existing cache {feature}: {error}. '
                                 'Inspect/remove that file before retrying.') from error
        else:
            pending.append((image, feature, index))
    reused = len(samples) - len(pending)
    print(f'Valid caches: {reused}/290; missing: {len(pending)}', flush=True)
    if args.check_only:
        return int(bool(pending))

    settings = {'model_id': str(args.model_id.resolve()), 'image_size': [512, 512],
                't': 181, 'up_ft_index': 0, 'ensemble_size': 8, 'prompt': PROMPT,
                'seed_base': args.seed, 'seed_rule': 'seed_base + Sydney tile ID',
                'dtype': 'float32', 'attention': 'SDPA'}
    settings_path = samples[0][1].parent / 'dift_settings.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding='utf-8')) != settings:
            raise ValueError(f'Extraction settings differ from {settings_path}; '
                             'do not mix caches from different protocols.')
    elif reused:
        raise ValueError('Existing caches have no dift_settings.json. Verify their '
                         'provenance before reusing them; nothing was overwritten.')
    if not pending:
        print('All 290 features are ready; no SD model was loaded.', flush=True)
        return 0

    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    featurizer = load_featurizer(args.dift_root.resolve(), args.model_id.resolve())
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_tmp = settings_path.with_suffix('.json.tmp')
    settings_tmp.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    settings_tmp.replace(settings_path)
    to_tensor = PILToTensor()
    with torch.no_grad(), tqdm(total=290, initial=reused, desc='Extracting DIFT',
                              unit='tile') as progress:
        for image, feature, index in pending:
            seed = args.seed + index
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with Image.open(image) as source:
                if source.size != (512, 512):
                    raise ValueError(f'{image}: expected 512x512; got {source.size}')
                tensor = (to_tensor(source.convert('RGB')) / 255.0 - 0.5) * 2
            result = featurizer.forward(tensor, prompt=PROMPT, t=181,
                                        up_ft_index=0, ensemble_size=8)
            result = result.detach().squeeze(0).cpu().float().contiguous()
            validate_feature(result)
            # A crash leaves only a .tmp file; completed .pt files stay reusable.
            temporary = feature.with_suffix('.pt.tmp')
            torch.save(result, temporary)
            temporary.replace(feature)
            progress.set_postfix(tile=image.stem, seed=seed, refresh=False)
            progress.update()
    print(f'Complete: 290/290 valid features in {settings_path.parent}', flush=True)
    print(f'Extraction settings: {settings_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
