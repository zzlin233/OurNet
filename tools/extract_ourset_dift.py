"""Extract a complete official OurSet-2 train or test manifest; resume missing tiles."""
import argparse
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
sys.path.insert(0, str(REPO))
from tools.ourset_protocol import official_rows, validate_manifest
from tools.extract_sydney_dift import load_featurizer, validate_feature, PROMPT


def read_samples(manifest, split):
    rows = validate_manifest(manifest, split)
    # A unique, stable seed index across both splits and all nine scenes.
    names = sorted(r['patch_id'] for s in ('train', 'test') for r in official_rows(s))
    indices = {name: index for index, name in enumerate(names)}
    samples = [(Path(manifest).parent / r['image'],
                (Path(manifest).parent / r['feature']).resolve(),
                indices[Path(r['image']).stem]) for r in rows]
    if len({sample[1].parent for sample in samples}) != 1:
        raise ValueError('Expected one feature directory per split')
    return sorted(samples, key=lambda sample: sample[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'test'), required=True)
    parser.add_argument('--model-id', type=Path, default=REPO / 'checkpoints/stable-diffusion-2-1')
    parser.add_argument('--dift-root', type=Path, default=REPO / 'dift')
    parser.add_argument('--seed', type=int, default=197)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    samples = read_samples(args.manifest.resolve(), args.split)
    settings = {'model_id': str(args.model_id.resolve()), 'image_size': [512, 512],
                't': 181, 'up_ft_index': 0, 'ensemble_size': 8, 'prompt': PROMPT,
                'seed_base': args.seed,
                'seed_rule': 'seed_base + zero-based index in sorted official train+test patch IDs',
                'dtype': 'float32', 'attention': 'SDPA', 'split': args.split}
    settings_path = samples[0][1].parent / 'dift_settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text(encoding='utf-8')) != settings:
        raise ValueError(f'Extraction settings differ from {settings_path}')
    pending = []
    for image, feature, index in tqdm(samples, desc='Checking caches', unit='tile'):
        if feature.exists():
            try:
                validate_feature(torch.load(feature, map_location='cpu', weights_only=True))
            except Exception as error:
                raise ValueError(f'Invalid existing cache {feature}: {error}') from error
        else:
            pending.append((image, feature, index))
    reused = len(samples) - len(pending)
    if reused and not settings_path.exists():
        raise ValueError('Existing caches have no dift_settings.json; use a fresh feature directory')
    print(f'Valid caches: {reused}/{len(samples)}; missing: {len(pending)}', flush=True)
    if args.check_only:
        return int(bool(pending))
    if not pending:
        return 0
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    featurizer = load_featurizer(args.dift_root.resolve(), args.model_id.resolve())
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = settings_path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    temporary.replace(settings_path)
    to_tensor = PILToTensor()
    with torch.no_grad(), tqdm(total=len(samples), initial=reused,
                              desc=f'Extracting {args.split} DIFT', unit='tile') as progress:
        for image, feature, index in pending:
            seed = args.seed + index
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with Image.open(image) as source:
                if source.size != (512, 512):
                    raise ValueError(f'{image}: expected 512x512, got {source.size}')
                tensor = (to_tensor(source.convert('RGB')) / 255.0 - .5) * 2
            result = featurizer.forward(tensor, prompt=PROMPT, t=181,
                                        up_ft_index=0, ensemble_size=8)
            result = result.detach().squeeze(0).cpu().float().contiguous()
            validate_feature(result)
            temporary = feature.with_suffix('.pt.tmp')
            torch.save(result, temporary)
            temporary.replace(feature)
            progress.set_postfix(tile=image.stem, seed=seed, refresh=False)
            progress.update()
    print(f'Complete: {len(samples)}/{len(samples)} valid features', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
