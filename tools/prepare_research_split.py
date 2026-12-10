"""Materialize the fixed Sydney research split without moving images or features."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1] / 'splits/sydney_research_v1.csv'


def prepare(data_root, benchmark='ourset2'):
    data_root = Path(data_root).resolve()
    with SPEC.open(encoding='utf-8', newline='') as stream:
        spec = list(csv.DictReader(stream))
    source = {}
    for partition in ('train', 'test'):
        manifest = data_root / f'{partition}_{benchmark}.jsonl'
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = Path(row['image']).stem
            if key in source:
                raise ValueError(f'Duplicate sample: {key}')
            source[key] = (partition, row)
    if set(source) != {row['patch_id'] for row in spec}:
        raise ValueError('Expected exactly the original 363 Sydney samples')
    groups = {'train': [], 'val': []}
    for tile in spec:
        partition, row = source[tile['patch_id']]
        if partition != tile['source_split']:
            raise ValueError(f'Original split changed: {tile["patch_id"]}')
        if tile['split'] in groups:
            groups[tile['split']].append(row)
    counts = Counter(tile['split'] for tile in spec)
    if counts != {'train': 234, 'val': 56, 'test': 73}:
        raise ValueError(f'Unexpected split counts: {counts}')
    contents = {data_root / f'{part}_research_{benchmark}.jsonl':
                ''.join(json.dumps(row) + '\n' for row in rows)
                for part, rows in groups.items()}
    # A repeat is safe only when it would reproduce identical manifests.
    for path, content in contents.items():
        if path.exists() and path.read_text(encoding='utf-8') != content:
            raise FileExistsError(f'Existing split differs: {path}')
    for path, content in contents.items():
        path.write_text(content, encoding='utf-8')
        print(f'{path}: {len(groups[path.name.split("_")[0]])} samples')
    print('Test manifest unchanged; x>=7680 is validation within the original train set.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--benchmark', choices=('ourset2', 'ourset4'), default='ourset2')
    args = parser.parse_args()
    prepare(args.data_root, args.benchmark)
