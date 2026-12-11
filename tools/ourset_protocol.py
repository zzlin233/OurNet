"""Membership checks for the released OurSet-2/4 split (no model dependencies)."""
import csv
import json
from pathlib import Path


SPLIT_FILE = Path(__file__).resolve().parents[1] / 'splits/ourset_512.csv'


def official_rows(split):
    if split not in ('train', 'test'):
        raise ValueError('Expected train or test split')
    with SPLIT_FILE.open(encoding='utf-8', newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['split'] == split]


def validate_manifest(manifest, split):
    """Check IDs, labels and paths, without reading features (which may be missing)."""
    manifest = Path(manifest).resolve()
    rows = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines()
            if line.strip()]
    expected = {row['patch_id'] for row in official_rows(split)}
    names = [Path(row['image']).stem for row in rows]
    if len(names) != len(expected) or len(set(names)) != len(names) or set(names) != expected:
        raise ValueError(f'Expected the complete official {split} manifest ({len(expected)} unique tiles)')
    images, labels, features = set(), set(), set()
    for row, name in zip(rows, names):
        if Path(row['label']).name != f'{name}_2c.png' or Path(row['feature']).name != f'{name}.pt':
            raise ValueError(f'{name}: misaligned OurSet-2 label or feature path')
        for key, paths in (('image', images), ('label', labels), ('feature', features)):
            path = (manifest.parent / row[key]).resolve()
            if path in paths:
                raise ValueError(f'Duplicate {key} path: {path}')
            paths.add(path)
            if key != 'feature' and not path.is_file():
                raise FileNotFoundError(path)
    if images & features or labels & features:
        raise ValueError('Feature paths overlap source images or labels')
    return rows
