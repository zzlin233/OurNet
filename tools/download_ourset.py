"""Download/verify the 27 official OurSet-2 GeoTIFFs; resume partial downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


SPEC = Path(__file__).resolve().parents[1] / 'splits/ourset_source.json'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def download_file(root, source, record):
    target = root / record['path']
    if target.exists():
        if target.stat().st_size != record['size'] or digest(target) != record['sha256']:
            raise ValueError(f'Existing file differs from official source: {target}')
        print(f'Verified, skip: {record["path"]}', flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    url = (f'https://huggingface.co/datasets/{source["repo_id"]}/resolve/'
           f'{source["revision"]}/{record["path"]}?download=true')
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > record['size']:
            raise ValueError(f'Partial download is larger than source: {partial}')
        if offset == record['size']:
            break
        print(f'Downloading {record["path"]}: {offset}/{record["size"]} bytes', flush=True)
        try:
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if response.status == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Server returned an unexpected byte range')
                    mode = 'ab'
                else:
                    mode = 'wb'  # Server ignored Range; restart the partial file.
                with partial.open(mode) as stream:
                    last_report = time.monotonic()
                    for chunk in iter(lambda: response.read(4 * 1024 * 1024), b''):
                        stream.write(chunk)
                        if time.monotonic() - last_report > 30:
                            print(f'{record["path"]}: {stream.tell()}/{record["size"]}', flush=True)
                            last_report = time.monotonic()
            if partial.stat().st_size != record['size']:
                raise OSError('Incomplete download')
            break
        except (OSError, TimeoutError) as error:
            if attempt == 4:
                raise
            print(f'Retrying: {error}', flush=True)
            time.sleep(2)
    if digest(partial) != record['sha256']:
        raise ValueError(f'SHA-256 mismatch: {partial}; inspect before retrying')
    partial.replace(target)
    print(f'Completed: {record["path"]}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/raw/OurSet'))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4, help='Concurrent source-file downloads')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    source = json.loads(SPEC.read_text(encoding='utf-8'))
    if not args.check_only:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            list(executor.map(lambda record: download_file(args.output, source, record), source['files']))
        print('All 27 official source files are ready.', flush=True)
        return 0
    missing = []
    for record in source['files']:
        path = args.output / record['path']
        if not path.exists():
            missing.append(record['path'])
        elif path.stat().st_size != record['size'] or digest(path) != record['sha256']:
            raise ValueError(f'File differs from official source: {path}')
    print(f'Verified: {len(source["files"]) - len(missing)}/27; missing: {len(missing)}')
    for path in missing:
        print(path)
    return int(bool(missing))


if __name__ == '__main__':
    raise SystemExit(main())
