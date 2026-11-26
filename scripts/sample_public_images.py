#!/usr/bin/env python3
"""Download selected original Oxford images using HTTP byte ranges, not whole ZIPs.

Requires requests. The output manifest records archive/member/CRC/source timestamp.
Images remain outside Git. Uses ZIP CRC verification and rejects ignored ranges.
"""
import argparse
import csv
import io
from pathlib import Path
import re
import time
import zipfile
import requests


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.session = requests.Session()
        self.downloaded_bytes = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError('Negative seek')
        return self.position

    def read(self, size=-1):
        size = self.size-self.position if size < 0 else min(size, self.size-self.position)
        if size <= 0:
            return b''
        if size > 64*1024*1024:
            raise ValueError('Unexpected request >64 MiB; refusing whole archive download')
        start, end = self.position, self.position + size - 1
        # Cache key prevents a CDN reusing a different partial response.
        url = self.url + f'?range_start={start}&range_end={end}'
        for attempt in range(4):
            try:
                with self.session.get(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
                                      stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/'):
                        raise RuntimeError('Server did not honor byte range')
                    data = response.content
                if len(data) != size:
                    raise IOError('Truncated byte range')
                self.position += size
                self.downloaded_bytes += size
                return data
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1+attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sequence', default='2024-03-12-keble-college-01')
    p.add_argument('--camera', default='cam0')
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--list-only', action='store_true')
    args = p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9-]+', args.sequence) or args.count < 1:
        p.error('Invalid sequence/count')
    archive_path = f'sequences/{args.sequence}/raw/images.zip'
    api = 'https://huggingface.co/api/datasets/ori-drs/oxford_spires_dataset'
    info = requests.get(api, timeout=30)
    info.raise_for_status()
    revision = info.json()['sha']
    response = requests.get(api + '/tree/' + revision + '/' + f'sequences/{args.sequence}/raw', timeout=30)
    response.raise_for_status()
    size = next(item['size'] for item in response.json() if item['path'] == archive_path)
    url = 'https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/resolve/' + revision + '/' + archive_path
    remote = RemoteZipFile(url, size)
    with zipfile.ZipFile(remote) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir() and entry.filename.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if args.list_only:
            print(f'{len(entries)} images; examples: {[e.filename for e in entries[:8]]}', flush=True)
            print('Directories:', sorted({str(Path(e.filename).parent) for e in entries})[:30], flush=True)
            return
        aliases = {'cam0': ('cam0', 'cam_front'), 'cam1': ('cam1', 'cam_left'), 'cam2': ('cam2', 'cam_right')}
        candidates = sorted([e for e in entries if any(name in Path(e.filename).parts for name in aliases.get(args.camera, (args.camera,)))], key=lambda e: e.filename)
        if not candidates:
            raise RuntimeError('No camera images matched; inspect with --list-only')
        if args.output.exists() and any(args.output.iterdir()):
            p.error('Choose an empty output directory')
        args.output.mkdir(parents=True, exist_ok=True)
        count = min(args.count, len(candidates))
        indices = [round((i+.5)*len(candidates)/count-.5) for i in range(count)]
        rows = []
        for index in indices:
            entry = candidates[index]
            data = archive.read(entry)  # verifies CRC
            name = f'{args.sequence}_{args.camera}_{Path(entry.filename).name}'
            (args.output / name).write_bytes(data)
            rows.append(dict(file=name, sequence=args.sequence, camera=args.camera, url=url,
                             member=entry.filename, crc32=f'{entry.CRC:08x}', bytes=len(data)))
            print(f'{len(rows)}/{count}: {entry.filename}', flush=True)
        with open(args.output / 'manifest.csv', 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Downloaded {remote.downloaded_bytes/2**20:.1f} MiB from {size/2**30:.1f} GiB archive')


if __name__ == '__main__':
    main()
