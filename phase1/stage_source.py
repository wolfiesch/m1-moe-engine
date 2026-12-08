#!/usr/bin/env python3
"""Stage one pinned HF snapshot on the mounted T5. No HF cache or executable model code."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

REPO = 'Qwen/Qwen4-35B-A3B'
REV = 'e45bb9529f2e6c3f4c2c91984926a3e1619f296d'
T5 = Path('/mnt/t5-scratch')
PRIVATE = T5 / f'm1moe-{os.getuid()}'
GIB = 1 << 30
METADATA = {'LICENSE', 'config.json', 'generation_config.json', 'model.safetensors.index.json',
            'tiktoken.model', 'tokenizer_config.json', 'tokenizer-compat/tokenizer.json',
            'tokenizer-compat/tokenizer_config.json', 'tokenizer-compat/chat_template.jinja',
            'tokenizer-compat/vocab.json', 'tokenizer-compat/merges.txt'}


def space(size=0):
    for volume, reserve, need in [(Path('/'), 50, 0), (T5, 30, size)]:
        free = shutil.disk_usage(volume).free
        if free < (reserve + 2) * GIB + need:
            raise RuntimeError(f'{volume}: {free} bytes available; require {reserve} GiB floor, 2 GiB margin, {need} more bytes')


def digest(path, lfs):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def stage(directory):
    if (directory.parent.parent != PRIVATE or not T5.is_mount() or not directory.parent.is_dir()
            or directory.resolve() != directory or directory.parent.stat().st_uid != os.getuid()
            or not re.fullmatch(r'phase1-run\.[A-Za-z0-9]{8}', directory.parent.name) or directory.name != 'source'):
        raise RuntimeError('refusing to stage outside an owned run on the mounted T5')
    directory.mkdir(mode=0o700, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true', timeout=30) as response:
        info = json.load(response)
    if info['sha'] != REV:
        raise ValueError('unexpected snapshot identity')
    files = {f['rfilename']: f for f in info['siblings'] if f['rfilename'] in METADATA or re.fullmatch(r'model-\d{5}-of-00033\.safetensors', f['rfilename'])}
    shards = {f'model-{n:05}-of-00033.safetensors' for n in range(1, 34)}
    if set(files) != METADATA | shards:
        raise ValueError('incomplete or ambiguous pinned source file list')
    space(sum(f['size'] for n, f in files.items() if not (directory / n).is_file()))
    receipt = {'repo': REPO, 'revision': REV, 'files': {}}
    for name in sorted(files, key=lambda n: (n in shards, n)):
        item = files[name]; lfs = item.get('lfs'); size = item['size']
        dest = directory / name; dest.parent.mkdir(exist_ok=True)
        part = dest.with_suffix(dest.suffix + '.part')
        checksum = lfs['sha256'] if lfs else item['blobId']
        if not dest.exists():
            space(size)
            # Resume an interrupted single-file transfer without a second copy.
            if not part.exists() or part.stat().st_size != size:
                subprocess.run(['curl', '-fsSL', '--retry', '3', '--connect-timeout', '20', '--max-time', '1800',
                                '--max-filesize', str(size), '-C', '-', '-o', str(part),
                                f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'], check=True)
            candidate = part
        else:
            candidate = dest
        if candidate.stat().st_size != size or digest(candidate, lfs) != checksum:
            raise ValueError(f'{name}: content verification failed')
        if candidate == part:
            part.rename(dest)
        receipt['files'][name] = {'bytes': size, 'sha256' if lfs else 'git_blob_sha1': checksum}
        print(f'verified {name} {size}', flush=True)
    index = json.loads((directory / 'model.safetensors.index.json').read_bytes())
    if set(index['weight_map'].values()) != shards:
        raise ValueError('weight map and staged shards disagree')
    (directory / '.source.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    stage(Path(sys.argv[1]))
