"""Run from code/ on Windows or Linux. curl resumes HTTP transfers without hf_xet."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import shutil

SIZES = {'ufm': 1713090876, 'mapanything': 4914062480}


def segmented(path, digest, url, size):
    chunks = path.parent / 'chunks_v01'
    chunks.mkdir(exist_ok=True, parents=True)
    step = 8 * 1024 * 1024
    starts = list(range(0, size, step))
    def get(start):
        end = min(start + step, size) - 1
        dest = chunks / str(start)
        if dest.is_file() and dest.stat().st_size == end-start+1:
            return dest
        tmp = dest.with_suffix('.tmp')
        for trial in range(6):
            proc = subprocess.run(['curl','-fsSL','--proto','=https','--proto-redir','=https',
                                   '--connect-timeout','25','--max-time','360','--speed-limit','1024',
                                   '--speed-time','75','-D','-','-r',f'{start}-{end}',
                                   '--max-filesize',str(end-start+1),'-o',str(tmp),url],stdout=subprocess.PIPE)
            lines = proc.stdout.decode('latin1').lower().splitlines()
            if any(line.startswith('http/') and ' 429' in line for line in lines):
                retry = next((line.split(':',1)[1].strip() for line in lines if line.startswith('retry-after:')), '')
                delay = max(120, int(retry) if retry.isdigit() else 120 * (trial+1))
                print('HTTP 429, waiting',delay,'seconds',flush=True)
                time.sleep(delay)
                continue
            if proc.returncode == 0 and tmp.stat().st_size == end-start+1:
                if f'content-range: bytes {start}-{end}/{size}' in lines:
                    tmp.replace(dest)
                    print('CHUNK OK',start,end,flush=True)
                    return dest
            print('Retry',start,proc.returncode,flush=True)
            time.sleep(4*(trial+1))
        raise RuntimeError(f'Range failed: {start}-{end}. Rerun to resume.')
    parts = [get(start) for start in starts]
    merged = chunks / 'assembled.part'
    with merged.open('wb') as out:
        for f in parts:
            with f.open('rb') as src:
                shutil.copyfileobj(src, out, 1024*1024)
    if not valid(merged, digest) or path.exists():
        raise SystemExit(f'Check SHA256 or existing destination: {path}')
    merged.rename(path)
    for f in parts:
        f.unlink()

MODELS = {
    'ufm': ('infinity1096/UFM-Base',
            'b11d1c27bb39edd59b95df365f1754d1500af14fdf40940f4826436a4a55fce6'),
    'mapanything': ('facebook/map-anything-apache',
                    'fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201'),
}


def valid(path, digest):
    if not path.is_file():
        return False
    if digest is None:
        try:
            data = json.loads(path.read_bytes())
            return isinstance(data, dict) and bool(data)
        except (UnicodeError, ValueError):
            return False
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest() == digest


def fetch(path, digest, url, check):
    if path.exists():
        if not valid(path, digest):
            raise SystemExit(f'Invalid existing file, preserved: {path}')
        print('OK', path)
        return
    if check:
        raise SystemExit(f'Missing: {path}')
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + '.part')
    if not valid(part, digest):
        for attempt in range(1, 7):
            print('Attempt', attempt, url, flush=True)
            cmd = ['curl', '-fL', '--proto', '=https', '--proto-redir', '=https',
                   '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '90',
                   '-sS','-D','-','-C', '-', '-o', str(part), url]
            result = subprocess.run(cmd,stdout=subprocess.PIPE)
            if any(line.startswith(b'HTTP/') and b' 429' in line for line in result.stdout.splitlines()):
                if attempt == 6:
                    raise SystemExit('HTTP 429. Resume later.')
                print('HTTP 429, waiting',120*attempt,'seconds',flush=True)
                time.sleep(120*attempt)
                continue
            if result.returncode == 0:
                if not valid(part, digest):
                    raise SystemExit(f'Invalid response or checksum mismatch, preserved: {part}')
                break
            if result.returncode in (22, 33, 60) or attempt == 6:
                raise SystemExit(f'curl failed ({result.returncode}). Partial data preserved: {part}')
            time.sleep(5 * attempt)
    if path.exists():
        raise SystemExit(f'File appeared during transfer: {path}')
    part.rename(path)
    print('OK', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--chunks', action='store_true')
    args = parser.parse_args()
    if not Path('compare').is_dir():
        parser.error('Run from mstd/code')
    repo, digest = MODELS[args.model]
    host = 'hf-mirror.com' if args.mirror else 'huggingface.co'
    folder = Path('compare/weights') / repo.split('/')[-1]
    for name, expected in [('config.json', None), ('model.safetensors', digest)]:
        url = f'https://{host}/{repo}/resolve/main/{name}'
        if args.chunks and not args.check and expected and not (folder/name).exists():
            segmented(folder/name, expected, url, SIZES[args.model])
        else:
            fetch(folder / name, expected, url, args.check)
    print('WEIGHTS OK', folder, 'SHA256', digest)
