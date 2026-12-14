"""Fetch the official JAX checkpoint, with HTTP resume and MD5 verification."""
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from openpi.shared.model_paths import PRETRAINED_ROOT

def valid(item, path):
    if not path.exists() or path.stat().st_size != int(item['size']):
        return False
    if item.get('md5Hash'):
        with path.open('rb') as f:
            return base64.b64encode(hashlib.file_digest(f, 'md5').digest()).decode() == item['md5Hash']
    import google_crc32c
    checksum = google_crc32c.Checksum()
    with path.open('rb') as f:
        while block := f.read(8 * 1024 * 1024):
            checksum.update(block)
    return base64.b64encode(checksum.digest()).decode() == item['crc32c']

def fetch_large(item, target):
    if valid(item, target):
        return
    size = int(item['size'])
    target.parent.mkdir(parents=True, exist_ok=True)
    chunks = target.with_name(target.name + '.chunks')
    chunks.mkdir(exist_ok=True)
    blocksize = 8 * 1024 * 1024
    def chunk(start):
        end = min(start + blocksize, size) - 1
        part = chunks / str(start)
        if part.exists() and part.stat().st_size == end-start+1:
            return
        for attempt in range(100):
            try:
                url = 'https://storage.googleapis.com/openpi-assets/' + item['name']
                offset = part.stat().st_size if part.exists() else 0
                req = urllib.request.Request(url,headers={'Range':f'bytes={start+offset}-{end}'})
                with urllib.request.urlopen(req,timeout=20) as response:
                    if response.status != 206:
                        raise IOError('Server ignored range')
                    with part.open('ab') as dst:
                        while payload := response.read1(256 * 1024):
                            dst.write(payload)
                if part.stat().st_size != end-start+1:
                    raise IOError('Truncated range')
                return
            except Exception:
                if part.exists() and part.stat().st_size == end-start+1:
                    return
                if attempt==99:
                    raise
                time.sleep(0.5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('PIPER_DOWNLOAD_WORKERS','16'))) as pool:
        list(pool.map(chunk,range(0,size,blocksize)))
    part = target.with_name(target.name+'.partial')
    with part.open('wb') as dst:
        for start in range(0,size,blocksize):
            dst.write((chunks/str(start)).read_bytes())
    if not valid(item, part):
        raise ValueError(f'CRC32C mismatch: {target.name}')
    part.replace(target)
    for p in chunks.iterdir():
        p.unlink()
    chunks.rmdir()
    algorithm = 'MD5' if item.get('md5Hash') else 'CRC32C'
    print(f'OK {algorithm} {target.name} ({size} bytes)',flush=True)

def fetch(item, target):
    if int(item['size']) > 4 * 1024 * 1024:
        return fetch_large(item, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    size = int(item['size'])
    if target.exists() and target.stat().st_size == size:
        with target.open('rb') as f:
            if base64.b64encode(hashlib.file_digest(f, 'md5').digest()).decode() == item['md5Hash']:
                return
        raise ValueError(f'Checksum mismatch: {target}')
    part = target.with_name(target.name + '.partial')
    for attempt in range(6):
        try:
            offset = part.stat().st_size if part.exists() else 0
            url = 'https://storage.googleapis.com/openpi-assets/' + urllib.parse.quote(item['name'], safe='/')
            req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(req, timeout=60) as src:
                resume = offset and src.status == 206
                with part.open('ab' if resume else 'wb') as dst:
                    while block := src.read(4 * 1024 * 1024):
                        dst.write(block)
            if part.stat().st_size != size:
                raise IOError(f'Incomplete download: {target.name}')
            with part.open('rb') as f:
                if base64.b64encode(hashlib.file_digest(f, 'md5').digest()).decode() != item['md5Hash']:
                    part.unlink()
                    raise ValueError('MD5 mismatch')
            part.replace(target)
            print(f'OK {target.name} ({size} bytes)', flush=True)
            return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 15))

def main():
    url = 'https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints/pi05_base/&maxResults=1000'
    with urllib.request.urlopen(url, timeout=30) as f:
        listing = json.load(f)
    if listing.get('nextPageToken'):
        raise RuntimeError('Unexpected paginated checkpoint listing')
    items = listing['items']
    dest = PRETRAINED_ROOT / 'pi05_base'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'download_manifest.json').write_text(json.dumps(items, indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('PIPER_DOWNLOAD_FILES','2'))) as pool:
        futures = [pool.submit(fetch, x, dest / x['name'].removeprefix('checkpoints/pi05_base/')) for x in items]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    # Tokenizer is shared with the upstream tokenizer implementation.
    tok = PRETRAINED_ROOT / 'paligemma_tokenizer.model'
    with urllib.request.urlopen('https://storage.googleapis.com/storage/v1/b/big_vision/o/paligemma_tokenizer.model', timeout=30) as f:
        item = json.load(f)
    item['name'] = 'paligemma_tokenizer.model'
    # Different bucket, same integrity checks; handle separately.
    with urllib.request.urlopen('https://storage.googleapis.com/big_vision/paligemma_tokenizer.model', timeout=60) as f:
        payload = f.read()
    assert len(payload) == int(item['size'])
    assert base64.b64encode(hashlib.md5(payload).digest()).decode() == item['md5Hash']
    tok.write_bytes(payload)
    (PRETRAINED_ROOT / 'tokenizer_manifest.json').write_text(json.dumps(item, indent=2))
    report = {'status':'passed', 'source':'gs://openpi-assets/checkpoints/pi05_base',
              'checkpoint_files':len(items), 'checkpoint_bytes':sum(int(x['size']) for x in items),
              'verification':'official MD5 or CRC32C for every checkpoint file; tokenizer MD5',
              'tokenizer_bytes':len(payload)}
    (ROOT/'reports/pretrained_validation.json').write_text(json.dumps(report,indent=2))
    print('VERIFIED: complete pi05_base and tokenizer', flush=True)

if __name__ == '__main__':
    main()
