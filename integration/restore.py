"""Verify and install just the model tensors from a local release zip."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def restore(archive, root=ROOT):
    manifest = json.loads((root/'checkpoints/weights.json').read_text())
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=root/'checkpoints') as tmp:
        staged = []
        for name, expected in manifest.items():
            dst = (root/name).resolve()
            if not dst.is_relative_to(root/'checkpoints') or dst.suffix not in ('.pt','.safetensors'):
                raise ValueError('Invalid model path')
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 128*1024**2:
                raise ValueError(f'Missing, duplicated or oversized file: {name}')
            if dst.exists() and digest(dst)!=expected:
                raise FileExistsError(f'Preserving different local file: {name}')
            tmp_file = Path(tmp)/str(len(staged))
            with z.open(name) as source, tmp_file.open('xb') as output:
                shutil.copyfileobj(source,output)
            if digest(tmp_file)!=expected:
                raise ValueError(f'Unexpected checksum: {name}')
            staged.append((tmp_file,dst))
        for tmp_file,dst in staged:
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True)
                os.link(tmp_file,dst)
    print('Verified both local models and installed any missing weights.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    restore(p.parse_args().archive)
