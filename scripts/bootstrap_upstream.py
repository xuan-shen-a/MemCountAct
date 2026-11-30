#!/usr/bin/env python3
"""Reconstruct the tested source without bundling a second upstream repository."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

RELEASE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, default=RELEASE / 'workdir')
    p.add_argument('--upstream-local', type=Path,
                   help='Offline test: extract the pinned commit from this local repository')
    a = p.parse_args()
    workspace = a.workspace.resolve()
    target = workspace / 'sam2act'
    if target.exists():
        raise SystemExit(f'Refusing to overwrite {target}; choose a new workspace.')
    if workspace == RELEASE or RELEASE.is_relative_to(workspace):
        raise SystemExit('Use an isolated workspace, not the release directory or its parent.')
    meta = json.loads((RELEASE / 'UPSTREAM.json').read_text())
    workspace.mkdir(parents=True, exist_ok=True)
    if a.upstream_local:
        # tar extraction is restricted to the trusted, pinned Git archive.
        import tarfile
        import tempfile
        actual = subprocess.check_output(
            ['git', '-C', str(a.upstream_local), 'rev-parse', meta['commit']], text=True).strip()
        assert actual == meta['commit']
        target.mkdir()
        with tempfile.TemporaryFile() as stream:
            subprocess.run(['git', '-C', str(a.upstream_local), 'archive', meta['commit']],
                           stdout=stream, check=True)
            stream.seek(0)
            with tarfile.open(fileobj=stream) as archive:
                archive.extractall(target, filter='data')
    else:
        subprocess.run(['git', 'clone', '--no-checkout', meta['repository'], str(target)], check=True)
        subprocess.run(['git', '-C', str(target), 'checkout', '--detach', meta['commit']], check=True)
    patch = str(RELEASE / 'patches/sam2act.patch')
    subprocess.run(['git', 'apply', '--check', patch], cwd=target, check=True)
    subprocess.run(['git', 'apply', patch], cwd=target, check=True)
    ignored = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(RELEASE / 'overlay', target, dirs_exist_ok=True, ignore=ignored)
    shutil.copytree(RELEASE / 'docker', workspace / 'docker', dirs_exist_ok=True, ignore=ignored)
    metadata = workspace / 'docker/sam2act/long-data96-k123-20261124'
    metadata.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RELEASE / 'metadata/train96-manifest.json', metadata / 'manifest96.json')
    expected = json.loads((RELEASE / 'metadata/source-sha256.json').read_text())
    for name, digest in expected.items():
        actual = hashlib.sha256((target / name).read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f'Source checksum mismatch: {name}')
    print(f'Verified {len(expected)} source files. Bind {workspace} to /workspace in Docker.')
    print('Next: docs/INSTALL.md; models, simulator and data are separate downloads.')


if __name__ == '__main__':
    main()
