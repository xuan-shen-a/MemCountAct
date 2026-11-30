#!/usr/bin/env python3
"""Stage a selected model/data package. Default is a read-only size preview."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

RELEASE = Path(__file__).resolve().parents[1]
MODEL = 'long_event_skills_20261128_v2_gt'
BASELINE = 'long_paired_actions_20261127_gt'
TASK = 'put_block_back_long'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def link_or_copy(source, target):
    # Resolve model bundle links: uploads must not depend on the original tree.
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True,
                   help='Original workspace containing sam2act/ and docker/')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--part', choices=['model', 'train', 'val', 'evaluation'], required=True)
    p.add_argument('--language-cache', type=Path,
                   default=RELEASE.parent / 'hf-assets/language_cache.npz')
    p.add_argument('--materialize', action='store_true', help='Actually create the previewed package')
    a = p.parse_args()
    root = a.workspace.resolve()
    project = root / 'sam2act/sam2act'
    scripts = root / 'docker/sam2act'
    out = a.output.resolve() / a.part
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}; use a new output directory.')
    if out == root or root.is_relative_to(out):
        raise SystemExit('Output cannot be the source workspace or its ancestor.')
    files = []
    episodes = []
    if a.part == 'model':
        for model, subdir in [(MODEL, 'candidate'), (BASELINE, 'baseline')]:
            folder = project / 'runs' / model
            for name in ['model_plus_last.pth', 'exp_cfg_plus.yaml', 'mvt_cfg_plus.yaml',
                         'full_episode_config.json']:
                files.append((folder / name, Path(subdir) / name))
        candidate = project / 'runs' / MODEL
        for name in ['event_observer.pt', 'skill_selector.pt', 'event_pipeline.json']:
            files.append((candidate / name, Path('candidate') / name))
        files += [(candidate / 'event_observer.pt', Path('candidate/event_bundle/observer_vision/model.pt')),
                  (candidate / 'skill_selector.pt', Path('candidate/event_bundle/skill_selector.pt'))]
        # Original language embeddings avoid publishing the large derived replay.
        if a.language_cache.is_file():
            files.append((a.language_cache, Path('language_cache.npz')))
    elif a.part in ('train', 'val'):
        split = 'train96' if a.part == 'train' else 'val'
        folder = project / 'data_memory' / split / TASK / 'all_variations/episodes'
        episodes = sorted(folder.glob('episode*'), key=lambda x: int(x.name[7:]))
        expected = 96 if a.part == 'train' else 12
        if len(episodes) != expected:
            raise SystemExit(f'Expected {expected} episodes, found {len(episodes)}')
        # rglob follows an episode directory passed as its root; stored links are
        # dereferenced again by tarfile below, including train96's episode views.
        for ep in episodes:
            files += [(f, Path(split) / f.relative_to(folder.parents[2]))
                      for f in ep.rglob('*') if f.is_file()]
    else:
        folder = scripts / 'long-event-expansion-20261130'
        files += [(f, f.relative_to(folder)) for f in (folder / 'fixtures').glob('*') if f.is_file()]
        for name in ['protocol.json', 'analysis.json', 'episodes.csv', 'fixture_hashes.json',
                     'final_audit.json', 'additional_frozen_config_hashes.json',
                     'fixtures_complete.json', 'result.json', 'completion.json', 'failure_analysis.json']:
            files.append((folder / name, Path(name)))
        # Publish final robot runs only, not preflight/debugging folders.
        groups = sorted({p.parent.parent for p in folder.glob('*/events/episode*/events.jsonl')})
        # groups above are each group's events/ directory; preserve its parent.
        for events_dir in groups:
            files += [(f, f.relative_to(folder)) for f in events_dir.rglob('*')
                      if f.is_file() and f.name in ['events.jsonl', 'motion-web.mp4', 'summary.json']]
            for name in ['event_summary.json', 'reset_verification.json', 'timing_protocol.json']:
                f = events_dir.parent / name
                if f.is_file():
                    files.append((f, f.relative_to(folder)))
        for f in folder.glob('*/val_traces/**/*'):
            if f.is_file():
                files.append((f, f.relative_to(folder)))
    missing = [str(src) for src, _ in files if not src.is_file()]
    if missing:
        raise SystemExit('Missing required files: ' + ', '.join(missing))
    size = sum(src.stat().st_size for src, _ in files)
    print(json.dumps({'part': a.part, 'files': len(files), 'source_bytes': size,
                      'output': str(out), 'materialize': a.materialize,
                      'symlinks': 'dereference; actual data, not link-only archives'}, indent=2))
    if not a.materialize:
        return
    out.mkdir(parents=True)
    if a.part == 'model':
        for source, relative in files:
            link_or_copy(source, out / relative)
        shutil.copy2(RELEASE / 'docs/HF_MODEL_CARD.md', out / 'README.md')
    else:
        # Each training shard contains 12 complete episodes, unchanged RLBench
        # directory names and physical trace labels. PNGs need no recompression.
        if episodes:
            split = 'train96' if a.part == 'train' else 'val'
            for start in range(0, len(episodes), 12):
                name = out / f'{split}-{start:03d}-{min(start+11,len(episodes)-1):03d}.tar'
                with tarfile.open(name, 'w', dereference=True) as tar:
                    for ep in episodes[start:start+12]:
                        tar.add(ep, arcname=f'{split}/{TASK}/all_variations/episodes/{ep.name}')
            if a.part == 'train':
                shutil.copy2(RELEASE / 'metadata/train96-manifest.json', out / 'manifest96.json')
        else:
            with tarfile.open(out / 'evaluation.tar', 'w', dereference=True) as tar:
                for source, relative in files:
                    tar.add(source, arcname=str(relative), recursive=False)
        shutil.copy2(RELEASE / 'docs/HF_DATASET_CARD.md', out / 'README.md')
    checks = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out / 'SHA256SUMS').write_text(''.join(f'{digest}  {name}\n' for name, digest in checks.items()))
    print('Staged locally. Nothing has been uploaded. Model hardlinks must be treated as read-only.')


if __name__ == '__main__':
    main()
