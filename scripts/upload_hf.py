#!/usr/bin/env python3
"""Upload an explicitly selected staged folder; authenticate with hf auth login."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--repo-id', required=True)
    p.add_argument('--repo-type', choices=['model', 'dataset'], required=True)
    p.add_argument('--path-in-repo', default='')
    p.add_argument('--private', action='store_true')
    a = p.parse_args()
    if not (a.folder / 'README.md').is_file() or not (a.folder / 'SHA256SUMS').is_file():
        raise SystemExit('Use a folder created by prepare_hf_release.py --materialize.')
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=a.repo_id, repo_type=a.repo_type, private=a.private, exist_ok=True)
    print(api.upload_folder(repo_id=a.repo_id, repo_type=a.repo_type,
                            folder_path=str(a.folder), path_in_repo=a.path_in_repo,
                            ignore_patterns=['.cache/**'],
                            commit_message='Publish curated MemCountAct artifacts'))


if __name__ == '__main__':
    main()
