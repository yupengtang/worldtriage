#!/usr/bin/env python3
"""Upload the checkpoints and the EPIC feature cache to the Hugging Face Hub.

Run only after signing in with `hf auth login`.  Nothing is uploaded unless
--yes is given; without it the script prints what it would upload.

    python hf/upload_to_hub.py --checkpoints CHECKPOINT_DIR [--features EPIC_CACHE_DIR] [--yes]
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

MODEL_REPO = "yupengtang/worldtriage"
DATA_REPO = "yupengtang/worldtriage-features"
HERE = Path(__file__).resolve().parent


def folder_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="EPIC cache folder of <video_id>.parquet files")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    # (repo id, repo type, local folder, folder inside the repo, files to send, card)
    plan = [(MODEL_REPO, "model", args.checkpoints, ".", ["*.pt", "*.json"], HERE / "model_card.md")]
    if args.features:
        plan.append((DATA_REPO, "dataset", args.features, "epic", ["*.parquet"], HERE / "dataset_card.md"))
    for repo, kind, folder, _, _, _ in plan:
        print(f"{repo} ({kind}): {folder} {folder_size(folder) / 1e9:.2f} GB")
    if not args.yes:
        print("dry run; pass --yes to upload")
        return
    api = HfApi()
    for repo, kind, folder, prefix, patterns, card in plan:
        api.create_repo(repo, repo_type=kind, private=args.private, exist_ok=True)
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo, repo_type=kind)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(folder), path_in_repo=prefix,
                          allow_patterns=patterns, commit_message="Add WorldTriage release files")
        print("uploaded", repo)


if __name__ == "__main__":
    main()
