"""Deploy Raasta as a Hugging Face Docker Space (docs/runbook_hosting.md section 4).

Needs HF_TOKEN (write access) in .env, never printed. Stages only what the image needs (no .env, caches, raw frames, node_modules)
in a temporary folder, then uploads it; Hugging Face builds the Dockerfile there. Run `raasta api pack ...` and
`(cd web && npm run build)` first.

    uv run --with huggingface_hub python scripts/deploy_hf.py --name raasta [--private]
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

FRONT = """---
title: Raasta
emoji: 🛣️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

"""
COPY = [
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    "src",
    "configs",
    "metrics",
    "tests/fixtures",
    "serve/data",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="raasta")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    load_dotenv(".env")
    token = os.environ.get("HF_TOKEN", "").strip().strip("\"'")
    if not token:
        raise SystemExit("HF_TOKEN is not set in .env")
    if not Path("web/dist/index.html").exists():
        raise SystemExit("build the web app first: (cd web && npm run build)")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo = f"{user}/{a.name}"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for item in COPY:
            src = Path(item)
            dst = root / item
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
            else:
                shutil.copy2(src, dst)
        shutil.copytree(
            "web", root / "web", ignore=shutil.ignore_patterns("node_modules", ".DS_Store")
        )
        (root / "README.md").write_text(FRONT + Path("README.md").read_text())
        size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9
        print(f"staged {size:.2f} GB for {repo}")
        api.create_repo(
            repo, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True
        )
        api.upload_folder(
            folder_path=str(root), repo_id=repo, repo_type="space", commit_message="Deploy Raasta"
        )
    print(f"https://huggingface.co/spaces/{repo}  (app: https://{user.lower()}-{a.name}.hf.space)")


if __name__ == "__main__":
    main()
