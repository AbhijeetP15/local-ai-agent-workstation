"""Deploy the public demo to a free Hugging Face Docker Space.

Run by .github/workflows/deploy.yml on every push to main. Needs:
  HF_TOKEN       a Hugging Face token with write access
  HF_SPACE       optional, defaults to "<your-hf-username>/local-ai-agent-workstation"
  GROQ_API_KEY   (and/or GOOGLE_API_KEY) stored as Space secrets for the LLM
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = [
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "app.py",
    "LICENSE",
    "workstation",
    "sample_workspace",
    "evals",
]

SPACE_README = """---
title: Local AI Agent Workstation
emoji: 🖥️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
license: mit
short_description: LangGraph multi-agent + MCP tools + RAG + human approval
---

Live demo of [local-ai-agent-workstation](https://github.com/{repo}). Runs in a sandboxed demo mode
on a free-tier LLM API. Clone the repo to run it fully locally with Ollama.
"""


def main() -> None:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    space = os.getenv("HF_SPACE") or f"{api.whoami()['name']}/local-ai-agent-workstation"
    provider = os.getenv("WS_LLM_PROVIDER") or "groq"
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

    for key in ("GROQ_API_KEY", "GOOGLE_API_KEY"):
        if os.getenv(key):
            api.add_space_secret(space, key, os.environ[key])
    api.add_space_variable(space, "WS_LLM_PROVIDER", provider)
    api.add_space_variable(space, "WS_DEMO_MODE", "true")
    if os.getenv("WS_MODEL"):
        api.add_space_variable(space, "WS_MODEL", os.environ["WS_MODEL"])

    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        for name in INCLUDE:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, staging / name, ignore=shutil.ignore_patterns("__pycache__", "results"))
            else:
                shutil.copy2(src, staging / name)
        repo = os.getenv("GITHUB_REPOSITORY", "AbhijeetP15/local-ai-agent-workstation")
        (staging / "README.md").write_text(SPACE_README.replace("{repo}", repo), encoding="utf-8")
        api.upload_folder(
            folder_path=str(staging),
            repo_id=space,
            repo_type="space",
            commit_message=f"Deploy {os.getenv('GITHUB_SHA', 'local')[:7]}",
            delete_patterns=["*"],
        )
    print(f"Deployed to https://huggingface.co/spaces/{space}")
    app_url = f"https://{space.replace('/', '-').replace('_', '-').replace('.', '-').lower()}.hf.space"
    print(f"Live app: {app_url}")
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"space_url=https://huggingface.co/spaces/{space}\napp_url={app_url}\n")


if __name__ == "__main__":
    main()
