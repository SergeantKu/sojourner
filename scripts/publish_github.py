"""Create a public GitHub repository for Sojourner and push the current branch.

Uses only the Python standard library. Your token is passed through environment
variables to git and is never written into .git/config or any file in the repo.

Usage:
    export GITHUB_TOKEN=ghp_...        # classic token with `repo` scope
    python scripts/publish_github.py

    # Or pass the token inline / target a specific owner:
    python scripts/publish_github.py --token ghp_... --owner <your-login>

    # Preview without creating anything:
    python scripts/publish_github.py --dry-run
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"
DEFAULT_REPO = "sojourner"
DEFAULT_DESC = (
    "Sojourner AI: a from-scratch stdlib local coding agent with an environment-verified "
    "self-evolution loop, local OpenAI-compatible server and compliant LoRA/QLoRA SFT "
    "pipeline for DeepSeek open-weight models. MIT licensed."
)
TOPICS = ["ai", "agent", "llm", "local-ai", "deepseek", "lora", "sft", "tool-use", "self-evolution"]


class GitHubError(RuntimeError):
    pass


def _request(method: str, path: str, token: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "sojourner-publish/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise GitHubError(f"{method} {path} -> HTTP {exc.code}: {detail[:400]}") from exc


def _git(args: list[str], env: dict | None = None) -> str:
    proc = subprocess.run(["git", *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise GitHubError(f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()[:400]}")
    return proc.stdout.strip()


def _auth_env(token: str) -> dict:
    """Inject an ephemeral Basic Authorization header for git, without storing the token."""
    encoded = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.extraheader"
    env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {encoded}"
    return env


def _set_project_urls(url: str) -> bool:
    """Write the real repository URL into pyproject.toml; return True if changed."""
    p = ROOT / "pyproject.toml"
    text = p.read_text(encoding="utf-8")
    block = f'[project.urls]\nHomepage = "{url}"\nSource = "{url}"\n'
    if "[project.urls]" in text:
        text = re.sub(r"\[project\.urls\][\s\S]*?(?=\n\[|\Z)", block, text).rstrip() + "\n"
    else:
        text = text.rstrip() + "\n\n" + block
    if text == p.read_text(encoding="utf-8"):
        return False
    p.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish Sojourner to GitHub")
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN"),
                        help="GitHub personal access token with `repo` scope (or GITHUB_TOKEN)")
    parser.add_argument("--owner", default=None, help="GitHub user/org (default: token owner)")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--description", default=DEFAULT_DESC)
    parser.add_argument("--private", action="store_true", help="create a private repo instead of public")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print("dry-run: would create public repository "
              f"{args.owner or '<authenticated-user>'}/{args.repo} and push branch "
              f"{_git(['rev-parse', '--abbrev-ref', 'HEAD'])}")
        return 0
    if not args.token:
        print("Missing GitHub token. Set GITHUB_TOKEN or pass --token.", file=sys.stderr)
        return 2

    user = _request("GET", "/user", args.token)
    owner = args.owner or user["login"]
    slug = f"{owner}/{args.repo}"

    try:
        repo = _request("GET", f"/repos/{slug}", args.token)
        print(f"repository already exists: {repo['html_url']}")
    except GitHubError as exc:
        if "HTTP 404" not in str(exc):
            raise
        repo = _request("POST", "/user/repos", args.token, {
            "name": args.repo,
            "description": args.description,
            "private": args.private,
            "has_issues": True,
            "has_wiki": False,
            "has_projects": False,
            "auto_init": False,
        })
        print(f"created repository: {repo['html_url']}")

    if not args.private:
        try:
            _request("PUT", f"/repos/{slug}/topics", args.token, {"names": TOPICS})
        except GitHubError as exc:
            print(f"warning: could not set topics: {exc}", file=sys.stderr)

    if _set_project_urls(repo["html_url"]):
        _git(["add", "pyproject.toml"])
        if _git(["status", "--porcelain", "pyproject.toml"]):
            _git(["commit", "-m", "chore: set GitHub repository URLs"])

    remote = f"https://github.com/{slug}.git"
    existing = _git(["remote"])
    if "origin" in existing.splitlines():
        _git(["remote", "set-url", "origin", remote])
    else:
        _git(["remote", "add", "origin", remote])

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"])
    env = _auth_env(args.token)
    _git(["push", "-u", "origin", branch], env=env)
    print(f"published: {repo['html_url']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GitHubError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
