#!/usr/bin/env python3
"""Interactive private-release weight fetcher using GitHub CLI (`gh`) OAuth.

Downloads user-owned DSEE weight files (`*.bin`) from a **private** GitHub repository
release into local `vendor/` (gitignored) and verifies their SHA-256 checksums.

This script never embeds credentials or proprietary binaries; it asks for your
interactive GitHub permission via `gh auth login` whenever needed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from verify_vendor_assets import EXPECTED_ASSETS, sha256_file

REQUIRED_WEIGHTS = ("dsx_param_file.bin",)
OPTIONAL_DRANGEPARA = (
    "DrangeparaAAC64.bin",
    "DrangeparaAAC128.bin",
    "DrangeparaAAC256.bin",
    "DrangeparaMP3_128.bin",
    "DrangeparaMP3_160.bin",
    "DrangeparaMP3_192.bin",
    "DrangeparaPCM441.bin",
    "DrangeparaPCM48.bin",
)
DRANGEPARA_EXPECTED_BYTES = 426_576


def _clean_env(ignore_env_token: bool) -> dict[str, str]:
    env = os.environ.copy()
    if ignore_env_token:
        env.pop("GH_TOKEN", None)
        env.pop("GITHUB_TOKEN", None)
    return env


def ensure_gh_installed() -> str:
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError(
            "GitHub CLI (`gh`) is not installed or not on PATH. "
            "Install it from https://cli.github.com/ and retry."
        )
    return gh


def ensure_gh_auth(gh: str, account: str | None, env: dict[str, str]) -> None:
    """Verify GitHub CLI auth; interactively request browser OAuth permission if needed."""
    status = subprocess.run([gh, "auth", "status"], env=env, capture_output=True, text=True)
    if status.returncode != 0:
        print("[auth] GitHub CLI is not authenticated. Launching interactive browser authorization...")
        subprocess.run([gh, "auth", "login", "--web", "--git-protocol", "https", "--scopes", "repo"], env=env, check=True)
        return

    if account:
        # Check if the requested account is already logged in; switch or prompt login
        sw = subprocess.run([gh, "auth", "switch", "--user", account], env=env, capture_output=True, text=True)
        if sw.returncode != 0:
            print(f"[auth] Account '{account}' is not logged in yet. Requesting interactive authorization...")
            subprocess.run(
                [gh, "auth", "login", "--web", "--git-protocol", "https", "--scopes", "repo"],
                env=env,
                check=True,
            )
            subprocess.run([gh, "auth", "switch", "--user", account], env=env, check=True)


def verify_downloaded_weights(dest: Path) -> bool:
    ok = True
    for name in REQUIRED_WEIGHTS:
        path = dest / name
        if not path.is_file():
            print(f"[MISSING] {name}")
            ok = False
            continue
        exp_size, exp_sha, _ = EXPECTED_ASSETS[name]
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_size != exp_size or actual_sha != exp_sha:
            print(f"[MISMATCH] {name}: size={actual_size} (exp {exp_size}), sha256={actual_sha}")
            ok = False
        else:
            print(f"[OK] {name} ({actual_size:,} bytes, SHA-256 verified)")

    dr_found = 0
    for name in OPTIONAL_DRANGEPARA:
        path = dest / name
        if not path.is_file():
            continue
        dr_found += 1
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        if name in EXPECTED_ASSETS:
            exp_size, exp_sha, _ = EXPECTED_ASSETS[name]
            if actual_size != exp_size or actual_sha != exp_sha:
                print(f"[MISMATCH] {name}: size={actual_size} (exp {exp_size}), sha256={actual_sha}")
                ok = False
            else:
                print(f"[OK] {name} ({actual_size:,} bytes, SHA-256 verified)")
        elif actual_size != DRANGEPARA_EXPECTED_BYTES:
            print(f"[MISMATCH] {name}: size={actual_size} (exp {DRANGEPARA_EXPECTED_BYTES})")
            ok = False
        else:
            print(f"[OK] {name} ({actual_size:,} bytes, sha256={actual_sha[:16]}...)")

    if dr_found == 0:
        print("[MISSING] No Drangepara*.bin files found")
        ok = False
    else:
        print(f"[SUMMARY] Verified {dr_found}/8 Drangepara*.bin weight variants.")
    return ok


def print_setup_instructions(repo: str, tag: str) -> None:
    print(
        f"""
One-time setup (run locally on the machine that holds your extracted .bin files):

  1. Create a PRIVATE repository (only you can access it):
     gh repo create {repo} --private

  2. Upload your local .bin files as a private Release asset:
     gh release create {tag} \\
       "dsx_param_file.bin" "DrangeparaPCM48.bin" "DrangeparaAAC128.bin" \\
       -R {repo} --title "Private DSEE Weights ({tag})" --notes "Personal backup only"

  3. On any of your devices, fetch & verify into local gitignored vendor/:
     python tools/fetch_weights.py --repo {repo} --tag {tag}
""".strip()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download & verify private DSEE weights from your own private GitHub Release."
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("DSEE_PRIVATE_WEIGHTS_REPO", "ooyang0325/dsee-weights-private"),
        help="Your private GitHub repo in owner/name form (default: ooyang0325/dsee-weights-private)",
    )
    parser.add_argument("--tag", default="v1", help="Release tag to download from (default: v1)")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("vendor"),
        help="Local destination directory (default: vendor/, gitignored)",
    )
    parser.add_argument(
        "--account",
        default=None,
        help="Optional GitHub username to switch/authorize with `gh auth` (e.g. ooyang0325)",
    )
    parser.add_argument(
        "--ignore-env-token",
        action="store_true",
        help="Ignore GH_TOKEN/GITHUB_TOKEN env vars so `gh` uses your keyring account",
    )
    parser.add_argument(
        "--setup-help",
        action="store_true",
        help="Print one-time commands for creating your private weights release and exit",
    )
    args = parser.parse_args(argv)

    if args.setup_help:
        print_setup_instructions(args.repo, args.tag)
        return 0

    gh = ensure_gh_installed()
    env = _clean_env(args.ignore_env_token or args.account is not None)
    ensure_gh_auth(gh, args.account, env)

    args.dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        gh,
        "release",
        "download",
        args.tag,
        "-R",
        args.repo,
        "-D",
        str(args.dest),
        "--pattern",
        "*.bin",
        "--clobber",
    ]
    print(f"[fetch] Downloading private release '{args.tag}' from {args.repo} -> {args.dest} ...")
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0:
        print(
            "\n[error] Download failed. Confirm the private repo/release exists and you are logged in "
            "with the owning account (run with `--setup-help` for one-time upload commands).",
            file=sys.stderr,
        )
        return res.returncode

    print("\n[verify] Checking SHA-256 checksums...")
    return 0 if verify_downloaded_weights(args.dest) else 1


if __name__ == "__main__":
    sys.exit(main())
