"""Private GitHub Release weight sync & SHA-256 verifier (works in source & frozen executables).

Supports two authentication modes:
  1. GitHub CLI (`gh`) local account auth (with optional GH_TOKEN env var stripping so a corporate
     env token does not override the user's personal `gh auth` login, plus interactive browser login).
  2. Direct HTTPS GitHub Releases API with a Personal Access Token (PAT) — zero `gh` CLI needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

EXPECTED_WEIGHT_CHECKSUMS: dict[str, tuple[int, str]] = {
    "dsx_param_file.bin": (
        60_000,
        "dfc87d4b071c8b6a295690daefc2df889e827c393ae0411d54bcd14d5d3956f4",
    ),
    "DrangeparaAAC64.bin": (
        426_576,
        "4452cf2604dfc802ddc9a9289cdfd2af03a9675d015a5dcf8bc6446744febc84",
    ),
    "DrangeparaAAC128.bin": (
        426_576,
        "6094fc762f13976c6c1816e4c73dd3a4ef7e6bdec1011971f4a331639f25e48d",
    ),
    "DrangeparaAAC256.bin": (
        426_576,
        "f39d91152c820d666416b2e2b3dd9b4e2eea8bdbec0da9b3a82399e5ae95ad7f",
    ),
    "DrangeparaMP3_128.bin": (
        426_576,
        "ebd94f7abcd86ecd5d97810b114890c177ce02b8e2bb2c3c92415665d7323aaf",
    ),
    "DrangeparaMP3_160.bin": (
        426_576,
        "4209df6dc9e3fb86b1322f6223faf62d97fd02ad1f7f65fb85159c7d7700bff0",
    ),
    "DrangeparaMP3_192.bin": (
        426_576,
        "7b8da318ebf14b7d0672c453ac22f9ba9313eba264b2daea9985f2676c8b6114",
    ),
    "DrangeparaPCM441.bin": (
        426_576,
        "552984320b2c131bbb8bf9d4bc52c058afb22b389888f2dfbfa1265de43e9a4b",
    ),
    "DrangeparaPCM48.bin": (
        426_576,
        "a915e3899841af760e40a8f4325c3522356f178a68e2a462dde39680947cfe45",
    ),
}


@dataclass(frozen=True)
class WeightInventory:
    weights_dir: Path
    has_dsx: bool
    verified_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]

    @property
    def is_ready(self) -> bool:
        dr_ok = any(f.startswith("Drangepara") for f in self.verified_files)
        return self.has_dsx and dr_ok and not self.mismatched_files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_weights_dir(weights_dir: str | Path) -> WeightInventory:
    wdir = Path(weights_dir)
    verified: list[str] = []
    missing: list[str] = []
    mismatched: list[str] = []

    for name, (exp_size, exp_sha) in EXPECTED_WEIGHT_CHECKSUMS.items():
        p = wdir / name
        if not p.is_file():
            missing.append(name)
            continue
        if p.stat().st_size == exp_size and sha256_file(p) == exp_sha:
            verified.append(name)
        else:
            mismatched.append(name)

    return WeightInventory(
        weights_dir=wdir,
        has_dsx="dsx_param_file.bin" in verified,
        verified_files=tuple(verified),
        missing_files=tuple(missing),
        mismatched_files=tuple(mismatched),
    )


def _clean_env(ignore_env_token: bool) -> dict[str, str]:
    env = os.environ.copy()
    if ignore_env_token:
        env.pop("GH_TOKEN", None)
        env.pop("GITHUB_TOKEN", None)
    return env


def _subprocess_kwargs() -> dict:
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kw


def check_gh_status(ignore_env_token: bool = True) -> tuple[bool, str]:
    gh = shutil.which("gh")
    if not gh:
        return False, "GitHub CLI (gh) not found on PATH."
    res = subprocess.run(
        [gh, "auth", "status"],
        env=_clean_env(ignore_env_token),
        capture_output=True,
        text=True,
        **_subprocess_kwargs(),
    )
    msg = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, msg


def sync_weights_via_gh(
    *,
    repo: str,
    tag: str,
    dest_dir: str | Path,
    ignore_env_token: bool = True,
    account: str | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> WeightInventory:
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("GitHub CLI (`gh`) is not installed. Use PAT mode or install gh from https://cli.github.com/")

    def emit(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    env = _clean_env(ignore_env_token or bool(account))
    if account:
        emit(f"Switching gh account to {account}...")
        sw = subprocess.run(
            [gh, "auth", "switch", "--user", account],
            env=env,
            capture_output=True,
            text=True,
            **_subprocess_kwargs(),
        )
        if sw.returncode != 0:
            raise RuntimeError(f"gh auth switch failed: {(sw.stderr or sw.stdout).strip()}")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    emit(f"Downloading release '{tag}' from {repo} -> {dest} ...")
    res = subprocess.run(
        [gh, "release", "download", tag, "-R", repo, "-D", str(dest), "--pattern", "*.bin", "--clobber"],
        env=env,
        capture_output=True,
        text=True,
        **_subprocess_kwargs(),
    )
    if res.returncode != 0:
        raise RuntimeError(f"gh release download failed:\n{(res.stderr or res.stdout).strip()}")

    emit("Verifying SHA-256 checksums...")
    inv = inspect_weights_dir(dest)
    emit(f"Verified {len(inv.verified_files)}/{len(EXPECTED_WEIGHT_CHECKSUMS)} weight files.")
    return inv


def sync_weights_via_pat(
    *,
    repo: str,
    tag: str,
    dest_dir: str | Path,
    pat_token: str,
    log_cb: Callable[[str], None] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> WeightInventory:
    """Download private release *.bin assets directly via GitHub REST API using a PAT."""
    token = pat_token.strip()
    if not token:
        raise ValueError("Personal Access Token (PAT) cannot be empty.")

    def emit(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "DSEE-Ultimate-Port-GUI",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    emit(f"Fetching release metadata for {repo}@{tag} ...")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"GitHub API HTTP {exc.code}: {body[:300]}") from exc

    assets = [a for a in release.get("assets", []) if str(a.get("name", "")).endswith(".bin")]
    if not assets:
        raise RuntimeError(f"No .bin assets found in {repo} release '{tag}'.")

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    total = len(assets)
    for idx, asset in enumerate(assets, start=1):
        name = str(asset["name"])
        asset_url = str(asset["url"])
        emit(f"[{idx}/{total}] Downloading {name} ...")
        dl_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "User-Agent": "DSEE-Ultimate-Port-GUI",
        }
        dl_req = urllib.request.Request(asset_url, headers=dl_headers)
        target = dest / name
        tmp = dest / f".{name}.tmp"
        with urllib.request.urlopen(dl_req, timeout=60) as resp, tmp.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        os.replace(tmp, target)
        if progress_cb:
            progress_cb(idx, total)

    emit("Verifying SHA-256 checksums...")
    inv = inspect_weights_dir(dest)
    emit(f"Verified {len(inv.verified_files)}/{len(EXPECTED_WEIGHT_CHECKSUMS)} weight files.")
    return inv
