"""Download the V2.2 LoRA from this repo's GitHub Release and verify SHA-256.

Usage:
    python scripts/fetch_lora.py --dest "<ComfyUI>/models/loras"
    python scripts/fetch_lora.py --dest ./models/loras --tag v2.2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "models" / "loras"), help="destination directory (e.g. ComfyUI/models/loras)")
    ap.add_argument("--tag", default="v2.2.0", help="release tag")
    ap.add_argument("--repo", default="Crosby211/hoi4-LEPEXP_focus-icon-skill", help="owner/repo")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists with matching SHA-256")
    a = ap.parse_args()

    info = json.loads((ROOT / "configs" / "lora_info.json").read_text(encoding="utf-8"))
    name = info["model"]["lora_file"]
    want = info["model"]["sha256"].lower()
    dest_dir = Path(a.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name

    if dest.exists() and not a.force and sha256_file(dest) == want:
        print(f"OK: {dest} already exists with matching SHA-256")
        return

    url = f"https://github.com/{a.repo}/releases/download/{a.tag}/{name}"
    print(f"downloading {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done/1e6:6.1f} / {total/1e6:6.1f} MB", end="", flush=True)
    print()
    got = sha256_file(tmp)
    if got != want:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 mismatch: expected {want}, got {got}")
    tmp.replace(dest)
    print(f"verified SHA-256 and saved to {dest}")


if __name__ == "__main__":
    main()
