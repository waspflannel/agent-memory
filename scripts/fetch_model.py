"""Fetch and verify local minishlab/potion-base-8M model files for Cortex."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/minishlab/potion-base-8M/resolve/main"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "potion-base-8M"

# Expected SHA-256 checksums for minishlab/potion-base-8M.
EXPECTED_SHA256: dict[str, str] = {
    "config.json": "2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
    "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path) -> None:
    tmp_path = dest.with_name(f"{dest.name}.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "cortex-memory/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, tuple[int, str]] = {}

    for filename, expected in EXPECTED_SHA256.items():
        dest = MODEL_DIR / filename
        if dest.exists():
            actual = sha256_file(dest)
            if expected and actual != expected:
                raise RuntimeError(
                    f"Checksum mismatch for existing {dest}: expected {expected}, got {actual}"
                )
            print(f"[ok] {filename} already present ({dest.stat().st_size} bytes, sha256={actual})")
            results[filename] = (dest.stat().st_size, actual)
            continue

        url = f"{BASE_URL}/{filename}"
        print(f"[fetch] {url} -> {dest}")
        download_file(url, dest)
        actual = sha256_file(dest)
        if expected and actual != expected:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for downloaded {dest}: expected {expected}, got {actual}"
            )
        size = dest.stat().st_size
        print(f"[ok] {filename} downloaded ({size} bytes, sha256={actual})")
        results[filename] = (size, actual)

    for filename in EXPECTED_SHA256:
        path = MODEL_DIR / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty model file: {path}")

    config_path = MODEL_DIR / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError(f"Expected JSON object in {config_path}")

    print(f"[verified] potion-base-8M ready in {MODEL_DIR} ({len(results)} files)")


if __name__ == "__main__":
    main()
