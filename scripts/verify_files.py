"""Verify the packaged files against the accompanying SHA-256 list."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    manifest = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for row in manifest:
        expected, name = row.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing or unexpected path: {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise SystemExit(f"Modified file: {name}")
    print(f"PASS: {len(manifest)} packaged files matched the release manifest.")

