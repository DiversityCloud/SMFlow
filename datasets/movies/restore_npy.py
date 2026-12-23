"""Rebuild the three Movies NumPy files from the numbered parts beside this script.

From the repository root, run: python datasets/movies/restore_npy.py
Requires Python 3.8+ and about 350 MiB of free space. No extra packages.
The script keeps all parts and skips complete, verified files on subsequent runs.
"""

from hashlib import sha256
from pathlib import Path
import tempfile
import sys

HERE = Path(__file__).resolve().parent
PART_SIZE = 20 * 1024 * 1024
FILES = {
    # original filename: (size in bytes, SHA-256)
    "item_sem_emb.npy": (
        76881536,
        "846ff13b4b3e6faa5ba208e2b1d174343511946a342ce0e5e32ae6749c638e7f",
    ),
    "user_prior_topm_llm.npy": (
        99168928,
        "3a9c917986198a854518f4ad9b6658c64c1dfe1bd22925fb628522ce2e84d1aa",
    ),
    "user_sem_emb.npy": (
        190404224,
        "5ebb63d7abfdffed8375fdd5bd7678ab523abf92ba43323db8045e25fce7478e",
    ),
}


def blocks(path):
    with path.open("rb") as stream:
        yield from iter(lambda: stream.read(1024 * 1024), b"")


def restore(folder, name, size, expected):
    target = folder / name
    digest = sha256()
    if target.exists() or target.is_symlink():
        if target.is_file() and target.stat().st_size == size:
            for block in blocks(target):
                digest.update(block)
            if digest.hexdigest() == expected:
                print(f"Verified existing {name}")
                return
        raise ValueError(f"{target} already exists and does not match. Move it aside first.")

    total_parts = (size + PART_SIZE - 1) // PART_SIZE
    parts = []
    for index in range(total_parts):
        part = folder / f"{name}.part{index + 1:03d}"
        if not part.is_file():
            raise ValueError(f"Missing {part.name}. Download all parts into {folder}.")
        if part.stat().st_size != min(PART_SIZE, size - index * PART_SIZE):
            raise ValueError(f"Unexpected size for {part.name}. Download this part again.")
        parts.append(part)

    with tempfile.TemporaryDirectory(dir=folder) as temp:
        output = Path(temp) / name
        with output.open("xb") as stream:
            for part in parts:
                for block in blocks(part):
                    digest.update(block)
                    stream.write(block)
        if output.stat().st_size != size or digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}. Check the downloaded parts.")
        if target.exists() or target.is_symlink():
            raise ValueError(f"{target} appeared during restore. Check it before retrying.")
        output.rename(target)
    print(f"Restored and verified {name} ({size:,} bytes)")


if __name__ == "__main__":
    try:
        for filename, (length, checksum) in FILES.items():
            restore(HERE, filename, length, checksum)
    except (OSError, ValueError) as error:
        sys.exit(f"Restore failed: {error}")

