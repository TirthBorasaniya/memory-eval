"""Copies folders from a shared disk to a disk of this computer, and prints where they are afterwards.

    python scripts/cluster/local_copy.py TARGET FOLDER [FOLDER ...]

It reads many parts at a time, because a shared disk can be slow for one reader and still serve many. If the
target has no room, or is on the same disk, nothing is copied and the folders stay where they are.
"""

import os
import shutil
import sys
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path

PART = 16 * 1024**2
READERS = 32
# Bytes that stay free for everybody else on this computer.
SPARE = 10 * 1024**3
# Seconds between two lines about the progress, and until nothing more is expected.
EVERY = 30
PATIENCE = 600


def main(arguments: Sequence[str]) -> int:
    target, *folders = map(Path, arguments)
    places = [target / f"{number}-{folder.name}" for number, folder in enumerate(folders)]
    copies = [
        (path, place / path.relative_to(folder), path.stat().st_size)
        for folder, place in zip(folders, places, strict=True)
        for path in folder.rglob("*")
        if path.is_file()
    ]
    if obstacle := _obstacle(target, folders, sum(size for *_, size in copies)):
        print(f"the models stay where they are, because {obstacle}", file=sys.stderr)
        print(*folders, sep="\n")
        return 0
    if not _copy(copies):
        print(f"nothing could be read for {PATIENCE // 60} minutes, so this ends here", file=sys.stderr)
        sys.stderr.flush()
        # The readers are still waiting for the disk, and Python would wait for them.
        os._exit(1)
    print(*places, sep="\n")
    return 0


def _obstacle(target: Path, folders: Sequence[Path], needed: int) -> str:
    if any(folder.stat().st_dev == target.stat().st_dev for folder in folders):
        return f"{target} is on the same disk"
    free = shutil.disk_usage(target).free
    if free < needed + SPARE:
        return f"{target} has {free / 1e9:.0f} GB free, and {(needed + SPARE) / 1e9:.0f} are needed"
    return ""


def _copy(copies: Sequence[tuple[Path, Path, int]]) -> bool:
    """Copy files in parts, and say twice a minute how far it is. Returns whether it came to an end."""
    for _, copy, size in copies:
        copy.parent.mkdir(parents=True, exist_ok=True)
        with copy.open("wb") as file:
            file.truncate(size)
    parts = [
        (source, copy, start, min(PART, size - start))
        for source, copy, size in copies
        for start in range(0, size, PART)
    ]
    total, done, begun = sum(size for *_, size in copies), 0, time.monotonic()
    moved = begun
    pool = ThreadPoolExecutor(READERS)
    try:
        left = {pool.submit(_copy_part, *part) for part in parts}
        while left:
            finished, left = wait(left, EVERY, FIRST_EXCEPTION)
            now = time.monotonic()
            if finished:
                done, moved = done + sum(future.result() for future in finished), now
            elif now - moved > PATIENCE:
                return False
            amount, speed = f"{done / 1e9:.1f} of {total / 1e9:.1f} GB", done / (now - begun) / 1e6
            print(f"{time.strftime('%T')} copied {amount}, {speed:.0f} MB/s", file=sys.stderr, flush=True)
        return True
    finally:
        # Otherwise everything that waits would still be copied after an error.
        pool.shutdown(wait=False, cancel_futures=True)


def _copy_part(source: Path, copy: Path, start: int, length: int) -> int:
    with source.open("rb") as reader, copy.open("r+b") as writer:
        reader.seek(start)
        content = reader.read(length)
        if len(content) != length:
            raise OSError(f"{source} ended before {start + length} bytes")
        writer.seek(start)
        writer.write(content)
    return length


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
