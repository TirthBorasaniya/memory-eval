"""Downloads large files, many parts at a time, and checks each one against its SHA-256."""

import hashlib
import ssl
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from threading import Event, Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import certifi

READERS = 32
# Large, because Hugging Face limits how many requests a computer may send in five minutes.
PART = 128 * 1024**2
CHUNK = 1024**2
# Seconds without an answer until a request counts as failed, and failures in a row until a file is given up.
# The pause between them doubles every time, up to a minute, which adds up to five minutes.
TIMEOUT = 60
ATTEMPTS = 10
PAUSE = 1
# Seconds between two lines about the progress, and until nothing more is expected.
EVERY = 30
PATIENCE = 600


@dataclass(frozen=True, slots=True)
class File:
    address: str
    place: Path
    size: int
    sha256: str


class _Progress:
    """Counts the bytes that have arrived, and tells all readers when to stop."""

    def __init__(self, total: int) -> None:
        self.arrived, self._total, self._lock = 0, total, Lock()
        self.over = Event()
        self._begun = time.monotonic()

    def add(self, count: int) -> None:
        with self._lock:
            self.arrived += count

    def __str__(self) -> str:
        speed = self.arrived / (time.monotonic() - self._begun)
        return f"{self.arrived / 1e9:.1f} of {self._total / 1e9:.1f} GB, {speed / 1e6:.0f} MB/s"


def download(files: Sequence[File]) -> None:
    """Get all files, and say twice a minute how far it is. Raises if one is not what it should be."""
    progress = _Progress(sum(file.size for file in files))
    pool = ThreadPoolExecutor(READERS)
    left: set[Future[File | None]] = set()
    missing: Counter[File] = Counter()
    told = moved = time.monotonic()
    arrived = 0
    try:
        for file in files:
            file.place.parent.mkdir(parents=True, exist_ok=True)
            with file.place.open("wb") as place:
                place.truncate(file.size)
            for start in range(0, file.size, PART):
                left.add(pool.submit(_get, file, start, min(start + PART, file.size), progress))
                missing[file] += 1
        while left:
            ready, left = wait(left, min(EVERY, PATIENCE), FIRST_COMPLETED)
            for part in ready:
                if done := part.result():
                    missing[done] -= 1
                    if missing[done] == 0:
                        left.add(pool.submit(_check, done))
            now = time.monotonic()
            if progress.arrived > arrived or ready:
                arrived, moved = progress.arrived, now
            elif now - moved > PATIENCE:
                raise TimeoutError(f"nothing has arrived for {PATIENCE // 60} minutes")
            if now - told >= EVERY:
                told = now
                print(f"{time.strftime('%T')} downloaded {progress}", file=sys.stderr, flush=True)
        print(f"{time.strftime('%T')} downloaded and checked {progress}", file=sys.stderr, flush=True)
    finally:
        # Otherwise everything that waits would still be downloaded after an error.
        progress.over.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _get(file: File, start: int, end: int, progress: _Progress) -> File:
    """Get one part. After a failure, go on behind what has arrived."""
    failures = 0
    with file.place.open("r+b") as place:
        place.seek(start)
        while start < end and not progress.over.is_set():
            try:
                for chunk in _read(file.address, start, end):
                    place.write(chunk)
                    start += len(chunk)
                    progress.add(len(chunk))
                    failures = 0
            except (OSError, HTTPException) as problem:
                failures += 1
                if _useless(problem) or failures == ATTEMPTS:
                    raise
                progress.over.wait(min(PAUSE * 2**failures, 60))
    return file


def _useless(problem: Exception) -> bool:
    """Say whether asking again cannot help: not if the server is busy, but if the file is gone."""
    if not isinstance(problem, HTTPError):
        return False
    problem.close()
    return 400 <= problem.code < 500 and problem.code not in (408, 429)


def _read(address: str, start: int, end: int) -> Iterator[bytes]:
    # The Python that uv installs does not find the certificates of every Linux.
    context = ssl.create_default_context(cafile=certifi.where())
    request = Request(address, headers={"Range": f"bytes={start}-{end - 1}"})  # noqa: S310
    with urlopen(request, timeout=TIMEOUT, context=context) as response:  # noqa: S310
        if response.status != 206:
            raise ValueError(f"{address} cannot be read in parts")
        left = end - start
        while left:
            chunk = response.read(min(CHUNK, left))
            if not chunk:
                raise ConnectionError(f"{address} broke off")
            left -= len(chunk)
            yield chunk


def _check(file: File) -> None:
    with file.place.open("rb") as content:
        found = hashlib.file_digest(content, "sha256").hexdigest()
    if found != file.sha256:
        raise ValueError(f"{file.place.name} is not the expected file: its SHA-256 is {found}")
