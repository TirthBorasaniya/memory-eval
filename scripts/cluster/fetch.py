"""Downloads what the large run needs, checks it, and prints where it is.

    python scripts/cluster/fetch.py FOLDER NAME [NAME ...]
    python scripts/cluster/fetch.py --about

What is already there is not downloaded again. The second command describes the models and the computer, and
has to run in the environment of vLLM.
"""

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from importlib.metadata import version
from pathlib import Path

# Fixed versions. The first model is the one that check_models.py has downloaded.
MODELS = {
    "reader": ("Qwen/Qwen3.6-35B-A3B-FP8", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"),
    "embedder": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}
FILES = {
    "longmemeval": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
        "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json",
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
    "locomo": (
        "https://raw.githubusercontent.com/snap-research/locomo/"
        "cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json",
        "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    ),
}


def main(arguments: list[str]) -> None:
    if arguments == ["--about"]:
        print(json.dumps(about()))
        return
    folder, *names = arguments
    for name in names:
        print(model(name) if name in MODELS else words() if name == "words" else file(Path(folder), name))


def model(name: str) -> str:
    from huggingface_hub import snapshot_download

    repository, revision = MODELS[name]
    folder: str = snapshot_download(repository, revision=revision)
    return folder


def file(folder: Path, name: str) -> str:
    address, checksum = FILES[name]
    path = folder / "data" / address.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(address, part)  # noqa: S310
        part.rename(path)
    with path.open("rb") as content:
        if hashlib.file_digest(content, "sha256").hexdigest() != checksum:
            raise SystemExit(f"{path} is not the expected file. Remove it and start again.")
    return str(path)


def words() -> str:
    """Load the word lists that the search of Mem0 needs."""
    from fastembed import SparseTextEmbedding

    SparseTextEmbedding("Qdrant/bm25")
    return os.environ["FASTEMBED_CACHE_PATH"]


def about() -> dict[str, str]:
    command = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    gpu = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603
    return {
        **{name: f"{repository}@{revision}" for name, (repository, revision) in MODELS.items()},
        "vllm": version("vllm"),
        "torch": version("torch"),
        "gpu": gpu,
    }


if __name__ == "__main__":
    main(sys.argv[1:])
