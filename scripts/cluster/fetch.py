"""Downloads what a job on the cluster needs besides packages, and checks it against files.toml.

    python scripts/cluster/fetch.py FOLDER GROUP ...
    python scripts/cluster/fetch.py --about MODEL ...

A group is a table in files.toml, or "words" for what the search of Mem0 needs. The second command describes
models and the computer. It has to run in the environment of vLLM.
"""

import hashlib
import json
import os
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

# Of the words that the search of Mem0 leaves out in English. Its package loads them itself.
STOP_WORDS = "019f104ba2ed07436d05f9cdd3383034ad66014edc27fc651f837e1a038b6451"


def main(arguments: list[str]) -> int:
    first, *names = arguments
    if first == "--about":
        print(json.dumps(about(names)))
        return 0
    try:
        fetch([name for name in names if name != "words"], Path(first))
        if "words" in names:
            words()
    except (OSError, ValueError) as problem:
        print(f"cannot download: {problem}", file=sys.stderr)
        sys.stderr.flush()
        # Some readers may still wait for an answer, and Python would wait for them.
        os._exit(1)
    return 0


def groups() -> dict[str, Any]:
    return tomllib.loads(Path(__file__).with_name("files.toml").read_text(encoding="utf-8"))


def fetch(names: list[str], folder: Path) -> None:
    from download import File, download

    known = groups()
    download(
        [
            File(f"{known[group]['address']}{name}", folder / group / name, size, sha256)
            for group in names
            for name, size, sha256 in known[group]["files"]
        ]
    )


def words() -> None:
    from fastembed import SparseTextEmbedding

    SparseTextEmbedding("Qdrant/bm25")
    for file in Path(os.environ["FASTEMBED_CACHE_PATH"]).rglob("english.txt"):
        if hashlib.sha256(file.read_bytes()).hexdigest() == STOP_WORDS:
            return
    raise ValueError("the word list for the search of Mem0 is not the expected one")


def about(models: list[str]) -> dict[str, str]:
    known = groups()
    command = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    found = subprocess.run(command, capture_output=True, text=True, check=True).stdout  # noqa: S603
    gpu, driver = found.strip().split(", ")
    return {
        **{model: known[model]["name"] for model in models},
        "vllm": version("vllm"),
        "torch": version("torch"),
        "gpu": gpu,
        "driver": driver,
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
