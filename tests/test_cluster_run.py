"""Runs the job for the cluster from start to end, with stand-ins for vLLM, the GPU, and the downloads."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import pytest

from tests.test_campaign import write_data
from tests.test_served import write_tokenizer

ROOT = Path(__file__).parents[1]
COMMIT = "a" * 40
HUB = """
import os
def snapshot_download(repository, revision):
    assert len(revision) == 40
    return os.environ["HF_HOME"]
"""


@pytest.fixture
def cluster(tmp_path: Path) -> Iterator[tuple[Path, Path, dict[str, str]]]:
    """Build what the first job leaves. Returns the code, the other folder, and the variables of a job."""
    from fastembed import SparseTextEmbedding
    from fastembed.common.utils import define_cache_dir

    SparseTextEmbedding("Qdrant/bm25")  # Downloads the word lists if they are not there yet.
    code, work, packages = tmp_path / "code", tmp_path / "work", tmp_path / "packages"
    for folder in (work / "venv" / "bin", work / "client" / "bin", work / "hf", work / "data", packages):
        folder.mkdir(parents=True)
    (work / "fastembed").symlink_to(define_cache_dir())
    write_tokenizer(work / "hf")
    # The code comes from `git archive`, which writes the commit into it.
    for name in ("src", "scripts"):
        shutil.copytree(ROOT / name, code / name, ignore=shutil.ignore_patterns("__pycache__"))
    (code / "src" / "memory_eval" / "commit.txt").write_text(f"{COMMIT}\n")
    script = code / "scripts" / "cluster" / "fetch.py"
    text = script.read_text()
    checksums = [checksum for _, checksum in run_path(str(script))["FILES"].values()]
    for path, checksum in zip(write_data(work / "data"), checksums, strict=True):
        text = text.replace(checksum, sha256(path.read_bytes()).hexdigest())
    script.write_text(text)
    (packages / "huggingface_hub.py").write_text(HUB)
    for name in ("vllm", "torch"):
        (packages / f"{name}-1.dist-info").mkdir()
        (packages / f"{name}-1.dist-info" / "METADATA").write_text(f"Name: {name}\nVersion: 1\n")
    programs = {
        packages / "nvidia-smi": 'echo "a GPU, 570"',
        work
        / "venv"
        / "bin"
        / "vllm": f'PYTHONPATH={ROOT} exec {sys.executable} {ROOT}/tests/served.py "$@"',
        work / "client" / "bin" / "memory-eval": (
            f'PYTHONPATH={code}/src exec {Path(sys.executable).parent}/memory-eval "$@"'
        ),
    }
    for name in ("venv", "client"):
        programs[work / name / "bin" / "python"] = f'PYTHONPATH={packages} exec {sys.executable} "$@"'
    for path, line in programs.items():
        path.write_text(f"#!/bin/sh\n{line}\n")
        path.chmod(0o755)
    # The path of a socket may have about 100 characters.
    with TemporaryDirectory(prefix="me-") as sockets:
        variables = {"PATH": f"{packages}:{os.environ['PATH']}", "HOME": str(tmp_path), "WORKERS": "4"}
        variables |= {"SLURM_SUBMIT_DIR": str(code), "SLURM_JOB_ID": "7", "TMPDIR": sockets}
        yield code, work, variables


def submit(cluster: tuple[Path, Path, dict[str, str]]) -> subprocess.CompletedProcess[str]:
    code, work, variables = cluster
    command = ["bash", "scripts/cluster/run_memories.sh", "run", str(work), "small"]
    return subprocess.run(command, cwd=code, env=variables, capture_output=True, text=True, check=False)


def test_the_job_runs_every_memory_and_has_nothing_left_to_do_the_second_time(
    cluster: tuple[Path, Path, dict[str, str]],
) -> None:
    code, *_ = cluster
    job = submit(cluster)
    assert job.returncode == 0, job.stdout + job.stderr
    header, *lines = map(json.loads, (code / "campaign-small.jsonl").read_text().splitlines())
    assert len(lines) == header["units"] == 28
    assert all("runs" in line for line in lines)
    assert header["made_with"]["commit"] == COMMIT
    assert header["made_with"]["models"]["vllm"] == "1"
    assert header["made_with"]["models"]["gpu"] == "a GPU, 570"
    assert header["made_with"]["models"]["reader"].startswith("Qwen/Qwen3.6-35B-A3B-FP8@")
    assert "28 of 28 units are finished. The model was given" in job.stdout
    assert job.stdout.count("| mem0 |") == 3

    again = submit(cluster)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "0 of 28 units are left" in again.stderr
    assert "28 of 28 units are finished." in again.stdout


def test_starts_the_model_without_large_blocks_if_it_refuses_them(
    cluster: tuple[Path, Path, dict[str, str]],
) -> None:
    code, work, variables = cluster
    # Nothing has to run for this, so the program that would do it only says that both models are there.
    (work / "client" / "bin" / "memory-eval").write_text("#!/bin/sh\necho everything is ready\n")
    job = submit((code, work, variables | {"REFUSES_BLOCKS": "1"}))
    assert job.returncode == 0, job.stdout + job.stderr
    assert "the reader did not start:\nthis model has no such blocks" in job.stderr
    assert "the reader is ready" in job.stdout
    assert "everything is ready" in job.stdout


def test_says_why_a_model_did_not_start(cluster: tuple[Path, Path, dict[str, str]]) -> None:
    code, work, _ = cluster
    (work / "venv" / "bin" / "vllm").write_text("#!/bin/sh\necho 'CUDA out of memory'\nexit 1\n")
    job = submit(cluster)
    assert job.returncode == 1
    assert "the embedder did not start:\nCUDA out of memory" in job.stderr
    assert not (code / "campaign-small.jsonl").exists()
