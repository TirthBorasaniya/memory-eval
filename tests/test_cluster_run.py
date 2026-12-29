"""Runs the job for the cluster from start to end, with stand-ins for vLLM, the GPU, and the downloads."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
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
type Cluster = tuple[Path, Path, dict[str, str]]
HUB = """
import os
def snapshot_download(repository, revision):
    assert len(revision) == 40
    return os.environ["HF_HOME"]
"""


@pytest.fixture
def cluster(tmp_path: Path, word_lists: Path) -> Iterator[Cluster]:
    """Build what the first job leaves. Returns the code, the other folder, and the variables of a job."""
    code, work, packages = tmp_path / "code", tmp_path / "work", tmp_path / "packages"
    for folder in (work / "venv" / "bin", work / "client" / "bin", work / "hf", work / "data", packages):
        folder.mkdir(parents=True)
    (work / "fastembed").symlink_to(word_lists)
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
    # Here, everything is on the same disk, which would be a reason not to copy the models.
    script = code / "scripts" / "cluster" / "local_copy.py"
    text = script.read_text()
    assert "folder.stat().st_dev == target.stat().st_dev" in text
    script.write_text(text.replace("folder.stat().st_dev == target.stat().st_dev", "False"))
    (packages / "huggingface_hub.py").write_text(HUB)
    # The real one does not work with that. Its word lists are there already.
    (packages / "fastembed.py").write_text("SparseTextEmbedding = {'Qdrant/bm25': 'word lists'}.__getitem__")
    for name in ("vllm", "torch"):
        (packages / f"{name}-1.dist-info").mkdir()
        (packages / f"{name}-1.dist-info" / "METADATA").write_text(f"Name: {name}\nVersion: 1\n")
    programs = {
        packages / "nvidia-smi": 'echo "a GPU, 570"',
        packages / "uv": 'echo "$UV_PROJECT_ENVIRONMENT: $*"',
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
    with TemporaryDirectory(prefix="me-") as node:
        variables = {"PATH": f"{packages}:{os.environ['PATH']}", "HOME": str(tmp_path), "WORKERS": "4"}
        variables |= {"SLURM_SUBMIT_DIR": str(code), "SLURM_JOB_ID": "7", "SLURM_TMPDIR": node}
        yield code, work, variables | {"TMPDIR": "/a/folder/of/the/computer/that/sent/the/job"}
        # Whatever happens, nothing stays behind on the node.
        assert list(Path(node).iterdir()) == []


def submit(cluster: Cluster, step: str, *plans: str, **more: str) -> subprocess.CompletedProcess[str]:
    code, work, variables = cluster
    command = ["bash", "scripts/cluster/run_memories.sh", step, str(work), *plans]
    return subprocess.run(
        command, cwd=code, env=variables | more, capture_output=True, text=True, check=False
    )


def replace_program(path: Path, *lines: str) -> None:
    path.write_text("\n".join(["#!/bin/sh", *lines, ""]))


def test_the_job_runs_every_memory_and_has_nothing_left_to_do_the_second_time(cluster: Cluster) -> None:
    code, *_ = cluster
    job = submit(cluster, "run", "small")
    assert job.returncode == 0, job.stdout + job.stderr
    header, *lines = map(json.loads, (code / "campaign-small.jsonl").read_text().splitlines())
    assert len(lines) == len(header["units"]) == 28
    assert all("runs" in line for line in lines)
    assert header["made_with"]["commit"] == COMMIT
    assert header["made_with"]["models"]["vllm"] == "1"
    assert header["made_with"]["models"]["gpu"] == "a GPU, 570"
    assert header["made_with"]["models"]["reader"].startswith("Qwen/Qwen3.6-35B-A3B-FP8@")
    assert "28 of 28 units are finished. The model was given" in job.stdout
    assert job.stdout.count("| mem0 |") == 3
    # The models come from the node and not from the shared disk.
    assert " copied 0.0 of 0.0 GB" in job.stderr
    for number, name in enumerate(("embedder", "reader")):
        started = (code / f"memory-eval-{name}-7.log").read_text()
        assert started.startswith(f"serving {name} from {cluster[2]['SLURM_TMPDIR']}/memory-eval-")
        assert started.endswith(f"/models/{number}-hf\n")

    again = submit(cluster, "run", "small")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "small: 28 of 28 units are finished" in again.stdout
    assert "0 of 28 units are left" in again.stderr

    (code / "memory-eval-run-7.log").write_text("what the job printed")
    pack = submit(cluster, "pack", "small")
    assert pack.returncode == 0, pack.stdout + pack.stderr
    assert str(code / "memory-eval-small.tar.gz") in pack.stdout
    with tarfile.open(code / "memory-eval-small.tar.gz") as packed:
        names = set(packed.getnames())
    logs = {f"memory-eval-{name}-7.log" for name in ("run", "reader", "embedder")}
    assert {"campaign-small.jsonl", "small/planted/8000/0/mem0/replies.jsonl", *logs} <= names


def test_the_first_job_finds_out_whether_the_packages_and_the_files_work(cluster: Cluster) -> None:
    code, work, _ = cluster
    job = submit(cluster, "prepare")
    assert job.returncode == 0, job.stdout + job.stderr
    assert f"{work}/client: sync --locked --no-dev --extra mem0 --extra served" in job.stdout
    assert "small: 0 of 28 units are finished, and the others can start" in job.stdout
    assert not (code / "campaign-small.jsonl").exists()
    (work / "data" / "locomo10.json").write_text("[]")
    job = submit(cluster, "prepare")
    assert job.returncode == 1
    assert "locomo10.json is not the expected file" in job.stderr


def test_says_what_is_wrong_before_it_loads_the_models(cluster: Cluster) -> None:
    code, work, variables = cluster
    for step, plans, reason in (
        ("run", ("large",), "large is neither small nor full"),
        ("run", (), "say small or full after the folder"),
        ("pack", (), "say small or full after the folder"),
    ):
        job = submit(cluster, step, *plans)
        assert job.returncode == 1
        assert reason in job.stderr
    assert "is not the folder of check_models.sh" in submit((code, code, variables), "prepare").stderr
    (code / "campaign-small.jsonl").write_text('{"made_with": {"commit": "b"}, "plan": {}, "units": 28}\n')
    job = submit(cluster, "run", "small")
    assert job.returncode == 1
    assert "campaign-small.jsonl belongs to another run" in job.stderr
    assert not (code / "memory-eval-embedder-7.log").exists()
    assert work.exists()


def test_starts_the_second_plan_only_if_the_first_has_worked(cluster: Cluster) -> None:
    _, work, _ = cluster
    # Nothing has to run for this, so the program only says what it was asked for.
    replace_program(
        work / "client" / "bin" / "memory-eval",
        'case "$*" in *--dry-run*) exit 0 ;; esac',
        'echo "ran $3"',
        '[ "$3" = full ] || exit "$SMALL"',
    )
    job = submit(cluster, "run", "small", "full", SMALL="0")
    assert job.returncode == 0, job.stdout + job.stderr
    assert job.stdout.endswith("ran small\nran full\n")
    job = submit(cluster, "run", "small", "full", SMALL="1")
    assert job.returncode == 1
    assert job.stdout.endswith("ran small\n")


def test_starts_the_model_without_large_blocks_if_it_refuses_them(cluster: Cluster) -> None:
    _, work, _ = cluster
    replace_program(work / "client" / "bin" / "memory-eval", "echo everything is ready")
    job = submit(cluster, "run", "small", REFUSES_BLOCKS="1")
    assert job.returncode == 0, job.stdout + job.stderr
    assert "the reader did not start:\nserving" not in job.stderr
    assert "this model has no such blocks" in job.stderr
    assert "the reader is ready" in job.stdout
    assert job.stdout.endswith("everything is ready\n")


def test_says_why_a_model_did_not_start(cluster: Cluster) -> None:
    code, work, _ = cluster
    replace_program(work / "venv" / "bin" / "vllm", "echo 'CUDA out of memory'", "exit 1")
    job = submit(cluster, "run", "small")
    assert job.returncode == 1
    assert "the embedder did not start:\nCUDA out of memory" in job.stderr
    assert not (code / "campaign-small.jsonl").exists()
    # The logs say more, so they can be packed without any results.
    assert submit(cluster, "pack", "small").returncode == 0
    with tarfile.open(code / "memory-eval-small.tar.gz") as packed:
        assert packed.getnames() == ["memory-eval-embedder-7.log"]


def test_a_model_that_stops_loading_ends_the_job(cluster: Cluster) -> None:
    _, work, _ = cluster
    replace_program(
        work / "venv" / "bin" / "vllm", "printf 'Loading shards: 1/7\\rLoading shards: 2/7'", "exec sleep 60"
    )
    job = submit(cluster, "run", "small", EVERY="1", PATIENCE="5")
    assert job.returncode == 1
    assert " starting the embedder: Loading shards: 2/7\n" in job.stdout
    assert "the embedder is stuck: its log has stopped growing" in job.stderr
