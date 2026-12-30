"""Runs the jobs for the cluster from start to end, with stand-ins for the internet, uv, vLLM, and the GPU."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Any

import pytest

from memory_eval import judge, results
from memory_eval.campaign import collect
from memory_eval.cli import main
from memory_eval.merge import merge, read
from tests.test_download import Server
from tests.test_public import write_data
from tests.test_served import write_tokenizer

# The job runs the memories for real, and Mem0 is one of them.
if find_spec("mem0") is None:
    pytest.skip("the extra mem0 is not installed", allow_module_level=True)

ROOT = Path(__file__).parents[1]
COMMIT = "a" * 40
JUDGES = ("gpt-oss-120b", "gemma-4-31b")
# Loads the word lists for the search of Mem0 like the real one, but from this computer.
FASTEMBED = """
import os, shutil
def SparseTextEmbedding(name):
    assert name == "Qdrant/bm25"
    shutil.copytree({lists!r}, os.environ["FASTEMBED_CACHE_PATH"], symlinks=True)
"""
# Puts programs in the place of an environment, and notes what it was asked for.
UV = """#!/bin/sh
[ "$1" != --version ] || { echo "uv 0"; [ ! -e "$STANDINS/no-programs" ]; exit; }
echo "$(basename "$UV_PROJECT_ENVIRONMENT"): $*" >> "$STANDINS/asked"
[ ! -e "$STANDINS/no-packages" ] || { echo "a package has another checksum"; exit 1; }
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
cp "$STANDINS/$(basename "$UV_PROJECT_ENVIRONMENT")"/* "$UV_PROJECT_ENVIRONMENT/bin"
"""


@dataclass(frozen=True)
class Cluster:
    results: Path
    archive: Path
    # Files that can be downloaded, and programs that a job finds.
    web: Path
    standins: Path
    variables: dict[str, str]

    def command(self, *arguments: str, script: str = "run_memories.sh") -> list[str]:
        path = self.archive.parent / "memory-eval" / "scripts" / "cluster" / script
        return ["bash", str(path), str(self.archive), *arguments]

    def submit(
        self, *arguments: str, script: str = "run_memories.sh", **more: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(*arguments, script=script),
            cwd=self.results,
            env=self.variables | more,
            capture_output=True,
            text=True,
            check=False,
        )

    def packed(self, name: str) -> dict[str, str]:
        """Return the files that a job has saved, by their name."""
        with tarfile.open(self.results / name) as packed:
            return {
                file.name: content.read().decode()
                for file in packed
                if (content := packed.extractfile(file)) is not None
            }


def program(path: Path, *lines: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["#!/bin/bash", *lines, ""]))
    path.chmod(0o755)


@pytest.fixture
def cluster(tmp_path: Path, word_lists: Path) -> Iterator[Cluster]:
    results, web, standins, packages = (
        tmp_path / name for name in ("results", "web", "standins", "packages")
    )
    for folder in (results, web, packages):
        folder.mkdir()

    class Files(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            content = (web / self.path[1:]).read_bytes()
            wanted = self.headers.get("Range")
            if wanted:
                start, end = map(int, wanted.removeprefix("bytes=").split("-"))
                content = content[start : end + 1]
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_: object) -> None:
            pass

    # What can be downloaded.
    write_tokenizer(web)
    (web / "weights").write_bytes(b"many numbers")
    (web / "chat_template.jinja").write_text('Today is {{ strftime_now("%Y-%m-%d") }}.')
    longmemeval, locomo = write_data(web)
    program(tmp_path / "uv" / "uv", *UV.splitlines()[1:])
    with tarfile.open(web / "uv.tar.gz", "w:gz") as packed:
        packed.add(tmp_path / "uv", "uv-x86_64-unknown-linux-gnu")

    # What is installed.
    python = f"exec {sys.executable}"
    program(
        standins / "client" / "python",
        f'case "$1" in *fetch.py) export PYTHONPATH={packages} ;; esac',
        f'{python} "$@"',
    )
    program(standins / "server" / "python", f'PYTHONPATH={packages}:$PYTHONPATH {python} "$@"')
    program(standins / "server" / "vllm", f'PYTHONPATH={ROOT} {python} {ROOT}/tests/served.py "$@"')
    program(standins / "path" / "nvidia-smi", 'echo "a GPU, 570"')
    (packages / "fastembed.py").write_text(FASTEMBED.format(lists=str(word_lists)))
    shutil.copy(ROOT / "tests" / "judges.py", packages / "vllm.py")
    for name in ("vllm", "torch"):
        (packages / f"{name}-1.dist-info").mkdir()
        (packages / f"{name}-1.dist-info" / "METADATA").write_text(f"Name: {name}\nVersion: 1\n")

    # The code comes from `git archive`, which writes the commit into it. Here, it names the files above.
    code = tmp_path / "memory-eval"
    for name in ("src", "scripts"):
        shutil.copytree(ROOT / name, code / name, ignore=shutil.ignore_patterns("__pycache__"))
    (code / "src" / "memory_eval" / "commit.txt").write_text(f"{COMMIT}\n")
    # The path of a socket may have about 100 characters.
    with Server(("127.0.0.1", 0), Files) as server, TemporaryDirectory(prefix="me-") as node:
        Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}/"

        def entry(path: Path, name: str = "") -> str:
            return f'["{name or path.name}", {path.stat().st_size}, "{digest(path)}"]'

        (code / "scripts" / "cluster" / "files.toml").write_text(
            "\n".join(
                f'[{group}]\nname = "{group}@1"\naddress = "{address}"\nfiles = [{", ".join(files)}]'
                for group, files in {
                    "reader": [entry(web / "tokenizer.json"), entry(web / "weights")],
                    "embedder": [entry(web / "weights")],
                    **{name: [entry(web / "chat_template.jinja"), entry(web / "weights")] for name in JUDGES},
                    "longmemeval": [entry(longmemeval)],
                    "locomo": [entry(locomo)],
                }.items()
            )
        )
        script = code / "scripts" / "cluster" / "node.sh"
        lines = script.read_text().splitlines()
        for number, line in enumerate(lines):
            if line.startswith("UV="):
                lines[number] = f"UV={address}uv.tar.gz"
            if line.startswith("UV_SHA256="):
                lines[number] = f"UV_SHA256={digest(web / 'uv.tar.gz')}"
        script.write_text("\n".join([*lines, ""]))
        archive = tmp_path / "memory-eval.tar.gz"
        with tarfile.open(archive, "w:gz") as packed:
            packed.add(code, "memory-eval")
        variables = {
            "PATH": f"{standins / 'path'}:{os.environ['PATH']}",
            "HOME": "/a/slow/disk",
            "STANDINS": str(standins),
            "SLURM_SUBMIT_DIR": str(results),
            "SLURM_JOB_ID": "7",
            "SLURM_TMPDIR": node,
            "TMPDIR": "/a/folder/of/the/computer/that/sent/the/job",
            "WORKERS": "3",
            "SPACE": "1",
            "no_proxy": "127.0.0.1",
            # Otherwise the tar of a Mac adds files of its own.
            "COPYFILE_DISABLE": "1",
        }
        yield Cluster(results, archive, web, standins, variables)
        # Whatever happens, nothing stays behind on the node.
        assert list(Path(node).iterdir()) == []
        server.shutdown()


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def pretend(cluster: Cluster, *lines: str) -> None:
    """Replace the program that runs the memories. What it is asked for is in ``$*``."""
    real = (cluster.standins / "client" / "python").read_text().splitlines()[1:]
    program(
        cluster.standins / "client" / "python",
        'case "$*" in',
        "*fetch.py*) ;;",
        "*--dry-run*) exit 0 ;;",
        "*)",
        *lines,
        "exit 0 ;;",
        "esac",
        *real,
    )


def test_two_jobs_share_the_work_and_their_parts_fit_together(cluster: Cluster) -> None:
    units = []
    for part in ("1", "2"):
        job = cluster.submit("small", "--part", f"{part}/2")
        assert job.returncode == 0, job.stdout + job.stderr
        mine = re.search(r"small: 0 of (\d+) units are finished, and the others can start", job.stdout)
        assert mine
        units.append(int(mine[1]))
        assert f"{units[-1]} of 28 units are finished. The model was given" in job.stdout
        assert " downloaded and checked 0.0 of 0.0 GB" in job.stderr
        assert job.stdout.endswith(f" campaign-small-{part}of2 is finished\n")
    assert min(units) >= 7
    assert sum(units) == 28
    # Only a few files, whatever the size of the run is.
    names = [f"campaign-small-{part}of2.{end}" for part in "12" for end in ("jsonl", "tar.gz")]
    assert sorted(path.name for path in cluster.results.iterdir()) == names
    # The merge is a file of its own, which needs nothing but Python.
    script = cluster.archive.parent / "memory-eval" / "src" / "memory_eval" / "merge.py"
    parts = [name for name in names if name.endswith("jsonl")]
    command = [sys.executable, "-I", "-S", str(shutil.copy(script, cluster.results.parent)), *parts]
    early = subprocess.run(command[:-1], cwd=cluster.results, capture_output=True, text=True, check=False)
    assert (early.returncode, early.stderr) == (1, "Not merged: part 2/2 is not there.\n")
    merged = subprocess.run(command, cwd=cluster.results, capture_output=True, text=True, check=False)
    assert merged.returncode == 0, merged.stderr
    assert merged.stdout.startswith("All 28 units are there, once each. Download ")
    header, lines = merge([cluster.results / "results-small.jsonl"])
    assert len(lines) == len(header["units"]) == 28
    assert header["made_with"]["commit"] == COMMIT
    assert header["made_with"]["models"] == {
        "reader": "reader@1",
        "embedder": "embedder@1",
        "vllm": "1",
        "torch": "1",
        "gpu": "a GPU",
    }
    assert {part["driver"] for part in header["made_with"]["parts"]} == {"570"}
    content = collect(header, lines)
    assert (content["finished"], content["units"]) == (28, 28)
    assert len(content["longmemeval"][0]["memories"]) == 7

    packed = cluster.packed("campaign-small-1of2.tar.gz")
    started = packed["logs/7/reader.log"]
    assert started.startswith(f"serving reader from {cluster.variables['SLURM_TMPDIR']}/memory-eval-")
    assert any(name.endswith("/mem0/replies.jsonl") for name in packed)
    asked = (cluster.standins / "asked").read_text().splitlines()
    assert "client: sync --frozen --no-dev --project" in asked[0]
    assert asked[0].endswith("--extra mem0 --extra served --no-install-project")
    assert asked[1].endswith("/memory-eval/scripts/cluster/server")

    # The same job again finds everything that it needs in its two files, and has nothing to do.
    again = cluster.submit("small", "--part", "1/2", SLURM_JOB_ID="8")
    assert again.returncode == 0, again.stdout + again.stderr
    assert f"0 of {units[0]} units are left" in again.stderr
    kept = cluster.packed("campaign-small-1of2.tar.gz")
    assert packed.items() <= kept.items()
    assert "logs/8/reader.log" in kept


def test_says_what_is_wrong_before_it_downloads_anything(cluster: Cluster) -> None:
    for arguments, reason in (
        (("large",), "say small or full after the archive"),
        ((), "say small or full after the archive"),
        (("full", "--part", "4/3"), "4/3 is not a part such as 2/3"),
        (("full", "--part", "0/3"), "0/3 is not a part such as 2/3"),
        (("full", "--part"), "nothing is not a part such as 2/3"),
    ):
        job = cluster.submit(*arguments)
        assert job.returncode == 1
        assert reason in job.stderr
    job = cluster.submit("small", SPACE="999999999")
    assert job.returncode == 1
    assert "this needs 65 GB on a disk of the node" in job.stderr
    assert not (cluster.standins / "asked").exists()
    assert list(cluster.results.iterdir()) == []


@pytest.mark.parametrize(
    ("file", "reason"),
    [
        ("uv.tar.gz", "uv is not the expected file"),
        ("weights", "weights is not the expected file: its SHA-256 is"),
        ("locomo10.json", "locomo10.json is not the expected file: its SHA-256 is"),
        ("no-packages", "cannot install the packages of the client"),
        ("no-programs", "Name another disk of the node with SLURM_TMPDIR"),
    ],
)
def test_uses_nothing_that_has_another_checksum(cluster: Cluster, file: str, reason: str) -> None:
    if file.startswith("no-"):
        (cluster.standins / file).touch()
    else:
        content = bytearray((cluster.web / file).read_bytes())
        content[-1] ^= 1
        (cluster.web / file).write_bytes(content)
    job = cluster.submit("small")
    assert job.returncode == 1
    assert reason in job.stderr
    assert "is ready" not in job.stdout
    assert not (cluster.results / "campaign-small.jsonl").exists()


def test_does_not_load_the_models_for_results_of_another_run(cluster: Cluster) -> None:
    header = {"made_with": {"commit": "b"}, "plan": {}, "part": "1/1", "units": []}
    (cluster.results / "campaign-small.jsonl").write_text(f"{json.dumps(header)}\n")
    job = cluster.submit("small")
    assert job.returncode == 1
    assert "campaign-small.jsonl belongs to another run" in job.stderr
    assert "is ready" not in job.stdout


def test_starts_the_model_without_large_blocks_if_it_refuses_them(cluster: Cluster) -> None:
    pretend(cluster, "echo everything is ready")
    job = cluster.submit("small", REFUSES_BLOCKS="1")
    assert job.returncode == 0, job.stdout + job.stderr
    assert "this model has no such blocks" in job.stderr
    assert "the reader is ready\neverything is ready\n" in job.stdout


def test_says_why_a_model_did_not_start(cluster: Cluster) -> None:
    program(cluster.standins / "server" / "vllm", "echo 'CUDA out of memory'", "exit 1")
    job = cluster.submit("small")
    assert job.returncode == 1
    assert "the embedder did not start:\nCUDA out of memory" in job.stderr
    # The logs say more, so they are saved without any results.
    assert cluster.packed("campaign-small.tar.gz")["logs/7/embedder.log"] == "CUDA out of memory\n"


def test_a_model_that_stops_loading_ends_the_job(cluster: Cluster) -> None:
    program(
        cluster.standins / "server" / "vllm",
        "printf 'Loading shards: 1/7\\rLoading shards: 2/7'",
        "exec sleep 60",
    )
    job = cluster.submit("small", EVERY="1", PATIENCE="5")
    assert job.returncode == 1
    assert " starting the embedder: Loading shards: 2/7\n" in job.stdout
    assert "the embedder is stuck: its log has stopped growing" in job.stderr


def test_saves_the_replies_when_the_time_is_up(cluster: Cluster) -> None:
    replies = 'folder=$(sed "s/.*--replies \\([^ ]*\\).*/\\1/" <<< "$*")'
    pretend(
        cluster, replies, 'ls "$folder"; echo more >> "$folder/$SLURM_JOB_ID"', "echo working; exec sleep 60"
    )
    for number in ("7", "8"):
        with subprocess.Popen(
            cluster.command("small"),
            cwd=cluster.results,
            env=cluster.variables | {"SLURM_JOB_ID": number, "SAVE": "1"},
            stdout=subprocess.PIPE,
            text=True,
        ) as job:
            assert job.stdout
            printed = [line for line in iter(job.stdout.readline, "working\n") if line]
            # It also saves now and then while it works.
            saved, begun = cluster.results / "campaign-small.tar.gz", time.monotonic()
            while not saved.exists() or f"replies/{number}" not in cluster.packed(saved.name):
                assert time.monotonic() - begun < 20
                time.sleep(0.2)
            begun = time.monotonic()
            job.send_signal(signal.SIGTERM)
            printed += job.stdout.readlines()
        assert job.returncode == 143
        assert time.monotonic() - begun < 10
        assert "the time is up, submit the same command again" in printed[-1]
    # The second job has found what the first one had saved.
    assert "7\n" in printed
    assert {"replies/7", "replies/8"} < cluster.packed("campaign-small.tar.gz").keys()


def test_a_job_that_fails_early_keeps_what_was_saved_before(cluster: Cluster) -> None:
    saved = cluster.results / "campaign-small.tar.gz"
    with tarfile.open(saved, "w:gz") as packed:
        packed.add(cluster.web / "weights", "replies/old")
    before = saved.read_bytes()
    assert cluster.submit("small", SPACE="999999999").returncode == 1
    assert saved.read_bytes() == before
    (cluster.web / "uv.tar.gz").write_bytes(b"something else")
    assert cluster.submit("small").returncode == 1
    assert cluster.packed(saved.name)["replies/old"] == "many numbers"


@pytest.fixture
def finished(cluster: Cluster) -> list[str]:
    """Write a finished run with three open answers, and return the arguments of the job that judges them."""
    names = ("longmemeval_s_cleaned.json", "locomo10.json")
    data = {name: digest(cluster.web / name) for name in names}
    header = {"made_with": {"commit": "c" * 40, "data": data}}
    lines: list[dict[str, Any]] = [header]
    for memory, texts in {"vector": ("in May", "kites"), "mem0": ("In May.", "the sea")}.items():
        answers = [{"question": f"locomo-0/{place}", "text": text} for place, text in enumerate(texts)]
        answers.append({"question": "locomo-0/3", "text": "Rome"})
        lines.append({"unit": f"locomo/locomo-0/{memory}", "runs": {"2000": {"answers": answers}}})
    (cluster.results / "results-full.jsonl").write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    return ["results-full.jsonl"]


def run_judges(cluster: Cluster, arguments: list[str], **more: str) -> subprocess.CompletedProcess[str]:
    return cluster.submit(*arguments, script="run_judge.sh", **more)


def notes(cluster: Cluster) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (cluster.standins / "judged").read_text().splitlines()]


def test_two_models_judge_every_open_answer(cluster: Cluster, finished: list[str]) -> None:
    job = run_judges(cluster, finished)
    assert job.returncode == 0, job.stdout + job.stderr
    outputs = [f"judged-{name}.jsonl" for name in JUDGES]
    assert sorted(path.name for path in cluster.results.iterdir()) == sorted(
        [*outputs, *finished, "judged.tar.gz"]
    )
    for name, output, note in zip(JUDGES, outputs, notes(cluster), strict=True):
        assert f" {name} has judged all 3 answers: 1 right, 1 wrong, 1 unclear\n" in job.stdout
        header, lines = read(cluster.results / output)
        assert (header["judge"], header["cases"]) == (name, 3)
        assert header["run"] == digest(cluster.results / finished[0])
        assert header["made_with"]["commit"] == COMMIT
        assert header["made_with"]["models"] == {
            name: f"{name}@1",
            "vllm": "1",
            "torch": "1",
            "gpu": "a GPU",
            "driver": "570",
        }
        entries = [json.loads(line) for line in lines]
        assert Counter(entry["verdict"] for entry in entries) == {"right": 1, "wrong": 1, "unclear": 1}
        assert len({entry["key"] for entry in entries}) == 3
        assert all(entry["tokens"] == 3 and "Is it RIGHT?" in entry["text"] for entry in entries)

        assert (note["model"], note["weights"]) == (name, "many numbers")
        assert note["template"] == 'Today is {{ "2026-12-29" }}.'
        assert note["switches"] == {"reasoning_effort": "medium", "enable_thinking": True}
        assert note["options"]["temperature"] == 0
        assert not note["options"]["skip_special_tokens"]
        assert sorted(text.partition("Reply: ")[2] for text in note["asked"]) == [
            "In May.",
            "kites",
            "the sea",
        ]
    packed = cluster.packed("judged.tar.gz")
    assert packed.keys() == {
        *outputs,
        *(f"logs/7/{name}.log" for name in (*JUDGES, "client-packages", "server-packages")),
    }
    assert packed[outputs[0]] == (cluster.results / outputs[0]).read_text()
    # Nothing that only the memories need.
    assert "word" not in job.stderr
    assert job.stdout.endswith(f" download {cluster.results}/judged.tar.gz\n")


def test_labels_decide_which_judge_counts(
    cluster: Cluster, finished: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_judges(cluster, finished).returncode == 0
    outputs = [cluster.results / f"judged-{name}.jsonl" for name in JUDGES]
    # The labels of a person who agrees with the first judge. The second one gets another verdict everywhere.
    header, lines = read(outputs[0])
    entries = [json.loads(line) for line in lines]
    labels = [{"key": entry["key"], "label": entry["verdict"]} for entry in entries]
    (cluster.results / "labels.jsonl").write_text("".join(f"{json.dumps(label)}\n" for label in labels))
    other = [entry | {"verdict": "unclear"} for entry in entries]
    header = {**header, "judge": JUDGES[1]}
    outputs[1].write_text("".join(f"{json.dumps(line)}\n" for line in (header, *other)))

    # The answers are about two questions of LoCoMo, so one of them is for the choice and one for the test.
    monkeypatch.setattr(
        judge, "LABELS", {part: {"longmemeval": 0, "locomo": 1} for part in ("choose", "test")}
    )
    verified: list[str] = []
    monkeypatch.setattr(results, "verify", lambda _, made_with: verified.append(made_with["commit"]))
    monkeypatch.setattr(results, "origin", lambda _: {"commit": "f" * 40})
    benchmarks = [
        f"--{name}={cluster.web / file}"
        for name, file in (("longmemeval", "longmemeval_s_cleaned.json"), ("locomo", "locomo10.json"))
    ]
    command = ["judge", str(cluster.results / finished[0]), *map(str, outputs), *benchmarks]
    command += ["--labels", str(cluster.results / "labels.jsonl")]
    command += ["--results", str(cluster.results / "results" / "judge.json")]
    assert main(command) == 0
    assert "so it judges the open answers." in capsys.readouterr().out
    content = results.read(cluster.results / "results" / "judge.json")
    assert (content["chosen"], content["passed"]) == (JUDGES[0], True)
    assert sum(content["labels"].values()) == 2
    commits = {"commit": COMMIT, "counted at": "f" * 40, "run": "c" * 40}
    assert commits.items() <= content["made_with"].items()
    assert content["differences"]["open answers"]["locomo"]["multi-hop"]["no verdict"] == 2
    assert list(content["made_with"]["judges"]) == list(JUDGES)
    assert verified == [COMMIT, COMMIT]

    # A judge that has not finished would look worse than it is.
    outputs[1].write_text("".join(f"{json.dumps(line)}\n" for line in (header, *other[1:])))
    assert main(command) == 1
    assert "judged-gemma-4-31b.jsonl has only 2 of 3 verdicts" in capsys.readouterr().err
    outputs[1].write_text(f"{json.dumps(header | {'run': 'another'})}\n")
    assert main(command) == 1
    assert "judged-gemma-4-31b.jsonl is about another run" in capsys.readouterr().err


def test_judges_only_what_is_missing(cluster: Cluster, finished: list[str]) -> None:
    (cluster.standins / "gemma-4-31b-fails").touch()
    job = run_judges(cluster, finished)
    assert job.returncode == 1
    assert " gemma-4-31b has failed:\n" in job.stderr
    assert "CUDA out of memory" in job.stderr
    assert "not everything is judged. Submit the same command again" in job.stderr
    assert "gpt-oss-120b has judged all 3 answers" in job.stdout
    assert "CUDA out of memory" in cluster.packed("judged.tar.gz")["logs/7/gemma-4-31b.log"]

    # The first model was stopped while it wrote the last line.
    output = cluster.results / "judged-gpt-oss-120b.jsonl"
    whole = output.read_text()
    output.write_text(whole[:-20])
    (cluster.standins / "gemma-4-31b-fails").rename(cluster.standins / "repaired")
    job = run_judges(cluster, finished, SLURM_JOB_ID="8")
    assert job.returncode == 0, job.stdout + job.stderr
    assert [(note["model"], len(note["asked"])) for note in notes(cluster)] == [
        ("gpt-oss-120b", 3),
        ("gpt-oss-120b", 1),
        ("gemma-4-31b", 3),
    ]
    assert output.read_text() == whole
    assert {"logs/7/gemma-4-31b.log", "logs/8/gemma-4-31b.log"} < cluster.packed("judged.tar.gz").keys()

    # Now there is nothing to do, so no model is loaded. Another run needs other files.
    assert run_judges(cluster, finished, SLURM_JOB_ID="9").returncode == 0
    assert len(notes(cluster)) == 3
    with (cluster.results / finished[0]).open("a") as run:
        run.write('{"unit": "locomo/locomo-0/keyword", "runs": {}}\n')
    job = run_judges(cluster, finished)
    assert job.returncode == 1
    assert "judged-gpt-oss-120b.jsonl belongs to another run" in job.stderr
    assert output.read_text() == whole


def test_goes_on_without_a_judge_that_is_stuck(cluster: Cluster, finished: list[str]) -> None:
    (cluster.standins / "gpt-oss-120b-hangs").touch()
    begun = time.monotonic()
    # Enough for the other one to start on a slow computer.
    job = run_judges(cluster, finished, EVERY="1", PATIENCE="10")
    assert time.monotonic() - begun < 50
    assert job.returncode == 1
    assert " gpt-oss-120b: loading gpt-oss-120b\n" in job.stdout
    assert " gpt-oss-120b is stuck: its log has stopped growing\n" in job.stderr
    assert "gemma-4-31b has judged all 3 answers" in job.stdout


def test_packs_the_verdicts_when_the_time_is_up(cluster: Cluster, finished: list[str]) -> None:
    (cluster.standins / "gemma-4-31b-hangs").touch()
    with subprocess.Popen(
        cluster.command(*finished, script="run_judge.sh"),
        cwd=cluster.results,
        env=cluster.variables,
        stdout=subprocess.PIPE,
        text=True,
    ) as job:
        assert job.stdout
        assert any(line.endswith(" gemma-4-31b is starting\n") for line in iter(job.stdout.readline, ""))
        begun = time.monotonic()
        job.send_signal(signal.SIGTERM)
        last = job.stdout.readlines()
    assert job.returncode == 143
    assert time.monotonic() - begun < 20
    assert "the time is up, submit the same command again to go on" in last[0]
    assert "judged-gpt-oss-120b.jsonl" in cluster.packed("judged.tar.gz")


def test_says_what_the_judges_need_before_it_downloads_anything(
    cluster: Cluster, finished: list[str]
) -> None:
    job = run_judges(cluster, ["results-small.jsonl"])
    assert (job.returncode, job.stdout) == (1, "")
    assert f"there is no results-small.jsonl in {cluster.results}" in job.stderr
    assert "name the file with the whole run" in run_judges(cluster, []).stderr
    job = run_judges(cluster, finished, SPACE="999999999")
    assert job.returncode == 1
    assert "this needs 155 GB on a disk of the node" in job.stderr
    assert not (cluster.standins / "asked").exists()
    assert [path.name for path in cluster.results.iterdir()] == finished
