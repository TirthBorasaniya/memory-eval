"""Runs the check for the cluster with stand-ins for the GPU and the large packages.

A mistake in it costs hours of waiting, so the stand-ins fail in the ways in which the real ones can fail.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from memory_eval.model import Prompt
from memory_eval.planted import plant
from memory_eval.prompts import READER
from tests.scripted import Scripted

ROOT = Path(__file__).parents[1]
QWEN, GPT_OSS = "Qwen/Qwen3.6-35B-A3B-FP8", "openai/gpt-oss-120b"
PACKAGES = {
    "vllm.py": """
import os
from types import SimpleNamespace as SamplingParams
from tests.test_cluster_check import Engine
__version__ = "0"
def LLM(**options):
    # When vLLM starts, it tries out the sampler of FlashInfer, which needs a compiler.
    if os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
        print("(EngineCore pid=7) ERROR 12-28 11:52:41 [core.py:1510]     module = get_sampling_module()")
        print("(EngineCore pid=7) ERROR 12-28 11:52:41 [core.py:1510] RuntimeError: Could not find nvcc")
        raise RuntimeError("Engine core initialization failed. See root cause above.")
    return Engine(**options)
""",
    "torch.py": """
from types import SimpleNamespace
__version__, version = "0", SimpleNamespace(cuda="12.9")
cuda = SimpleNamespace(get_device_name=lambda: "a GPU")
""",
    "huggingface_hub.py": """
import json, os, pathlib
def snapshot_download(model, revision, ignore_patterns, local_files_only):
    note = pathlib.Path(os.environ["HF_HOME"], model.replace("/", "--"))
    wanted = json.dumps([revision, ignore_patterns])
    if not local_files_only:
        note.write_text(wanted)
    elif not note.exists() or note.read_text() != wanted:
        raise RuntimeError(f"IncompleteSnapshotError: The cached snapshot for {model!r} is incomplete")
    return f"/downloaded/{model}"
""",
}


class Engine:
    """Answers like a perfect reader, in the format of each model. Runs out of memory if a test wants that."""

    def __init__(self, **options: Any) -> None:
        self.reader = Scripted(plant(users=4, seed=1))
        self.model = options["model"].removeprefix("/downloaded/")
        assert self.model in (QWEN, GPT_OSS)
        assert options["max_model_len"] == 131_072

    def get_tokenizer(self) -> Any:
        return SimpleNamespace(encode=lambda text: text.split())

    def chat(self, chats: list[Any], *_: Any, **options: Any) -> list[Any]:
        assert options["chat_template_kwargs"]["enable_thinking"] is False
        if self.model == os.environ.get("TOO_LARGE") and len(chats) == 3:
            raise RuntimeError("CUDA out of memory")
        return [SimpleNamespace(outputs=[SimpleNamespace(text=self.reply(chat))]) for chat in chats]

    def reply(self, chat: list[dict[str, str]]) -> str:
        memory, question = chat[1]["content"].split("Question: ")
        if "red suitcase" in question:
            found = "480213" if memory.count("red suitcase") == 1 else "NOT STATED"
        else:
            found = self.reader.generate(Prompt(READER, memory, f"Question: {question}"), 60).text
        if self.model == QWEN:
            return f"{found}<|im_end|>"
        thought = "<|channel|>analysis<|message|>It says 111222.<|end|><|start|>assistant"
        return f"{thought}<|channel|>final<|message|>{found}<|return|>"


@pytest.fixture
def cluster(tmp_path: Path) -> dict[str, str]:
    """Build a folder like the one on the cluster after the first job, and return the variables of a job."""
    packages, work, repository = tmp_path / "packages", tmp_path / "work", tmp_path / "repository"
    for folder in (packages, work / "venv" / "bin", work / "hf", repository):
        folder.mkdir(parents=True)
    for name, text in PACKAGES.items():
        (packages / name).write_text(text)
    for path, text in {
        packages / "nvidia-smi": "echo 570.86.15",
        # The job sets PYTHONPATH to the code only. The packages belong to the environment.
        work / "venv" / "bin" / "python": (
            f'PYTHONPATH="$PYTHONPATH:{packages}:{ROOT}" exec {sys.executable} "$@"'
        ),
    }.items():
        path.write_text(f"#!/bin/sh\n{text}\n")
        path.chmod(0o755)
    for name in ("scripts", "src"):
        (repository / name).symlink_to(ROOT / name)
    variables = {"PATH": f"{packages}:{os.environ['PATH']}", "HF_HOME": str(work / "hf")}
    variables |= {"SLURM_SUBMIT_DIR": str(repository), "SLURM_JOB_ID": "7", "PYTHONPATH": str(ROOT / "src")}
    download = [str(work / "venv" / "bin" / "python"), "scripts/cluster/check_models.py", "--download"]
    subprocess.run(download, cwd=repository, env=variables, check=True)
    return variables


def submit(cluster: dict[str, str], *models: str, script: str = "check_models.sh") -> tuple[int, Any]:
    """Run the second job. Returns its exit code and, for each model, the lines in the results file."""
    repository = Path(cluster["SLURM_SUBMIT_DIR"])
    work = Path(cluster["HF_HOME"]).parent
    command = ["bash", f"scripts/cluster/{script}", "check", str(work), *models]
    job = subprocess.run(command, cwd=repository, env=cluster, capture_output=True, text=True, check=False)
    results: dict[str, list[dict[str, Any]]] = {}
    for line in (repository / "check-models-7.jsonl").read_text().splitlines():
        result = json.loads(line)
        results.setdefault(result.pop("model"), []).append(result)
        assert line in job.stdout
    return job.returncode, results


def test_checks_both_models_without_a_compiler_and_without_the_extra_weights(cluster: dict[str, str]) -> None:
    code, results = submit(cluster)
    assert code == 0
    assert list(results) == [QWEN, GPT_OSS]
    for steps in results.values():
        assert [step["step"] for step in steps] == [
            "loaded",
            "short prompts",
            "another order",
            "long prompts",
        ]
        loaded, short, order, long = steps
        assert loaded["driver"] == "570.86.15"
        assert len(loaded["revision"]) == 40
        # Each of the four users has 17 questions that can be asked before anything is forgotten.
        assert short["right with the exact evidence"] == [68, 68]
        assert short["wrong replies"] == []
        assert order["same reply in another order"] == [68, 68]
        assert long["found in a long prompt"] == [3, 3]


def test_a_part_of_the_name_checks_one_model(cluster: dict[str, str]) -> None:
    code, results = submit(cluster, "gpt-oss")
    assert code == 0
    assert list(results) == [GPT_OSS]


def test_keeps_what_was_measured_before_a_failure_and_goes_on_with_the_next_model(
    cluster: dict[str, str],
) -> None:
    code, results = submit(cluster | {"TOO_LARGE": QWEN})
    assert code == 1
    assert [step["step"] for step in results[QWEN]] == ["loaded", "short prompts", "another order", "failed"]
    assert results[QWEN][-1] == {
        "step": "failed",
        "exit code": 1,
        "errors": ["RuntimeError: CUDA out of memory"],
    }
    assert results[GPT_OSS][-1]["step"] == "long prompts"


def test_a_model_that_does_not_start_leaves_the_cause(cluster: dict[str, str], tmp_path: Path) -> None:
    script = (ROOT / "scripts" / "cluster" / "check_models.sh").read_text()
    changed = script.replace("export VLLM_USE_FLASHINFER_SAMPLER=0\n", "")
    assert changed != script
    copies = Path(cluster["SLURM_SUBMIT_DIR"]) / "scripts"
    copies.unlink()
    (copies / "cluster").mkdir(parents=True)
    (copies / "cluster" / "check_models.py").symlink_to(ROOT / "scripts" / "cluster" / "check_models.py")
    (copies / "cluster" / "check_models.sh").write_text(changed)
    code, results = submit(cluster, "qwen")
    assert code == 1
    assert results[QWEN][0]["errors"] == [
        "RuntimeError: Could not find nvcc",
        "RuntimeError: Engine core initialization failed. See root cause above.",
    ]
