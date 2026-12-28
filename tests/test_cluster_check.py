"""Runs the check for the cluster with a stand-in for vLLM, because a mistake there costs hours of waiting."""

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from memory_eval.model import Prompt
from memory_eval.planted import plant
from memory_eval.prompts import READER
from tests.scripted import Scripted

SCRIPT = Path(__file__).parents[1] / "scripts" / "cluster" / "check_models.py"


class Engine:
    """Answers like a perfect reader, in the format of gpt-oss."""

    def __init__(self, **options: Any) -> None:
        self.reader = Scripted(plant(users=4, seed=1))
        assert options["max_model_len"] == 131_072
        assert options["model"] == "/downloaded/openai/gpt-oss-120b"

    def get_tokenizer(self) -> Any:
        return SimpleNamespace(encode=lambda text: text.split())

    def chat(self, chats: list[Any], *_: Any, **options: Any) -> list[Any]:
        assert options["chat_template_kwargs"]["enable_thinking"] is False
        return [SimpleNamespace(outputs=[SimpleNamespace(text=self.reply(chat))]) for chat in chats]

    def reply(self, chat: list[dict[str, str]]) -> str:
        memory, question = chat[1]["content"].split("Question: ")
        if "red suitcase" in question:
            found = "480213" if memory.count("red suitcase") == 1 else "NOT STATED"
        else:
            found = self.reader.generate(Prompt(READER, memory, f"Question: {question}"), 60).text
        thought = "<|channel|>analysis<|message|>It says 111222.<|end|><|start|>assistant"
        return f"{thought}<|channel|>final<|message|>{found}<|return|>"


def test_the_check_runs_from_start_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vllm: Any = ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams, vllm.__version__ = Engine, SimpleNamespace, "0"
    torch: Any = ModuleType("torch")
    torch.__version__, torch.version = "0", SimpleNamespace(cuda="12.9")
    torch.cuda = SimpleNamespace(get_device_name=lambda: "a GPU")
    hub: Any = ModuleType("huggingface_hub")
    asked: list[dict[str, Any]] = []

    def snapshot_download(model: str, **options: Any) -> str:
        asked.append(options)
        return f"/downloaded/{model}"

    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = spec_from_file_location("check_models", SCRIPT)
    assert spec
    assert spec.loader
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "driver", lambda: "570")
    assert script.main(["--download", "openai/gpt-oss-120b"]) == 0
    assert script.main(["--one", "openai/gpt-oss-120b", str(tmp_path / "out.jsonl")]) == 0
    # First without the extra copies of the weights, then without the internet, and the same version.
    assert asked[0]["ignore_patterns"] == ["original/*", "metal/*"]
    assert asked[1]["local_files_only"] is True
    assert asked[0]["revision"] == asked[1]["revision"] == script.REVISIONS["openai/gpt-oss-120b"]
    result = json.loads((tmp_path / "out.jsonl").read_text())
    # Each of the four users has 17 questions that can be asked before anything is forgotten.
    assert result["right with the exact evidence"] == [68, 68]
    assert result["same reply in another order"] == [68, 68]
    assert result["found in a long prompt"] == [3, 3]
    assert result["wrong replies"] == []
    assert result["revision"].startswith("b5c939de")
