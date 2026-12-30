"""Takes the place of vLLM in the job with the judges. Writes down what it is asked for."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# How each model marks its thoughts and its answer.
FORMATS = {
    "gpt-oss-120b": "<|channel|>analysis<|message|>{}<|end|><|start|>assistant<|channel|>final<|message|>{}"
    "<|return|>",
    "gemma-4-31b": "<|channel>thought\n{}\n<channel|>{}<turn|>",
}


@dataclass
class SamplingParams:
    temperature: float
    max_tokens: int
    skip_special_tokens: bool


@dataclass
class Completion:
    text: str
    token_ids: list[int]


@dataclass
class Output:
    outputs: list[Completion]


class LLM:
    """Finds an answer right if it names a month, but it stays undecided about kites."""

    def __init__(self, model: str, **options: Any) -> None:
        self.folder, self.options = Path(model), options
        self.standins = Path(os.environ["STANDINS"])
        print(f"loading {self.folder.name}", flush=True)
        if (self.standins / f"{self.folder.name}-fails").exists():
            raise RuntimeError("CUDA out of memory")
        if (self.standins / f"{self.folder.name}-hangs").exists():
            time.sleep(60)

    def chat(
        self, chats: Any, options: SamplingParams, chat_template: str, chat_template_kwargs: Any
    ) -> list[Output]:
        asked = [chat[1]["content"] for chat in chats]
        note = {
            "model": self.folder.name,
            "weights": (self.folder / "weights").read_text(encoding="utf-8"),
            "options": self.options | vars(options),
            "template": chat_template,
            "switches": chat_template_kwargs,
            "asked": asked,
        }
        with (self.standins / "judged").open("a", encoding="utf-8") as notes:
            notes.write(f"{json.dumps(note)}\n")
        form, outputs = FORMATS[self.folder.name], []
        for text in asked:
            reply = text.rpartition("Reply: ")[2]
            word = "I cannot say" if "kites" in reply else "RIGHT" if "May" in reply else "WRONG"
            outputs.append(Output([Completion(form.format("Is it RIGHT?", word), [1, 2, 3])]))
        return outputs
