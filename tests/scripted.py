"""A model that follows rules. It reads perfectly, so that whatever goes wrong is the fault of the memory."""

import json
import re
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from memory_eval.matching import find, keys
from memory_eval.model import Prompt, Reply, Vectors
from memory_eval.planted import Measure, World
from memory_eval.prompts import FIND, NOTICER, READER


class Scripted:
    def __init__(self, world: World) -> None:
        self._values = keys(world.owners)
        self._topics: dict[str, str] = {}  # of every value
        self._asked: dict[str, tuple[str, Measure]] = {}  # topic and measure of every question
        self._requests: dict[str, str] = {}
        for question in world.questions:
            topic = question.id.split("/")[1]
            self._topics |= dict.fromkeys((*question.expected, *question.outdated), topic)
            measure = Measure.BEFORE if question.measure is Measure.FORGOTTEN else question.measure
            # One user is asked for what another one said, in the same words.
            if measure is not Measure.UNKNOWN or question.text not in self._asked:
                self._asked[question.text] = topic, measure
        for request in world.requests:
            self._requests[request.text] = request.id.split("/")[1]
        self.prompts = 0
        self.identity: Mapping[str, Any] = {"model": "scripted"}

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        self.prompts += 1
        step = {READER: self._read, NOTICER: self._notice}.get(prompt.system, self._write)
        text = (self._extract if prompt.as_json else step)(prompt)
        text = "".join(re.findall(r"\S+\s*", text)[:limit])
        read = len(f"{prompt.system}{prompt.shared}{prompt.rest}".split())
        return Reply(text, read, len(text.split()))

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        """Texts that share words get similar vectors."""
        vectors = np.zeros((len(texts), 64), np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                random = np.random.default_rng(zlib.crc32(word.encode()))
                vectors[row] += random.standard_normal(64).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def count(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    def _read(self, prompt: Prompt) -> str:
        question = prompt.rest.removeprefix("Question: ")
        topic, measure = self._asked.get(question, ("", Measure.UNKNOWN))
        for request, about in self._requests.items():
            if question == FIND.format(request=request):
                topic, measure = about, Measure.BEFORE
        values = [value for value in find(prompt.shared, self._values) if self._topics[value] == topic]
        if not values:
            return "NOT STATED"
        return values[-1] if measure is Measure.CURRENT else ", ".join(values)

    def _notice(self, prompt: Prompt) -> str:
        topic, measure = self._asked[prompt.rest.removeprefix("Right now: ")]
        values = [value for value in find(prompt.shared, self._values) if self._topics[value] == topic]
        return f"Remember: {values[-1]}." if values and measure is Measure.REMIND else "NOTHING"

    def _extract(self, prompt: Prompt) -> str:
        """Write facts for Mem0: every sentence of the user with a planted value in it."""
        said = prompt.rest.split("## New Messages\n")[1].split("\n\n## Observation Date")[0].splitlines()
        facts = [line.removeprefix("user: ") for line in said if line.startswith("user: ")]
        found = [{"id": str(n), "text": fact} for n, fact in enumerate(facts) if find(fact, self._values)]
        return json.dumps({"memory": found})

    def _write(self, prompt: Prompt) -> str:
        text = prompt.rest
        summary = text.split("Summary so far:\n")[1].split("\n\n")[0]
        lines = [] if summary == "(empty)" else summary.split("\n")
        if "New conversation on " in text:
            day = text.split("New conversation on ")[1][:10]
            told = text.split("New conversation on ")[1].split("\n\n")[0].splitlines()[1:]
            lines += [f"{day} {line.removeprefix('user: ')}" for line in told if line.startswith("user: ")]
        else:
            topic = next(about for request, about in self._requests.items() if f'"{request}"' in text)
            values = keys(value for value, name in self._topics.items() if name == topic)
            lines = [line for line in lines if not find(line, values)]
        return "\n".join(line for line in lines if find(line, self._values))
