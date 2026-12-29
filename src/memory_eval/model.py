"""What memories and questions need from a model, and recordings that can stand in for one."""

import base64
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

type Vectors = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    # Prompts that follow each other often start with the same memory. A model can read this part once.
    shared: str
    rest: str
    # Whether the reply has to be a JSON object. Only for models that can be held to that.
    as_json: bool = False


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    # Tokens of the prompt and of the text.
    read: int
    written: int


class Model(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]:
        """Everything besides the input that decides what the model returns."""
        ...

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        """Return the most likely reply, cut off after ``limit`` tokens."""
        ...

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        """Return one vector of length 1 for each text."""
        ...

    def count(self, texts: Sequence[str]) -> list[int]:
        """Count the tokens of each text."""
        ...


class Metered:
    """Adds up the tokens that pass through a model."""

    def __init__(self, model: Model) -> None:
        self._model = model
        self.read = self.written = 0

    @property
    def identity(self) -> Mapping[str, Any]:
        return self._model.identity

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        reply = self._model.generate(prompt, limit)
        self.read += reply.read
        self.written += reply.written
        return reply

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        return self._model.embed(texts, query)

    def count(self, texts: Sequence[str]) -> list[int]:
        return self._model.count(texts)


class NotRecorded(Exception):
    """The recording has no reply, because the prompt or a text is new."""


class Recorded:
    """Replays what a model once returned.

    With a ``source``, it asks that model for whatever is missing and writes it down at once, so that a run
    that was stopped can go on. Without one, anything missing raises ``NotRecorded``.

    A reply is found by its input alone, so one recording must never mix two models or two ways to ask them.
    It remembers what made it, and refuses any other source.
    """

    def __init__(self, folder: Path, source: Model | None = None) -> None:
        self._source = source
        about = folder / "about.json"
        if source is not None and about.exists():
            if json.loads(about.read_text(encoding="utf-8")) != source.identity:
                raise ValueError(f"{folder} was recorded in another way, so record into an empty folder")
        elif source is not None:
            if any(folder.glob("*.jsonl")):
                raise ValueError(f"{folder} does not say what made it, so record into an empty folder")
            folder.mkdir(parents=True, exist_ok=True)
            about.write_text(json.dumps(source.identity, indent=1) + "\n", encoding="utf-8")
        self.identity: Mapping[str, Any] = (
            json.loads(about.read_text(encoding="utf-8")) if about.exists() else {}
        )
        self._replies = _Table(folder / "replies.jsonl")
        self._vectors = _Table(folder / "vectors.jsonl")
        self._counts = _Table(folder / "counts.jsonl")

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        kind = ["json"] if prompt.as_json else []
        name = _name(prompt.system, prompt.shared, prompt.rest, str(limit), *kind)

        def ask(source: Model) -> dict[str, Any]:
            reply = source.generate(prompt, limit)
            # Only for people who read the file.
            end = " ".join(prompt.rest.split())[-100:]
            return {"end": end, "text": reply.text, "read": reply.read, "written": reply.written}

        entry = self._look_up(self._replies, [name], lambda source, _: [ask(source)], prompt.rest)[0]
        return Reply(entry["text"], entry["read"], entry["written"])

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        def ask(source: Model, missing: Sequence[int]) -> Iterable[dict[str, Any]]:
            for vector in source.embed([texts[index] for index in missing], query):
                yield {"vector": base64.b64encode(vector.astype(np.float16).tobytes()).decode()}

        names = [_name("query" if query else "text", text) for text in texts]
        entries = self._look_up(self._vectors, names, ask, *texts)
        # New vectors take the same way as recorded ones, so that both are rounded alike.
        raw = [np.frombuffer(base64.b64decode(entry["vector"]), np.float16) for entry in entries]
        vectors = np.array(raw, np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def count(self, texts: Sequence[str]) -> list[int]:
        def ask(source: Model, missing: Sequence[int]) -> Iterable[dict[str, Any]]:
            for count in source.count([texts[index] for index in missing]):
                yield {"tokens": count}

        entries = self._look_up(self._counts, [_name(text) for text in texts], ask, *texts)
        return [entry["tokens"] for entry in entries]

    @property
    def replies(self) -> dict[str, int]:
        """How many replies were used, and how many of them had been recorded before this run."""
        return {
            "used": len(self._replies.used),
            "recorded before": len(self._replies.used & self._replies.old),
        }

    def tidy(self) -> None:
        """Sort the files, and drop what was not used since they were opened."""
        for table in (self._replies, self._vectors, self._counts):
            table.tidy()

    def _look_up(
        self,
        table: "_Table",
        names: Sequence[str],
        ask: Callable[[Model, Sequence[int]], Iterable[dict[str, Any]]],
        *texts: str,
    ) -> list[Mapping[str, Any]]:
        missing = [index for index, name in enumerate(names) if name not in table.entries]
        if missing:
            if self._source is None:
                raise NotRecorded(" ".join(texts[missing[0]].split())[:200])
            for index, entry in zip(missing, ask(self._source, missing), strict=True):
                table.add(names[index], entry)
        table.used.update(names)
        return [table.entries[name] for name in names]


class _Table:
    def __init__(self, path: Path) -> None:
        self._path, self._lock = path, Lock()
        self.used: set[str] = set()
        self.entries: dict[str, Mapping[str, Any]] = {}
        if path.exists():
            *lines, rest = path.read_text(encoding="utf-8").split("\n")
            for line in lines:
                entry = json.loads(line)
                self.entries[entry.pop("key")] = entry
            if rest:
                # It was being written when the run was stopped. The next entry needs a line of its own.
                path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        self.old = frozenset(self.entries)

    def add(self, name: str, entry: Mapping[str, Any]) -> None:
        self.entries[name] = entry
        # A long line is written in pieces, and another thread could get in between.
        with self._lock, self._path.open("a", encoding="utf-8") as file:
            file.write(self._line(name))

    def tidy(self) -> None:
        self.entries = {name: self.entries[name] for name in sorted(self.used)}
        self._path.write_text("".join(map(self._line, self.entries)), encoding="utf-8")

    def _line(self, name: str) -> str:
        return json.dumps({"key": name, **self.entries[name]}, ensure_ascii=False) + "\n"


def _name(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
