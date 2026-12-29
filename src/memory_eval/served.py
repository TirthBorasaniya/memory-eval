"""Models behind the web interface of vLLM. Needs the extra ``served``.

They are reached through socket files. On a computer with several users, a port could belong to somebody else.
"""

import json
import socket
from collections.abc import Mapping, Sequence
from functools import cached_property
from http.client import HTTPConnection
from pathlib import Path
from threading import Lock
from typing import Any, Final

import numpy as np

from memory_eval.local import TASK
from memory_eval.model import Prompt, Reply, Vectors

# What the two models are called when they are served.
READER: Final = "reader"
EMBEDDER: Final = "embedder"
# Longer texts are cut off before they are turned into a vector.
LONGEST: Final = 8192
# Seconds. A request can wait behind many others, but a server that works tells its counts at once.
TIMEOUT: Final = 3600
AT_ONCE: Final = 30
# The counters of vLLM that say how much it has done.
COUNTERS: Final = {
    "vllm:request_success_total": "replies",
    "vllm:prompt_tokens_total": "read",
    "vllm:prompt_tokens_cached_total": "reused",
    "vllm:generation_tokens_total": "written",
}


class Served:
    def __init__(
        self, sockets: Path, tokenizer: Path, dimensions: int, identity: Mapping[str, Any] | None = None
    ) -> None:
        """``sockets`` is a folder with one socket for each model, and ``tokenizer`` a file of the reader."""
        self._sockets, self._file, self._dimensions = sockets, tokenizer, dimensions
        self.identity: Mapping[str, Any] = {**(identity or {}), "task": TASK, "dimensions": dimensions}
        # Tokens of all prompts, and how many of them the server knew from earlier prompts.
        self.read = self.reused = 0
        self._lock = Lock()

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        request = {
            "model": READER,
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.shared + prompt.rest},
            ],
            "max_tokens": limit,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if prompt.as_json:
            request["response_format"] = {"type": "json_object"}
        answer = self._post(READER, "/v1/chat/completions", request)
        text, usage = answer["choices"][0]["message"]["content"] or "", answer["usage"]
        with self._lock:
            self.read += usage["prompt_tokens"]
            self.reused += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return Reply(text, usage["prompt_tokens"], usage["completion_tokens"])

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        request = {
            "model": EMBEDDER,
            "input": [f"{TASK}{text}" for text in texts] if query else list(texts),
            "truncate_prompt_tokens": LONGEST,
            "truncation_side": "right",
        }
        answer = self._post(EMBEDDER, "/v1/embeddings", request)
        found = sorted(answer["data"], key=lambda entry: int(entry["index"]))
        # The model is made to be cut off, so the first numbers are a vector of their own.
        vectors = np.array([entry["embedding"][: self._dimensions] for entry in found], np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def count(self, texts: Sequence[str]) -> list[int]:
        return [len(text.ids) for text in self._tokenizer.encode_batch(list(texts), add_special_tokens=False)]

    def pulse(self) -> dict[str, int]:
        """Return what the server of the reader has done for everybody. Empty if it does not count that."""
        counts: dict[str, int] = {}
        for line in self._ask(READER, "GET", "/metrics", AT_ONCE).decode().splitlines():
            if name := COUNTERS.get(line.split("{")[0]):
                counts[name] = counts.get(name, 0) + int(float(line.rsplit(" ", 1)[1]))
        return counts

    @cached_property
    def _tokenizer(self) -> Any:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self._file))

    def _post(self, model: str, path: str, request: Mapping[str, Any]) -> dict[str, Any]:
        answer: dict[str, Any] = json.loads(self._ask(model, "POST", path, TIMEOUT, json.dumps(request)))
        return answer

    def _ask(self, model: str, method: str, path: str, timeout: int, body: str | None = None) -> bytes:
        connection = _Connection(self._sockets / model, timeout)
        try:
            connection.request(method, path, body, {"Content-Type": "application/json"} if body else {})
            response = connection.getresponse()
            content = response.read()
        finally:
            connection.close()
        if response.status != 200:
            raise RuntimeError(f"{model} replied {response.status}: {content[:500].decode(errors='replace')}")
        return content


class _Connection(HTTPConnection):
    """A connection through a file instead of an address."""

    def __init__(self, path: Path, timeout: int) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self._path))
