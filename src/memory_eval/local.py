"""A small model on this computer. Needs the packages of the extra ``models`` and the files below."""

import ctypes
import gc
import hashlib
import os
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Final

import numpy as np

from memory_eval.model import Prompt, Reply, Vectors

READER: Final = "qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf"
EMBEDDER: Final = "qwen3-embedding-0.6b"
# Tells the embedder what a search is for. Stored texts have no such line.
TASK: Final = "Instruct: Given a question or a situation, find the earlier messages that help with it\nQuery:"
# What the reader expects before, between, and after the instructions and the message. The empty thought at
# the end makes it answer at once.
CHAT: Final = (
    "<|im_start|>system\n",
    "<|im_end|>\n<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
)


def adapter(dimensions: int) -> dict[str, Any]:
    """Describe how this module asks the models. A recording made in another way is out of date."""
    return {
        "reader": READER,
        "embedder": EMBEDDER,
        "chat": list(CHAT),
        "task": TASK,
        "dimensions": dimensions,
    }


class Local:
    """llama.cpp writes and counts tokens, Transformers makes the vectors. Loads each model when needed."""

    def __init__(self, models: Path, context: int, dimensions: int, gpu: bool, threads: int = 4) -> None:
        if not gpu:
            # Has to be set before llama.cpp is loaded, which otherwise fails without access to the GPU.
            os.environ["GGML_METAL_DEVICES"] = "0"
        self._models, self._context, self._dimensions = models, context, dimensions
        self._gpu, self._threads = gpu, threads
        self._reader: Any = None
        self._embedder: Any = None
        # The state after the instructions of the last prompt, and after the part that it shared with others.
        self._states: list[tuple[list[int], Any]] = []

    @cached_property
    def identity(self) -> Mapping[str, Any]:
        files = {"reader": self._models / READER, "embedder": self._models / EMBEDDER / "model.safetensors"}
        return adapter(self._dimensions) | {f"{name} sha256": _sha256(path) for name, path in files.items()}

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        reader = self._load_reader()
        before, between, after = map(self._marks, CHAT)
        system = [*before, *self._tokens(prompt.system), *between]
        shared, rest = self._tokens(prompt.shared), [*self._tokens(prompt.rest), *after]
        length = len(system) + len(shared) + len(rest)
        if length + limit > self._context:
            raise ValueError(f"the prompt needs more than {self._context} tokens")
        self._begin(system, shared)
        reader.eval(rest)
        written: list[int] = []
        while (token := self._most_likely()) != reader.token_eos() and len(written) < limit:
            written.append(token)
            reader.eval([token])
        return Reply(reader.detokenize(written).decode(errors="replace"), length, len(written))

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        import torch

        tokenizer, model = self._load_embedder()
        if query:
            texts = [f"{TASK}{text}" for text in texts]
        vectors = []
        with torch.inference_mode():
            for text in texts:
                # One at a time, so that a vector does not depend on what else is in the batch.
                batch = tokenizer(text, truncation=True, max_length=8192, return_tensors="pt").to(
                    model.device
                )
                last = model(**batch).last_hidden_state[0, -1, : self._dimensions]
                vectors.append(torch.nn.functional.normalize(last, dim=0).float().cpu().numpy())
        return np.stack(vectors)

    def count(self, texts: Sequence[str]) -> list[int]:
        self._load_reader()
        return [len(self._tokens(text)) for text in texts]

    def release_embedder(self) -> None:
        """Make room for the other model."""
        self._embedder = None
        gc.collect()

    def _begin(self, *parts: list[int]) -> None:
        """Read the parts, or go back to a state in which they were read before."""
        import llama_cpp

        reader, start, states = self._reader, list[int](), []
        for part in filter(None, parts):
            start = start + part
            states.append((start, next((state for old, state in self._states if old == start), None)))
        reader.reset()
        llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(reader.ctx), True)
        self._states = []
        for start, state in states:
            if state is not None:
                llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(reader.ctx), True)
                if not llama_cpp.llama_state_seq_set_data(reader.ctx, state, len(state), 0):
                    raise RuntimeError("the saved state does not fit")
                reader.n_tokens = len(start)
            else:
                reader.eval(start[reader.n_tokens :])
                state = (ctypes.c_uint8 * llama_cpp.llama_state_seq_get_size(reader.ctx, 0))()
                llama_cpp.llama_state_seq_get_data(reader.ctx, state, len(state), 0)
            self._states.append((start, state))

    def _most_likely(self) -> int:
        import llama_cpp

        scores = llama_cpp.llama_get_logits_ith(self._reader.ctx, -1)
        return int(np.argmax(np.ctypeslib.as_array(scores, (self._reader.n_vocab(),))))

    def _tokens(self, text: str) -> list[int]:
        """Split a text. A mark such as <|im_end|> in it is plain text, and does not end the message."""
        tokens: list[int] = self._reader.tokenize(text.encode(), add_bos=False, special=False)
        return tokens

    def _marks(self, text: str) -> list[int]:
        """Split a part of the chat format."""
        tokens: list[int] = self._reader.tokenize(text.encode(), add_bos=False, special=True)
        return tokens

    def _load_reader(self) -> Any:
        if self._reader is None:
            import llama_cpp.llama_cpp as low
            from llama_cpp import Llama

            if not self._gpu:
                # Reads prompts twice as fast on Apple processors. The class has no option for it.
                usual = low.llama_model_default_params

                def plain_weights() -> Any:
                    parameters = usual()
                    parameters.use_extra_bufts = False
                    return parameters

                low.llama_model_default_params = plain_weights
            self._reader = Llama(
                str(self._models / READER),
                n_ctx=self._context,
                n_gpu_layers=-1 if self._gpu else 0,
                n_threads=self._threads,
                n_threads_batch=self._threads,
                seed=0,
                verbose=False,
            )
        return self._reader

    def _load_embedder(self) -> Any:
        if self._embedder is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(self._threads)
            folder = self._models / EMBEDDER
            device = "mps" if self._gpu else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(folder)
            model = AutoModel.from_pretrained(folder, dtype=torch.float32).to(device).eval()
            self._embedder = tokenizer, model
        return self._embedder


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
