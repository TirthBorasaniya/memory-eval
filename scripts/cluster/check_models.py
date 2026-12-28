"""Checks on a GPU that a model runs with vLLM, answers correctly, and how fast it reads long prompts.

    python scripts/cluster/check_models.py --download MODEL [MODEL ...]
    python scripts/cluster/check_models.py OUTPUT.jsonl MODEL [MODEL ...]

The second command adds one line per model to the output. Every model gets a process of its own, because vLLM
does not give all memory back.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from memory_eval.grading import Outcome, grade
from memory_eval.matching import keys
from memory_eval.planted import LATE, SITUATIONS, World, plant
from memory_eval.prompts import READER

# Fixed versions, so that a later run loads the same files.
REVISIONS = {
    "Qwen/Qwen3.6-35B-A3B-FP8": "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
    "openai/gpt-oss-120b": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
}
CONTEXT = 131_072
# Leaves room for the instructions and the question.
LONG = 118_000
FINAL = "<|channel|>final<|message|>"


def main(arguments: list[str]) -> int:
    if arguments[:1] == ["--download"]:
        from huggingface_hub import snapshot_download

        for model in arguments[1:]:
            # These folders of gpt-oss repeat the weights in other formats.
            snapshot_download(model, revision=REVISIONS.get(model), ignore_patterns=["original/*", "metal/*"])
        return 0
    if arguments[:1] == ["--one"]:
        result = check(arguments[1])
        with Path(arguments[2]).open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")
        return 0
    output, *models = arguments
    failed = 0
    for model in models:
        command = [sys.executable, __file__, "--one", model, output]
        code = subprocess.run(command, check=False).returncode  # noqa: S603
        failed += code != 0
        print(f"{model}: {'ok' if code == 0 else f'failed with code {code}'}", flush=True)
    return min(failed, 1)


def check(model: str) -> dict[str, Any]:
    import torch
    import vllm
    from huggingface_hub import snapshot_download

    # By path, because vLLM asks the internet which version a name stands for, even if it is downloaded.
    folder = snapshot_download(model, revision=REVISIONS.get(model), local_files_only=True)
    started = time.monotonic()
    llm = vllm.LLM(
        model=folder,
        max_model_len=CONTEXT,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        language_model_only=True,
        seed=0,
    )
    loaded = time.monotonic() - started
    short = questions(plant(users=4, seed=1))
    replies = answer(vllm, llm, [prompt for prompt, _ in short])
    outcomes = [judge(reply) for reply, (_, judge) in zip(replies, short, strict=True)]
    # The same questions in another order get other neighbors in the batch, which can change a reply.
    again = answer(vllm, llm, [prompt for prompt, _ in short][::-1])[::-1]
    long = long_prompts(llm)
    started = time.monotonic()
    found = answer(vllm, llm, [prompt for prompt, _ in long])
    seconds = time.monotonic() - started
    read = sum(length for _, length in long)
    return {
        "model": model,
        "revision": REVISIONS.get(model),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "driver": driver(),
        "deep_gemm": os.environ.get("VLLM_USE_DEEP_GEMM", "default"),
        "seconds to load": round(loaded),
        "right with the exact evidence": [outcomes.count(Outcome.RIGHT), len(outcomes)],
        "same reply in another order": [
            sum(a == b for a, b in zip(replies, again, strict=True)),
            len(replies),
        ],
        "found in a long prompt": [sum("480213" in reply for reply in found), len(found)],
        "tokens read per second": round(read / seconds),
        "wrong replies": [
            r for r, outcome in zip(replies, outcomes, strict=True) if outcome != Outcome.RIGHT
        ][:5],
    }


def questions(world: World) -> list[tuple[str, Any]]:
    """Return prompts with exactly the right lines, and a function that grades the reply to each."""
    lines = {turn.id: line for s in world.sessions for turn, line in zip(s.turns, s.lines, strict=True)}
    prompts = []
    for question in world.questions:
        if question.measure in LATE | SITUATIONS:
            continue
        memory = "\n".join(lines[turn] for turn in question.evidence) or "(empty)"
        own = keys(value for value, owner in world.owners.items() if owner == question.user)

        def judge(reply: str, question: Any = question, own: dict[str, str] = own) -> Outcome:
            return grade(question, reply, "", own, {})

        prompts.append((f"Memory:\n{memory}\n\nQuestion: {question.text}", judge))
    return prompts


def long_prompts(llm: Any) -> list[tuple[str, int]]:
    """Return prompts that nearly fill the context, with one fact near the start, the middle, and the end."""
    tokenizer = llm.get_tokenizer()
    day = plant(users=1, seed=2)
    talk = "\n".join(line for session in day.sessions for line in session.lines)
    repeats = LONG // len(tokenizer.encode(talk))
    prompts = []
    for number, place in enumerate((0.05, 0.5, 0.95)):
        # The number in front keeps one prompt from reusing what was read for another one.
        blocks = [f"Part {number}.{block}\n{talk}" for block in range(repeats)]
        blocks.insert(int(place * repeats), "2026-07-01 user: The code of the red suitcase is 480213.")
        text = "\n".join(blocks)
        prompt = f"Memory:\n{text}\n\nQuestion: What is the code of the red suitcase?"
        prompts.append((prompt, len(tokenizer.encode(prompt))))
    return prompts


def answer(vllm: Any, llm: Any, prompts: list[str]) -> list[str]:
    """Return greedy replies without the thinking that comes before them."""
    chats = [[{"role": "system", "content": READER}, {"role": "user", "content": text}] for text in prompts]
    options = vllm.SamplingParams(temperature=0, max_tokens=1024, skip_special_tokens=False)
    # The first is for Qwen, the second for gpt-oss. A template ignores what it does not know.
    switches = {"enable_thinking": False, "reasoning_effort": "low"}
    outputs = llm.chat(chats, options, chat_template_kwargs=switches, use_tqdm=False)
    texts = [output.outputs[0].text.split(FINAL)[-1] for output in outputs]
    return [text.replace("<|return|>", "").replace("<|im_end|>", "").strip() for text in texts]


def driver() -> str:
    command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()  # noqa: S603


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
