"""Lets a model judge the public answers of a run that exact comparison leaves open.

    python scripts/cluster/judge_answers.py MODEL FOLDER RUN OUTPUT

MODEL is a table in files.toml, and FOLDER has what fetch.py has downloaded. RUN is the file with the whole
run. OUTPUT gets a line for every answer. What it has from an earlier job is not judged again. This has to run
in the environment of vLLM.
"""

import json
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from fetch import about

from memory_eval import judge, merge, results
from memory_eval.public import questions

# Tokens of a prompt with its reply, and of a reply with its thoughts. The longest prompt has about 600.
CONTEXT, REPLY = 8192, 4096
# Verdicts are saved after so many answers.
PART = 1000
# The first is for gpt-oss, the second for Gemma. A template ignores what it does not know.
THINK = {"reasoning_effort": "medium", "enable_thinking": True}
# The template of gpt-oss names the current day. So the same answer could get another verdict tomorrow.
TODAY, FIXED = 'strftime_now("%Y-%m-%d")', '"2026-12-29"'


def main(arguments: list[str]) -> int:
    model, *paths = arguments
    folder, run, output = map(Path, paths)
    header, lines = merge.read(run)
    benchmarks = folder / "longmemeval" / "longmemeval_s_cleaned.json", folder / "locomo" / "locomo10.json"
    cases = judge.cases(lines, questions(*benchmarks, header["made_with"]["data"]))
    described = {
        "judge": model,
        "made_with": results.origin(Path.cwd()) | {"models": about([model])},
        "run": results.checksum(run),
        "cases": len(cases),
    }
    first, written = merge.earlier(output, described)
    # Leaves out the line that was being written when the last job was stopped.
    merge.begin(output, first, written)
    entries = [json.loads(line) for line in written]
    known = {entry["key"] for entry in entries}
    left = [case for key, case in cases.items() if key not in known]
    for part in ask(folder / model, left) if left else ():
        with output.open("a", encoding="utf-8") as file:
            file.write("".join(f"{json.dumps(entry, ensure_ascii=False)}\n" for entry in part))
        entries += part
        # The logs of vLLM tell how fast it is.
        print(f"judged {len(entries)} of {len(cases)} answers", flush=True)
    found = Counter(entry["verdict"] for entry in entries)
    print(f"judged all {len(cases)} answers:", ", ".join(f"{found[label]} {label}" for label in judge.Label))
    return 0


def ask(folder: Path, cases: Sequence[judge.Case]) -> Iterator[list[dict[str, Any]]]:
    """Load a model, and yield its verdicts part by part."""
    import vllm

    template = (folder / "chat_template.jinja").read_text(encoding="utf-8").replace(TODAY, FIXED)
    llm = vllm.LLM(
        model=str(folder),
        max_model_len=CONTEXT,
        gpu_memory_utilization=0.9,
        language_model_only=True,
        seed=0,
    )
    # The special tokens say where the thoughts end.
    options = vllm.SamplingParams(temperature=0, max_tokens=REPLY, skip_special_tokens=False)
    for start in range(0, len(cases), PART):
        some = cases[start : start + PART]
        chats = [
            [{"role": "system", "content": rules}, {"role": "user", "content": text}]
            for rules, text in map(judge.prompt, some)
        ]
        outputs = llm.chat(chats, options, chat_template=template, chat_template_kwargs=THINK)
        yield [
            {
                "key": case.key,
                "verdict": judge.verdict(output.outputs[0].text),
                "tokens": len(output.outputs[0].token_ids),
                "text": output.outputs[0].text,
            }
            for case, output in zip(some, outputs, strict=True)
        ]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
