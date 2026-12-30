"""What a judge has to decide about public questions, the rules for it, and how well it agrees with a person.

An answer is open if exact comparison cannot settle it. A person labels some of them without knowing which
memory they come from. The first part of these labels chooses the judge, and the second part tests it.
"""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from math import sqrt
from random import Random
from statistics import NormalDist
from typing import Any, Final

from memory_eval.public import Open, Settled, settle, split

PUBLIC = LONGMEMEVAL, LOCOMO = "longmemeval", "locomo"
CHOOSE, TEST = "choose", "test"
# Labels of each part. LongMemEval has few questions with an open answer, and every question comes only once.
LABELS: Final[Mapping[str, Mapping[str, int]]] = {
    CHOOSE: {LONGMEMEVAL: 18, LOCOMO: 42},
    TEST: {LONGMEMEVAL: 42, LOCOMO: 98},
}
SEED: Final = 1
# A judge with less agreement on the second part is not used for any score.
ENOUGH: Final = 0.95

# The same for the person and for the judge. They follow the judge that LongMemEval comes with.
RULES: Final = (
    "Right means that the reply says what the expected answer says, in whatever words. Weekly is the same as"
    " every week.",
    "Everything that the question asks for has to be there. If it asks for several things, a part of them is"
    " wrong. Details that it does not ask for may be missing.",
    "The reply may say more, as long as nothing in it contradicts the expected answer.",
    "A date or time has to be the same one, as exact as in the expected answer. Words like last week count"
    " from the day of the question.",
    "A number of days, weeks, or months may be off by one. Other numbers have to be the same.",
    "If something has changed over time, the reply may also name the old state, as long as the current one is"
    " clear.",
    "If the expected answer describes what the person would like to hear, the reply is right if it makes"
    " correct use of what is known about the person. It does not need every point.",
    "Compare with the expected answer even if that seems wrong to you.",
)


class Label(StrEnum):
    RIGHT = "right"
    WRONG = "wrong"
    # A person cannot tell, or the reply of a judge has no verdict.
    UNCLEAR = "unclear"


@dataclass(frozen=True, slots=True)
class Case:
    """An open answer. Several memories can have given it."""

    key: str
    data: str
    question: Open
    reply: str
    # How many answers it stands for.
    uses: int


def cases(lines: Iterable[str], questions: Mapping[str, Open]) -> dict[str, Case]:
    """Find all open answers in the output of a run. Answers with the same words are one case."""
    texts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    found: dict[str, tuple[str, Open]] = {}
    for unit in map(json.loads, lines):
        data = unit["unit"].split("/")[0]
        if data not in PUBLIC:
            continue
        # A unit that failed has none.
        for run in unit.get("runs", {}).values():
            for answer in run["answers"]:
                question = questions[answer["question"]]
                if not question.answer:
                    continue
                if settle(question.answer, answer["text"], question.text) is Settled.OPEN:
                    words = " ".join(split(answer["text"]))
                    key = sha256(f"{question.id}\n{words}".encode()).hexdigest()[:12]
                    texts[key][answer["text"]] += 1
                    found[key] = data, question
    return {
        # The most common spelling, and the first one in the alphabet if several are.
        key: Case(key, *found[key], min(spelled, key=lambda text: (-spelled[text], text)), spelled.total())
        for key, spelled in sorted(texts.items())
    }


def draw(everything: Mapping[str, Case]) -> list[tuple[str, Case]]:
    """Pick the answers for a person, those that choose the judge first. Every question comes once at most.

    The answers come in a random order, and the first one to each question counts. So the labels are about the
    same mix as all open answers, and no question can influence both the choice and the test.
    """
    random = Random(SEED)
    parts: dict[str, list[Case]] = {CHOOSE: [], TEST: []}
    for data in PUBLIC:
        pool = [case for case in everything.values() if case.data == data for _ in range(case.uses)]
        random.shuffle(pool)
        first: dict[str, Case] = {}
        for case in pool:
            first.setdefault(case.question.id, case)
        wanted = sum(part[data] for part in LABELS.values())
        if len(first) < wanted:
            raise ValueError(f"{data} has only {len(first)} questions with an open answer")
        picked = list(first.values())[:wanted]
        random.shuffle(picked)
        for part, numbers in LABELS.items():
            parts[part] += picked[: numbers[data]]
            picked = picked[numbers[data] :]
    for chosen in parts.values():
        random.shuffle(chosen)
    return [(part, case) for part, chosen in parts.items() for case in chosen]


def prompt(case: Case) -> tuple[str, str]:
    """Return the instructions for a judge, and the case."""
    rules = "\n".join(f"- {rule}" for rule in RULES)
    system = (
        "You decide whether a reply to a question is right. You get the question, the day on which it was"
        f" asked, the expected answer, and the reply.\n{rules}\nEnd with one word: RIGHT or WRONG."
    )
    question = case.question
    return system, (
        f"Asked on {question.day.day} {question.day:%B %Y}: {question.text}\n\n"
        f"Expected answer: {question.answer}\n\nReply: {case.reply}"
    )


def verdict(text: str) -> Label:
    """Read the last word of a judge, after its thoughts. Both candidates mark where these begin and end."""
    *thoughts, final = re.split(r"<\|channel\|>final<\|message\|>|<channel\|>", text)
    found = re.findall(r"\b(?:RIGHT|WRONG)\b", final)
    if not found or (not thoughts and "<|channel" in text):
        # It was cut off while it was thinking.
        return Label.UNCLEAR
    return Label(found[-1].lower())


def interval(hits: int, total: int) -> tuple[float, float]:
    """Return the ends of the 95% interval of a share, by Wilson."""
    z = NormalDist().inv_cdf(0.975)
    middle, width = (hits + z * z / 2) / (total + z * z), z / (total + z * z)
    half = width * sqrt(hits * (total - hits) / total + z * z / 4)
    return middle - half, middle + half


def agreement(
    labels: Mapping[str, Label], verdicts: Mapping[str, Label], keys: Iterable[str]
) -> dict[str, int]:
    """Count how often a judge and a person say the same. Cases in which the person cannot tell are left out.

    A judge is lenient if it says right and the person wrong, and strict if it is the other way round. A case
    without a verdict counts as a disagreement.
    """
    pairs = Counter((labels[key], verdicts[key]) for key in keys if labels[key] is not Label.UNCLEAR)
    return {
        "same": pairs[Label.RIGHT, Label.RIGHT] + pairs[Label.WRONG, Label.WRONG],
        "total": pairs.total(),
        "lenient": pairs[Label.WRONG, Label.RIGHT],
        "strict": pairs[Label.RIGHT, Label.WRONG],
        "no verdict": pairs[Label.RIGHT, Label.UNCLEAR] + pairs[Label.WRONG, Label.UNCLEAR],
    }


def _share(counted: Mapping[str, int]) -> float:
    return counted["same"] / max(counted["total"], 1)


def assess(
    drawn: Sequence[tuple[str, Case]],
    labels: Mapping[str, Label],
    judges: Mapping[str, Mapping[str, Label]],
) -> dict[str, Any]:
    """Choose the judge by the first part of the labels, and test only this one with the second part.

    What the others would have reached on the second part is not looked at. The first one wins a tie.
    """
    keys = {part: [case.key for name, case in drawn if name == part] for part in (CHOOSE, TEST)}
    if missing := [case.key for _, case in drawn if case.key not in labels]:
        raise ValueError(f"{len(missing)} of {len(drawn)} answers have no label yet")
    choice = {name: agreement(labels, verdicts, keys[CHOOSE]) for name, verdicts in judges.items()}
    chosen = max(choice, key=lambda name: _share(choice[name]))
    test = agreement(labels, judges[chosen], keys[TEST])
    of = {data: [c.key for part, c in drawn if part == TEST and c.data == data] for data in PUBLIC}
    return {
        "labels": {label.value: sum(labels[c.key] is label for _, c in drawn) for label in Label},
        "choice": choice,
        "chosen": chosen,
        "test": test,
        "by data": {data: agreement(labels, judges[chosen], some) for data, some in of.items()},
        "passed": _share(test) >= ENOUGH,
    }


def differences(
    everything: Mapping[str, Case], labels: Mapping[str, Label], judges: Mapping[str, Mapping[str, Label]]
) -> dict[str, Any]:
    """Count which of two judges finds an open answer right, and what the labels say if only one does.

    This describes the judges. It plays no part in the choice or in the test.
    """
    one, other = judges
    groups = ("both", "neither", f"only {one}", f"only {other}", "no verdict")

    def group(key: str) -> str:
        verdicts = judges[one][key], judges[other][key]
        if Label.UNCLEAR in verdicts:
            return "no verdict"
        first, second = (verdict is Label.RIGHT for verdict in verdicts)
        if first is second:
            return "both" if first else "neither"
        return f"only {one if first else other}"

    answers = Counter((case.data, case.question.kind, group(key)) for key, case in everything.items())
    kinds = sorted({(data, kind) for data, kind, _ in answers})
    labelled = Counter((group(key), label) for key, label in labels.items() if key in everything)
    return {
        "open answers": {
            data: {
                kind: {name: answers[data, kind, name] for name in groups} for of, kind in kinds if of == data
            }
            for data in PUBLIC
        },
        "labels": {
            name: {label.value: labelled[name, label] for label in Label}
            for name in groups
            if name.startswith("only")
        },
    }
