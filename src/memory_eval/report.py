"""Tables for the README. They come from a results file, never from typing."""

from collections.abc import Mapping, Sequence
from typing import Any

from memory_eval.grading import Cause
from memory_eval.memories import Name

CAUSES: Mapping[Cause, str] = {
    Cause.NOT_STORED: "Not stored",
    Cause.NOT_RETURNED: "Not returned",
    Cause.MISREAD: "Misread",
    Cause.MODEL: "Model",
}


def tables(content: Mapping[str, Any]) -> str:
    memories = content["memories"]
    return "\n\n".join((_overview(memories), _losses(memories), _situations(memories)))


def growth_table(content: Mapping[str, Any]) -> str:
    rows = [
        (
            row["memory"],
            f"{row['tokens per user']:,}",
            f"{row['budget']:,}",
            _percent(row["questions"]),
            _percent(row["situations"]),
        )
        for row in sorted(
            content["rows"], key=lambda row: (row["memory"], row["budget"], row["tokens per user"])
        )
    ]
    return _table(("Memory", "Tokens of history", "Budget", "Questions", "Situations"), rows)


def _overview(memories: Mapping[str, Any]) -> str:
    rows = []
    for name, memory in memories.items():
        numbers = memory["numbers"]
        right = [
            value for measure, value in numbers["right"].items() if measure not in ("unknown", "forgotten")
        ]
        left = list(numbers["not forgotten"].values())
        rows.append(
            (
                name,
                _percent(numbers["kept"]),
                _percent(numbers["returned"]),
                _percent([sum(pair[index] for pair in right) for index in (0, 1)]),
                _count(numbers["invented"]),
                _count(max(left)) if left[0][1] else "-",
                f"{numbers['tokens per question']:,.0f}",
            )
        )
    head = (
        "Memory", "Facts stored", "Returned", "Right answers",
        "Invented answers", "Not forgotten", "Tokens per question",
    )  # fmt: skip
    return _table(head, rows)


def _losses(memories: Mapping[str, Any]) -> str:
    rows = [
        (name, *(str(memory["numbers"]["causes"].get(cause.value, 0)) for cause in CAUSES))
        for name, memory in memories.items()
        if name != Name.NONE
    ]
    return _table(("Memory", *CAUSES.values()), rows)


def _situations(memories: Mapping[str, Any]) -> str:
    rows = []
    for name, memory in memories.items():
        numbers = memory["numbers"]["without a question"]
        reminded, alarms = _count(numbers["reminded"]), _count(numbers["false alarms"])
        rows.append((name, reminded, alarms, f"{numbers['tokens per situation']:,.0f}"))
    return _table(("Memory", "Reminded when needed", "False alarms", "Tokens per situation"), rows)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _percent(pair: Sequence[int]) -> str:
    return f"{100 * pair[0] / pair[1]:.0f}%" if pair[1] else "-"


def _count(pair: Sequence[int]) -> str:
    return f"{pair[0]} of {pair[1]}"
