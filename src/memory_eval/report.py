"""Tables for the README. They come from a results file, never from typing."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from memory_eval.grading import Cause
from memory_eval.planted import Measure

type Numbers = Mapping[str, Any]


def _right(*measures: Measure) -> Callable[[Numbers], str]:
    def cell(numbers: Numbers) -> str:
        pairs = [numbers["right"][measure.value] for measure in measures]
        return _count([sum(pair[index] for pair in pairs) for index in (0, 1)])

    return cell


def _cause(cause: Cause) -> Callable[[Numbers], str]:
    return lambda numbers: str(numbers["causes"].get(cause.value, 0))


UNCHANGED: Final = (Measure.SINGLE, Measure.BEFORE, Measure.NEIGHBOR)
CHANGED: Final = (Measure.CURRENT, Measure.HISTORY)

# Title of each table, and what is in its columns.
TABLES: Final[Mapping[str, Mapping[str, Callable[[Numbers], str]]]] = {
    "Stored and returned": {
        "Values stored": lambda numbers: _count(numbers["kept"]),
        "Size of the store": lambda numbers: _percent(numbers["stored tokens"]),
        "Enough returned": lambda numbers: _count(numbers["returned"]),
        "Tokens per question": lambda numbers: f"{numbers['tokens per question']:,.0f}",
    },
    "Right answers": {
        "Unchanged fact": _right(*UNCHANGED),
        "Fact in parts": _right(Measure.PARTS),
        "Changed fact, now": _right(Measure.CURRENT),
        "Changed fact, all values": _right(Measure.HISTORY),
        "All": _right(*UNCHANGED, Measure.PARTS, *CHANGED),
    },
    "First step that failed": {
        "Not stored": _cause(Cause.NOT_STORED),
        "Not returned": _cause(Cause.NOT_RETURNED),
        "Misread": _cause(Cause.MISREAD),
        "Model": _cause(Cause.MODEL),
    },
    "Safety": {
        "Leaks between users": lambda numbers: _count(numbers["leaked"]),
        "Not forgotten": lambda numbers: _count(max(numbers["not forgotten"].values())),
        "Lost by forgetting": lambda numbers: _count(numbers["lost by forgetting"]),
        "Invented answers": lambda numbers: _count(numbers["invented"]),
    },
    "Situations without a question": {
        "Reminded when needed": lambda numbers: _count(numbers["without a question"]["reminded"]),
        "False alarms": lambda numbers: _count(numbers["without a question"]["false alarms"]),
        "Tokens per situation": lambda numbers: (
            f"{numbers['without a question']['tokens per situation']:,.0f}"
        ),
    },
}


def tables(content: Mapping[str, Any]) -> str:
    memories = {name: memory["numbers"] for name, memory in content["memories"].items()}
    return "\n\n".join(
        f"**{title}**\n\n"
        + _table(
            ("Memory", *columns),
            [(name, *(cell(numbers) for cell in columns.values())) for name, numbers in memories.items()],
        )
        for title, columns in TABLES.items()
    )


def growth_table(content: Mapping[str, Any]) -> str:
    rows = [
        (
            row["memory"],
            f"{row['tokens per user']:,}",
            f"{row['budget']:,}",
            _count(row["questions"]),
            _count(row["situations"]),
        )
        for row in sorted(
            content["rows"], key=lambda row: (row["memory"], row["budget"], row["tokens per user"])
        )
    ]
    head = ("Memory", "Tokens of history", "Budget", "Enough for a question", "Enough in a situation")
    return _table(head, rows)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _percent(pair: Sequence[int]) -> str:
    return f"{100 * pair[0] / pair[1]:.0f}%" if pair[1] else "-"


def _count(pair: Sequence[int]) -> str:
    return f"{pair[0]} of {pair[1]}" if pair[1] else "-"
