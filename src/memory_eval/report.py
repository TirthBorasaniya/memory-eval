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


# Only for a run that asked questions in other words as well.
IN_OTHER_WORDS: Final[Mapping[str, Callable[[Numbers], str]]] = {
    "Enough returned": TABLES["Stored and returned"]["Enough returned"],
    **TABLES["Right answers"],
    "Invented answers": TABLES["Safety"]["Invented answers"],
}
GROWTH: Final = {
    "questions": "Enough for a question",
    "in other words": "Enough for one in other words",
    "situations": "Enough in a situation",
}


def tables(content: Mapping[str, Any]) -> str:
    memories = content["memories"]
    numbers = {name: memory["numbers"] for name, memory in memories.items()}
    parts = [_titled(title, columns, numbers) for title, columns in TABLES.items()]
    hard = {name: memory["in other words"] for name, memory in memories.items() if "in other words" in memory}
    if hard:
        parts.insert(2, _titled("Questions in other words", IN_OTHER_WORDS, hard))
    return "\n\n".join(parts)


def growth_table(content: Mapping[str, Any]) -> str:
    kinds = [kind for kind in GROWTH if kind in content["rows"][0]]
    rows = [
        (
            row["memory"],
            f"{row['tokens per user']:,}",
            f"{row['budget']:,}",
            *(_count(row[kind]) for kind in kinds),
        )
        for row in sorted(
            content["rows"], key=lambda row: (row["memory"], row["budget"], row["tokens per user"])
        )
    ]
    return _table(("Memory", "Tokens of history", "Budget", *(GROWTH[kind] for kind in kinds)), rows)


def _titled(
    title: str, columns: Mapping[str, Callable[[Numbers], str]], memories: Mapping[str, Numbers]
) -> str:
    rows = [(name, *(cell(numbers) for cell in columns.values())) for name, numbers in memories.items()]
    return f"**{title}**\n\n{_table(('Memory', *columns), rows)}"


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def _percent(pair: Sequence[int]) -> str:
    return f"{100 * pair[0] / pair[1]:.0f}%" if pair[1] else "-"


def _count(pair: Sequence[int]) -> str:
    return f"{pair[0]} of {pair[1]}" if pair[1] else "-"
