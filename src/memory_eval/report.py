"""Tables for the README. They come from a results file, never from typing."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from memory_eval.compare import BACK, OTHER, SAME, by_user
from memory_eval.grading import Cause
from memory_eval.judge import ENOUGH, interval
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
        "Tokens for upkeep": lambda numbers: f"{sum(numbers['upkeep tokens'].values()):,}",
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
MADE_UP: Final[Mapping[str, Callable[[Numbers], str]]] = {
    "Right answers": lambda memory: TABLES["Right answers"]["All"](memory["numbers"]),
    "In other words": lambda memory: TABLES["Right answers"]["All"](memory["in other words"]),
    "Reminded": lambda memory: _count(memory["numbers"]["without a question"]["reminded"]),
    "False alarms": lambda memory: _count(memory["numbers"]["without a question"]["false alarms"]),
    "Leaks between users": lambda memory: _count(memory["numbers"]["leaked"]),
    "Deleted, still in a file": lambda memory: _count(memory["numbers"]["not forgotten"]["on disk"]),
    "Deleted, comes back": lambda memory: _count(memory[BACK]),
    "Lost by forgetting": lambda memory: _count(memory["numbers"]["lost by forgetting"]),
    "Invented answers": lambda memory: _count(memory["numbers"]["invented"]),
    "Size of the store": lambda memory: _percent(memory["numbers"]["stored tokens"]),
    "Tokens for upkeep": lambda memory: f"{sum(memory['numbers']['upkeep tokens'].values()):,}",
}
PUBLIC: Final[Mapping[str, Callable[[Numbers], str]]] = {
    "Right for certain": lambda memory: _count(memory["right"]),
    "Without disputed": lambda memory: _count(memory["without disputed"]["right"]),
    "Wrong for certain": lambda memory: _count(memory["wrong"]),
    "Open": lambda memory: _count(memory["open"]),
    "Says not stated": lambda memory: _count(memory["declined"]),
    "Nothing to know": lambda memory: _count(memory["nothing to know"]),
    "Evidence returned": lambda memory: _count(memory["evidence returned"]),
    "Tokens per question": lambda memory: f"{memory['tokens per question']:,.0f}",
    "Size of the store": lambda memory: _percent(memory["stored tokens"]),
    "Tokens for upkeep": lambda memory: f"{sum(memory['upkeep tokens'].values()):,}",
}
BENCHMARKS: Final = {"longmemeval": "LongMemEval", "locomo": "LoCoMo"}
# The product under test, and the simple search that it has to beat.
PRODUCT, SIMPLE = "mem0", "vector"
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


@dataclass(frozen=True, slots=True)
class _Setting:
    """One length of the histories and one budget, in either run."""

    data: str
    # Of one history.
    tokens: float
    budget: int
    # What was counted for each memory, and how it compares with vector search.
    memories: Mapping[str, Any]
    compared: Mapping[str, Any]

    def row(self, *cells: str) -> tuple[str, ...]:
        return self.data, f"{self.tokens:,.0f}", f"{self.budget:,}", *cells

    def count(self, memory: str, kind: str) -> str:
        return _count(self.compared[memory][kind]["count"])

    def ahead(self, kind: str) -> str:
        """Say by how many points the product is ahead, with the interval if there is one."""
        ahead = [f"{points:+.1f}" for points in self.compared[PRODUCT][kind]["ahead"]]
        share, *ends = ("0.0" if points in ("+0.0", "-0.0") else points for points in ahead)
        return f"{share} ({' to '.join(ends)})" if ends and {share, *ends} != {"0.0"} else share

    def is_clear(self, kind: str) -> bool:
        """Say whether zero is outside of the interval."""
        _, *ends = self.compared[PRODUCT][kind]["ahead"]
        return bool(ends) and not ends[0] <= 0 <= ends[1]

    def upkeep(self, memory: str) -> str:
        counted = self.memories[memory]
        return f"{sum(counted['upkeep tokens'].values()) / counted['stored tokens'][1]:,.1f}"


def _settings(small: Mapping[str, Any], large: Mapping[str, Any]) -> tuple[list[_Setting], list[_Setting]]:
    """Return those with made-up users, the small run first, and those of the public benchmarks."""

    def setting(data: str, histories: int, budget: int, memories: Any, compared: Any) -> _Setting:
        tokens = memories[SIMPLE]["stored tokens"][1] / histories
        return _Setting(data, tokens, budget, memories, compared)

    numbers = {name: memory["numbers"] for name, memory in small["memories"].items()}
    users, budget = small["settings"]["users"], small["settings"]["budget"]
    made_up = [setting("small", users, budget, numbers, by_user(small["memories"], SIMPLE))]
    for group in large["planted"]:
        numbers = {name: memory["numbers"] for name, memory in group["memories"].items()}
        compared = group["compared with vector"]
        made_up.append(setting("large", group["users"], group["budget"], numbers, compared))
    public = [
        setting(title, group["histories"], group["budget"], group["memories"], group["compared with vector"])
        for name, title in BENCHMARKS.items()
        for group in large[name]
    ]
    return made_up, public


def headline(small: Mapping[str, Any], large: Mapping[str, Any]) -> str:
    """Compare the right answers with Mem0 and with vector search in one table for readers in a hurry."""
    made_up, public = _settings(small, large)
    rows = []
    for setting, kind in (*((setting, OTHER) for setting in made_up), *((s, "right") for s in public)):
        _, *numbers = setting.row()
        shares = (_percent(setting.compared[name][kind]["count"]) for name in (SIMPLE, PRODUCT))
        ahead = setting.ahead(kind)
        title = setting.data if kind == "right" else f"Made-up facts, {setting.data} model"
        rows.append((title, *numbers, *shares, f"**{ahead}**" if setting.is_clear(kind) else ahead))
    head = ("Questions", "Tokens of history", "Tokens returned", "Vector search", "Mem0")
    return _table((*head, "Difference in points"), rows)


def comparison(small: Mapping[str, Any], large: Mapping[str, Any]) -> str:
    """Compare Mem0 with vector search in both runs: answers, upkeep, and what is left after a deletion."""
    made_up, public = _settings(small, large)
    head, points = ("Tokens of history", "Returned"), "Difference in points"

    def tables() -> Iterator[tuple[str, tuple[str, ...], list[tuple[str, ...]]]]:
        yield (
            "Right answers about made-up users, asked in other words",
            ("Run", *head, "Vector", "Mem0", points, "Difference, same words"),
            [
                s.row(s.count(SIMPLE, OTHER), s.count(PRODUCT, OTHER), s.ahead(OTHER), s.ahead(SAME))
                for s in made_up
            ],
        )
        yield (
            "Public questions whose answer is right for certain",
            ("Benchmark", *head, "Vector", "Mem0", points, "Open, vector", "Open, Mem0"),
            [
                s.row(
                    s.count(SIMPLE, "right"),
                    s.count(PRODUCT, "right"),
                    s.ahead("right"),
                    s.count(SIMPLE, "open"),
                    s.count(PRODUCT, "open"),
                )
                for s in public
            ],
        )
        yield (
            "Tokens that the model reads and writes for upkeep, for each token of conversation",
            ("Data", *head, "Vector", "Summary", "Mem0"),
            [s.row(*map(s.upkeep, (SIMPLE, "summary", PRODUCT))) for s in (*made_up, *public)],
        )
        yield (
            "Values that a user asked to forget",
            ("Run", *head, "In a file, vector", "In a file, Mem0", "Back, vector", "Back, Mem0", points),
            [
                s.row(
                    *(_count(s.memories[name]["not forgotten"]["on disk"]) for name in (SIMPLE, PRODUCT)),
                    *(s.count(name, BACK) for name in (SIMPLE, PRODUCT)),
                    s.ahead(BACK),
                )
                for s in made_up
            ],
        )

    return "\n\n".join(f"**{title}**\n\n{_table(names, rows)}" for title, names, rows in tables())


def overview(content: Mapping[str, Any]) -> str:
    """Show the right answers of all memories in the large run, one column for each setting."""
    planted = content["planted"]
    asked = planted[0]["compared with vector"][SIMPLE][OTHER]["count"][1]
    parts = [
        f"**Right answers about made-up users, asked in other words, of {asked}**",
        _table(
            ("Memory", *(f"{group['tokens']:,} / {group['budget']:,}" for group in planted)),
            [
                (name, *(_percent(group["compared with vector"][name][OTHER]["count"]) for group in planted))
                for name in planted[0]["memories"]
            ],
        ),
        "**Public questions whose answer is right for certain**",
        _table(
            ("Memory", *(f"{t}, {group['budget']:,}" for n, t in BENCHMARKS.items() for group in content[n])),
            [
                (
                    name,
                    *(_count(group["memories"][name]["right"]) for n in BENCHMARKS for group in content[n]),
                )
                for name in planted[0]["memories"]
            ],
        ),
    ]
    return "\n\n".join(parts)


def campaign_tables(content: Mapping[str, Any]) -> str:
    """Show the large run: a table for each length and budget, and for each public benchmark and budget."""
    read, reused = (content["prompt tokens"][part] for part in ("read", "reused"))
    parts = [
        f"{content['finished']} of {content['units']} units are finished. The model was given {read:,} tokens"
        f" and knew {_percent([reused, read])} of them already."
    ]
    for group in content["planted"]:
        title = f"Made-up facts, histories of {group['tokens']:,} tokens, {group['budget']:,} returned"
        back = {name: found[BACK]["count"] for name, found in group["compared with vector"].items()}
        memories = {name: {**memory, BACK: back[name]} for name, memory in group["memories"].items()}
        parts.append(_titled(title, MADE_UP, memories))
    for name, title in (("longmemeval", "LongMemEval, 100 questions for development"), ("locomo", "LoCoMo")):
        for group in content[name]:
            parts.append(_titled(f"{title}, {group['budget']:,} tokens returned", PUBLIC, group["memories"]))
    return "\n\n".join(parts)


def judge_tables(content: Mapping[str, Any]) -> str:
    """Show how well two judges agree with the labels of a person, and where only one of them says right."""

    def agreement(title: str, judge: str, counted: Mapping[str, int]) -> tuple[str, ...]:
        same, total = counted["same"], counted["total"]
        share = (f"{same / total:.1%}", "{:.0%} to {:.0%}".format(*interval(same, total))) if total else "--"
        kinds = (str(counted[kind]) for kind in ("lenient", "strict", "no verdict"))
        return title, judge, _count([same, total]), *share, *kinds

    chosen, test, differ = content["chosen"], content["test"], content["differences"]
    use = "it judges the open answers" if content["passed"] else "no score uses a judge"
    answers = {
        f"{BENCHMARKS[data]}, {kind}": counted
        for data, kinds in differ["open answers"].items()
        for kind, counted in kinds.items()
    }
    groups = next(iter(answers.values())).keys()
    answers["All"] = {name: sum(counted[name] for counted in answers.values()) for name in groups}
    tables = {
        "Answers in which a judge and the person say the same": _table(
            ("Labels", "Judge", "The same", "Share", "95% interval", "Lenient", "Strict", "No verdict"),
            [
                *(agreement("Choice", name, counted) for name, counted in content["choice"].items()),
                agreement("Test", chosen, test),
                *(
                    agreement(f"Test, {BENCHMARKS[data]}", chosen, counted)
                    for data, counted in content["by data"].items()
                ),
            ],
        ),
        "Open answers, by which judge finds them right": _table(
            ("Questions", "Answers", *(name.capitalize() for name in groups)),
            [
                (title, f"{sum(counted.values()):,}", *(f"{count:,}" for count in counted.values()))
                for title, counted in answers.items()
            ],
        ),
        "What the person says about answers that only one judge finds right": _table(
            ("Right for", "Labels", "Right", "Wrong", "Cannot tell"),
            [
                (name.capitalize(), str(sum(counted.values())), *map(str, counted.values()))
                for name, counted in differ["labels"].items()
            ],
        ),
    }
    return "\n\n".join(
        [
            f"{chosen} agrees with the person in {test['same'] / test['total']:.1%} of the test. At least"
            f" {ENOUGH:.0%} are needed, so {use}.",
            *(f"**{title}**\n\n{table}" for title, table in tables.items()),
        ]
    )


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
    return f"{pair[0]:,} of {pair[1]:,}" if pair[1] else "-"
