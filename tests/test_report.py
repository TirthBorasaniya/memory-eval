"""Whether every number of a comparison is in its own column."""

from typing import Any

from memory_eval.report import (
    campaign_tables,
    comparison,
    growth_table,
    headline,
    judge_tables,
    overview,
)

NAMES = ("vector", "summary", "mem0")


def small() -> dict[str, Any]:
    """Six users with one question in each wording and one deletion. Mem0 answers half of the hard ones."""
    memories = {}
    for name in NAMES:
        answers, removals = {}, {}
        for user in range(6):
            right = name != "mem0" or user % 2 == 0
            answers[f"u{user}/a/single"] = {"measure": "single", "outcome": "right"}
            answers[f"u{user}/a/single/hard"] = {
                "measure": "single",
                "outcome": "right" if right else "declined",
            }
            removals[f"u{user}/b"] = {
                "returned": name == "vector",
                "returned_later": False,
                "answered": False,
            }
        numbers = {
            "stored tokens": [600, 1200],
            "upkeep tokens": {"read": {"vector": 0, "summary": 5400, "mem0": 119_000}[name], "written": 600},
            "not forgotten": {"on disk": [{"vector": 1, "summary": 2, "mem0": 6}[name], 6]},
        }
        memories[name] = {"numbers": numbers, "cases": {"answers": answers, "removals": removals}}
    return {"settings": {"users": 6, "budget": 150}, "memories": memories}


def large() -> dict[str, Any]:
    def found(count: int, ahead: list[float]) -> dict[str, Any]:
        return {"count": [count, 1540], "ahead": ahead}

    numbers = small()["memories"]["mem0"]["numbers"] | {
        "leaked": [11, 99],
        "right": {name: [2, 9] for name in ("single", "before", "neighbor", "parts", "current", "history")},
        "without a question": {"reminded": [13, 99], "false alarms": [14, 99]},
        "lost by forgetting": [15, 99],
        "invented": [16, 99],
    }
    planted = {
        "tokens": 8000,
        "budget": 2000,
        "users": 3,
        "memories": {name: {"numbers": numbers, "in other words": numbers} for name in NAMES},
        "compared with vector": {
            name: {
                "in the same words": found(20, [0.04, -0.04, 0.02]),
                "in other words": found(number, [-12.34, -20, 0]),
                "came back": found(number + 1, [1.25, 0.5, 2]),
            }
            for number, name in zip((30, 40, 50), NAMES, strict=True)
        },
    }
    kinds = ("right", "open", "declined", "nothing to know", "wrong")
    memory = {
        **{name: [n, 1540] for n, name in enumerate(kinds, 60)},
        "without disputed": {"right": [70, 1441]},
        "evidence returned": [71, 1478],
        "tokens per question": 1234.4,
        "stored tokens": [500, 1000],
        "upkeep tokens": {"read": 20_000, "written": 500},
    }
    public = {
        "budget": 2000,
        "histories": 10,
        "memories": dict.fromkeys(NAMES, memory),
        "compared with vector": {
            name: {"right": found(80, [3]), "open": found(81, [4]), "declined": found(82, [5])}
            for name in NAMES
        },
    }
    return {
        "planted": [planted],
        "longmemeval": [public],
        "locomo": [public],
        "units": 9,
        "finished": 9,
        "prompt tokens": {"read": 2000, "reused": 500},
    }


def rows(text: str) -> list[list[str]]:
    """Return the lines of all tables without their heads."""
    return [block.splitlines()[2:] for block in text.split("\n\n") if block.startswith("| ")]


def test_the_main_table_marks_differences_that_are_not_chance() -> None:
    content = large()
    assert headline(small(), content).splitlines()[2:] == [
        "| Made-up facts, small model | 200 | 150 | 100% | 50% | -50.0 (-107.5 to +7.5) |",
        "| Made-up facts, large model | 400 | 2,000 | 2% | 3% | -12.3 (-20.0 to 0.0) |",
        "| LongMemEval | 100 | 2,000 | 5% | 5% | +3.0 |",
        "| LoCoMo | 100 | 2,000 | 5% | 5% | +3.0 |",
    ]
    content["planted"][0]["compared with vector"]["mem0"]["in other words"]["ahead"] = [-12.34, -20, -0.1]
    content["locomo"][0]["compared with vector"]["mem0"]["right"]["ahead"] = [3, 1, 5]
    _, large_model, _, locomo = headline(small(), content).splitlines()[2:]
    assert large_model.endswith("| **-12.3 (-20.0 to -0.1)** |")
    assert locomo.endswith("| **+3.0 (+1.0 to +5.0)** |")


def test_compares_both_runs() -> None:
    answers, public, upkeep, deleted = rows(comparison(small(), large()))
    assert answers == [
        "| small | 200 | 150 | 6 of 6 | 3 of 6 | -50.0 (-107.5 to +7.5) | 0.0 |",
        "| large | 400 | 2,000 | 30 of 1,540 | 50 of 1,540 | -12.3 (-20.0 to 0.0) | 0.0 |",
    ]
    assert public == [
        f"| {name} | 100 | 2,000 | 80 of 1,540 | 80 of 1,540 | +3.0 | 81 of 1,540 | 81 of 1,540 |"
        for name in ("LongMemEval", "LoCoMo")
    ]
    assert upkeep == [
        "| small | 200 | 150 | 0.5 | 5.0 | 99.7 |",
        "| large | 400 | 2,000 | 99.7 | 99.7 | 99.7 |",
        "| LongMemEval | 100 | 2,000 | 20.5 | 20.5 | 20.5 |",
        "| LoCoMo | 100 | 2,000 | 20.5 | 20.5 | 20.5 |",
    ]
    assert deleted == [
        "| small | 200 | 150 | 1 of 6 | 6 of 6 | 6 of 6 | 0 of 6 | -100.0 (-100.0 to -100.0) |",
        "| large | 400 | 2,000 | 6 of 6 | 6 of 6 | 31 of 1,540 | 51 of 1,540 | +1.2 (+0.5 to +2.0) |",
    ]


def test_shows_all_memories_of_the_large_run() -> None:
    answers, public = rows(overview(large()))
    assert answers == ["| vector | 2% |", "| summary | 3% |", "| mem0 | 3% |"]
    assert public == [f"| {name} | 60 of 1,540 | 60 of 1,540 |" for name in NAMES]
    made_up, *benchmarks = rows(campaign_tables(large()))
    assert made_up[0] == (
        "| vector | 12 of 54 | 12 of 54 | 13 of 99 | 14 of 99 | 11 of 99 | 6 of 6 | 31 of 1,540 | 15 of 99 |"
        " 16 of 99 | 50% | 119,600 |"
    )
    assert benchmarks[0][0] == (
        "| vector | 60 of 1,540 | 70 of 1,441 | 64 of 1,540 | 61 of 1,540 | 62 of 1,540 | 63 of 1,540"
        " | 71 of 1,478 | 1,234 | 50% | 20,500 |"
    )


def test_growing_histories_have_a_line_for_each_search_length_and_budget() -> None:
    row = {
        "memory": "keyword",
        "tokens per user": 8123,
        "budget": 2000,
        "questions": [3, 4],
        "situations": [1, 2],
    }
    assert growth_table({"rows": [row]}).splitlines()[::2] == [
        "| Memory | Tokens of history | Budget | Enough for a question | Enough in a situation |",
        "| keyword | 8,123 | 2,000 | 3 of 4 | 1 of 2 |",
    ]


def test_shows_how_well_the_judges_agree_and_where_they_differ() -> None:
    def counted(same: int, total: int) -> dict[str, int]:
        return {"same": same, "total": total, "lenient": 1, "strict": 2, "no verdict": 3}

    def answers(*counts: int) -> dict[str, int]:
        return dict(zip(("both", "neither", "only a", "only b", "no verdict"), counts, strict=True))

    content = {
        "choice": {"a": counted(54, 59), "b": counted(50, 59)},
        "chosen": "a",
        "test": counted(133, 139),
        "by data": {"longmemeval": counted(0, 0), "locomo": counted(133, 139)},
        "passed": True,
        "differences": {
            "open answers": {
                "longmemeval": {"multi-session": answers(1, 2, 3, 4, 0)},
                "locomo": {"temporal": answers(1000, 5, 6, 7, 1)},
            },
            "labels": {
                "only a": {"right": 8, "wrong": 9, "unclear": 1},
                "only b": {"right": 10, "wrong": 11, "unclear": 0},
            },
        },
    }
    summary, *_ = judge_tables(content).split("\n\n")
    assert summary == (
        "a agrees with the person in 95.7% of the test. At least 95% are needed, so it judges the open"
        " answers."
    )
    agreement, differ, labels = rows(judge_tables(content))
    assert agreement == [
        "| Choice | a | 54 of 59 | 91.5% | 82% to 96% | 1 | 2 | 3 |",
        "| Choice | b | 50 of 59 | 84.7% | 73% to 92% | 1 | 2 | 3 |",
        "| Test | a | 133 of 139 | 95.7% | 91% to 98% | 1 | 2 | 3 |",
        "| Test, LongMemEval | a | - | - | - | 1 | 2 | 3 |",
        "| Test, LoCoMo | a | 133 of 139 | 95.7% | 91% to 98% | 1 | 2 | 3 |",
    ]
    assert differ == [
        "| LongMemEval, multi-session | 10 | 1 | 2 | 3 | 4 | 0 |",
        "| LoCoMo, temporal | 1,019 | 1,000 | 5 | 6 | 7 | 1 |",
        "| All | 1,029 | 1,001 | 7 | 9 | 11 | 1 |",
    ]
    assert labels == ["| Only a | 18 | 8 | 9 | 1 |", "| Only b | 21 | 10 | 11 | 0 |"]
    content["passed"] = False
    assert "so no score uses a judge." in judge_tables(content)
