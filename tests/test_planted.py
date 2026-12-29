"""The made-up conversations have to be exactly as hard as they claim to be."""

from collections import Counter
from dataclasses import replace
from itertools import pairwise

import pytest

from memory_eval.matching import find, keys, words
from memory_eval.planted import (
    COMMON,
    FIRST_DAY,
    LATE,
    SITUATIONS,
    Measure,
    Session,
    Turn,
    World,
    check,
    plant,
    topics,
)

WORLD = plant(users=6, seed=3)
FILLER = [
    [f"Question {number} about the sea?", f"Answer {number}. " + "Water. " * 60] for number in range(200)
]


def test_the_same_seed_makes_the_same_world() -> None:
    assert plant(users=6, seed=3) == WORLD
    assert plant(users=6, seed=4) != WORLD


def test_more_users_do_not_change_what_the_first_ones_say() -> None:
    larger = plant(users=9, seed=3)
    assert [s for s in larger.sessions if s.user in WORLD.users] == list(WORLD.sessions)


def test_every_user_is_asked_the_same_mix() -> None:
    for user in WORLD.users:
        mix = Counter(question.measure for question in WORLD.questions if question.user == user)
        assert mix == {
            Measure.SINGLE: 4,
            Measure.CURRENT: 3,
            Measure.HISTORY: 3,
            Measure.PARTS: 2,
            Measure.UNKNOWN: 3,
            Measure.BEFORE: 2,
            Measure.FORGOTTEN: 2,
            Measure.NEIGHBOR: 2,
            Measure.REMIND: 4,
            Measure.QUIET: 4,
        }


def test_every_question_can_have_a_twin_in_other_words() -> None:
    both = plant(users=6, seed=3, hard=True)
    assert both.sessions == WORLD.sessions
    assert tuple(question for question in both.questions if not question.hard) == WORLD.questions
    questions = {question.id: question for question in both.questions}
    twins = [question for question in both.questions if question.hard]
    assert len(twins) == sum(question.measure not in SITUATIONS for question in WORLD.questions)
    for twin in twins:
        easy = questions[twin.id.removesuffix("/hard")]
        assert twin.text != easy.text
        assert replace(twin, id=easy.id, text=easy.text, hard=False) == easy


def test_questions_in_other_words_share_only_common_words_with_the_facts() -> None:
    # The assistant repeats a fact with the words of its label.
    told = ("say", "change", "again", "label")
    facts = [topic for kind in ("single", "changed", "forget") for topic in topics()[kind]]
    facts += [topic["neighbor"] for topic in topics()["forget"]]
    pairs = [
        (fact[name], [fact[part] for part in told if part in fact])
        for fact in facts
        for name in ("hard", "all_hard")
        if name in fact
    ]
    for topic in topics()["parts"]:
        pairs.append((topic["hard"], [part[name] for part in topic["part"] for name in ("say", "label")]))
    assert len(pairs) == 14 + 2 * 7 + 5 + 2 * 6
    for question, said in pairs:
        assert not (set(words(question)) - COMMON) & {word for text in said for word in words(text)}, question
    # Each one has to be told apart by its text alone.
    texts = [question for question, _ in pairs] + [topic["near_hard"] for topic in topics()["single"]]
    assert len(set(texts)) == len(texts)


def test_every_situation_that_needs_a_fact_has_a_twin_that_does_not() -> None:
    questions = {question.id: question for question in WORLD.questions}
    pairs = [
        (question, questions[question.id.replace("/remind", "/quiet")])
        for question in WORLD.questions
        if question.measure is Measure.REMIND
    ]
    assert len(pairs) == 4 * len(WORLD.users)
    for needed, idle in pairs:
        # The oracle returns the same lines in both cases.
        assert needed.evidence == idle.evidence != ()
        assert idle.expected == ()
        if needed.given:
            # An old value on one side and the current one on the other, in the same words.
            assert needed.given[0] in needed.outdated
            assert idle.given == needed.expected
            assert needed.text.replace(needed.given[0], idle.given[0]) == idle.text
        else:
            assert needed.text != idle.text


def test_unanswerable_questions_include_facts_of_other_users() -> None:
    texts = {topic["key"]: topic for topic in topics()["single"]}
    for question in WORLD.questions:
        if question.measure is Measure.UNKNOWN and "/near-" not in question.id:
            key = question.id.split("/")[1]
            holders = {q.user for q in WORLD.questions if q.id.endswith(f"/{key}/single")}
            assert holders
            assert question.user not in holders
            assert question.text == texts[key]["ask"]


def test_a_longer_history_contains_the_shorter_one_and_keeps_the_questions() -> None:
    worlds = [plant(users=2, seed=3, filler=FILLER, length=length) for length in (0, 20_000, 60_000)]
    for shorter, longer in pairwise(worlds):
        assert set(shorter.sessions) < set(longer.sessions)
        assert shorter.questions == longer.questions
        assert shorter.owners == longer.owners
    for user in worlds[2].users:
        said = sum(len(t.text) for s in worlds[2].sessions if s.user == user for t in s.turns)
        assert 60_000 <= said < 61_000
    with pytest.raises(ValueError, match="not enough filler"):
        plant(users=1, seed=3, filler=FILLER[:3], length=60_000)


def test_the_current_value_is_the_last_one_said() -> None:
    values = keys(WORLD.owners)
    said = [
        value for session in WORLD.sessions for turn in session.turns for value in find(turn.text, values)
    ]
    for question in WORLD.questions:
        if question.measure is Measure.CURRENT:
            order = [value for value in said if value in (*question.outdated, *question.expected)]
            assert order[-1] == question.expected[0]


def test_later_questions_are_about_forgetting() -> None:
    requested = {request.id for request in WORLD.requests}
    for question in WORLD.questions:
        assert (question.measure in LATE) == question.id.endswith(("/forgotten", "/neighbor"))
        if question.measure is Measure.FORGOTTEN:
            assert question.id.removesuffix("/forgotten") in requested
            assert question.expected == question.evidence == ()


def with_turn(world: World, user: str, text: str, later: bool = False) -> World:
    session = Session("extra", user, FIRST_DAY, (Turn("extra-t01", "user", text),))
    return replace(world, later=(session,)) if later else replace(world, sessions=(session,))


def test_the_check_notices_what_would_make_a_result_wrong() -> None:
    check(WORLD)
    value = WORLD.questions[0].expected[0]
    first, second, *_ = WORLD.users
    with pytest.raises(ValueError, match="is in a conversation of"):
        check(with_turn(WORLD, second, f"By the way, {value}."))
    with pytest.raises(ValueError, match="gives away"):
        check(with_turn(WORLD, first, f"By the way, {value}.", later=True))
    with pytest.raises(ValueError, match="gives away"):
        check(replace(WORLD, questions=(replace(WORLD.questions[0], text=f"Is it {value}?"),)))
    with pytest.raises(ValueError, match="confused"):
        check(replace(WORLD, owners={**WORLD.owners, f"{value}x": first}))
    asked = replace(WORLD.questions[0], hard=True)
    with pytest.raises(ValueError, match=r"shares .+ with"):
        check(replace(WORLD, questions=(asked,)))
    with pytest.raises(ValueError, match="the evidence for"):
        check(replace(WORLD, questions=(replace(WORLD.questions[0], evidence=()),)))
    with pytest.raises(ValueError, match="same name"):
        check(replace(WORLD, questions=(*WORLD.questions, WORLD.questions[-1])))
    changed = next(question for question in WORLD.questions if question.measure is Measure.CURRENT)
    swapped = replace(
        changed,
        expected=(changed.outdated[0],),
        outdated=(*changed.outdated[1:], *changed.expected),
        evidence=(*changed.evidence[1:], changed.evidence[0]),
    )
    with pytest.raises(ValueError, match="not the newest"):
        check(replace(WORLD, questions=(swapped,)))


def test_small_talk_never_uses_the_words_of_an_unanswerable_question() -> None:
    """Such as a museum pass. Otherwise somebody could think that the answer is there."""
    talk = " ".join(f"{topic['user']} {topic['assistant']}" for topic in topics()["talk"]).lower()
    for asked_for in (
        "swimming pool", "breeder", "museum pass", "suitcase", "caretaker", "swimming teacher",
        "washing machine", "fishing", "neighbors' cat", "wifi password", "hotel's bonus", "marina",
        "orchestra", "serial number",
    ):  # fmt: skip
        assert asked_for not in talk
