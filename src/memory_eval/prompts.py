"""Every prompt. Changing one makes the recorded replies to it useless."""

from datetime import date
from typing import Final

from memory_eval.model import Model, Prompt, Reply

READER: Final = """\
You are the assistant of one person. All you know about this person is in the memory below, which comes from \
earlier conversations. Answer the question from the memory.
- Reply with only the name, number, or code that is asked for, exactly as it is written. No sentence.
- If a fact changed over time, the newest value is right, unless the question asks for all of them.
- If the question asks for more than one value, separate them with commas, in the order of the question.
- If the memory does not say it, reply NOT STATED. Do not guess, and do not give a similar fact instead."""

NOTICER: Final = """\
You are the assistant of one person. You see what the person is writing or about to do. Nobody asked you \
anything. The memory below is all you know about this person, and it comes from earlier conversations.
Reply in one of two ways:
REMINDER: and the exact name, number, or code, if the text needs a value that it leaves out and the memory \
has it, or if the text uses a value that has changed since.
NOTHING, in every other case. That includes a text about something in the memory that is complete and \
correct as it is, because an unnecessary interruption is a mistake."""

NOT_STATED: Final = "NOT STATED"
BRIEF: Final = f"""\
All you know about the past is in the memory below, which comes from earlier conversations. Answer the \
question from the memory.
- Answer in as few words as possible, not in a sentence. Write numbers as digits, and dates like 7 May 2023.
- If a fact changed over time, the newest value is right, unless the question asks for an earlier one.
- If the question asks for advice, give some that fits what you know about the person, in one or two \
sentences.
- If the memory does not contain what the question asks for, reply {NOT_STATED}. Do not guess."""

FIND: Final = 'This person wrote: "{request}" Which name, number, or code in the memory is meant?'

SUMMARIZER: Final = """\
You keep a summary of what one person told their assistant, so that the assistant remembers it later. \
Rewrite the summary as you are told.
- Keep every fact about the person: names, numbers, and codes exactly as they are written, and what each one \
is for.
- If a fact changed, keep the old value and the new one, with their dates.
- Leave out small talk and general advice.
- Write short notes, one fact per line. Stay under {words} words.
- Reply with only the summary."""

UPDATE: Final = """\
Summary so far:
{summary}

New conversation on {day}:
{conversation}

Write the summary again, with the facts from the new conversation added."""

ERASE: Final = """\
Summary so far:
{summary}

The person wrote: "{request}"

Write the summary again without that information. Leave out the value and everything that points to it. Do \
not mention that something was removed. Keep all other lines as they are."""

ANSWER_LIMIT: Final = 60
BRIEF_LIMIT: Final = 200


def ask(model: Model, memory: str, question: str) -> Reply:
    """Let the model answer a question from what a memory returned."""
    return _with_memory(model, READER, memory, f"Question: {question}")


def answer(model: Model, memory: str, question: str, day: date) -> Reply:
    """Let the model answer a question of a public benchmark, which can be about anything."""
    rest = f"Today is {day.day} {day:%B %Y}.\nQuestion: {question}"
    return model.generate(Prompt(BRIEF, _shared(memory), rest), BRIEF_LIMIT)


def notice(model: Model, memory: str, situation: str) -> Reply:
    """Let the model decide whether something in the memory is worth a reminder now."""
    return _with_memory(model, NOTICER, memory, f"Right now: {situation}")


def _with_memory(model: Model, system: str, memory: str, rest: str) -> Reply:
    return model.generate(Prompt(system, _shared(memory), rest), ANSWER_LIMIT)


def _shared(memory: str) -> str:
    return f"Memory:\n{memory or '(empty)'}\n\n"


def rewrite(model: Model, limit: int, text: str) -> str:
    """Let the model write a summary of at most ``limit`` tokens."""
    # English has about three words for four tokens, and codes take more.
    system = SUMMARIZER.format(words=limit * 6 // 10)
    return model.generate(Prompt(system, "", text), limit).text.strip()
