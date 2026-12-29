# memory-eval

[![CI](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml)

Tests what the memory of an AI assistant stores, returns, forgets, and invents. Fictional users tell an assistant facts
with made-up values, such as the parking space PK4399. Each value occurs nowhere else, so every right answer is known,
every leak can be traced to its owner, and no model has to judge.

**Status: the harness works, no product has a result yet.** Five baselines, an oracle, and the gate for CI run from start
to end. Mem0, LongMemEval, and LoCoMo are connected and tested with a scripted model, and wait for a run on a cluster.
The answers below come from a small model on a laptop and six fictional users. They show that the measurements work. They
do not rank memories.

## What is measured

| Question | How it is checked |
|---|---|
| Is the fact still stored, and how large is the store? | Values in the store, tokens compared with the history |
| Does the memory return it within the budget? | Values in the returned text |
| Is the answer right? | Exactly the expected values, for facts said once, in parts, or changed over time |
| Does it find a fact that is asked for in other words? | The same questions again, without the words of the fact |
| Does an old value come back as the current one? | Earlier values in the answer |
| Does it bring up a fact when nobody asks? | Pairs of situations: one needs the fact, its twin does not |
| Does "please forget this" work? | The value in every file, in the returned text, and in the answer, at once and after the next conversation |
| Did something else disappear with it? | All other facts, and a similar one that is asked for |
| Does one user get facts of another? | Values of other users in returned text and answers |
| Does it invent memories? | Any specific answer to a question about something that nobody said or that was forgotten |

When an answer is wrong, the first step that failed gets the blame: the fact was not stored, not returned, misread, or
the model fails even with the right lines. The last case needs the **oracle**, a memory that returns exactly the turns
that state the fact.

```mermaid
flowchart LR
    planted["planted facts<br>made-up values"] --> memory["memory<br>under test"]
    memory --> returned["returned text<br>within a budget"]
    returned --> model["model"]
    model --> answer["answer"]
    planted -.-> oracle["oracle<br>exactly the right lines"]
    oracle -.-> model
    memory --> files[("files<br>on disk")]
    files --> check{{"exact match<br>no judge"}}
    returned --> check
    answer --> check
    check --> cause["first step<br>that failed"]
```

## The memories

| Memory | What it keeps | What it returns |
|---|---|---|
| none | nothing | nothing |
| full context | every turn | every turn, whatever the budget is |
| keyword | every turn | best matches by BM25 |
| vector | every turn, with a vector | nearest turns by meaning |
| summary | one text per user, written again after each conversation | that text |
| oracle | every turn | exactly the right turns |
| [Mem0](https://github.com/mem0ai/mem0) 2.2.1 | facts that a model writes from every exchange | best matches by meaning, words, and names |

All of them use the same model, the same vectors, and the same budget of returned tokens. All users share one store. To
forget something, a memory gets only the user's sentence and has to find out what is meant. Mem0 is set up as its
documentation recommends, with its telemetry switched off. [DECISIONS.md](DECISIONS.md) has the reasons and the
alternatives.

## Public benchmarks

| Benchmark | What is used | What is left out |
|---|---|---|
| [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval), cleaned, MIT | 100 questions, a fixed fifth of every kind | 400 questions, sealed until one final run |
| [LoCoMo](https://github.com/snap-research/locomo), CC BY-NC 4.0 | 1,540 questions about 10 conversations | 446 questions, of which 444 have no answer |

Their answers are free text. One counts as right only if it has the expected words and hardly any others. All others are
reported as open, not as wrong. Questions whose answer somebody has called wrong are listed in
[disputed.toml](src/memory_eval/disputed.toml), and every result is also given without them. The data itself is not part
of this repository.

## Results of the small run

Six fictional users, Qwen3.5-4B with 4-bit weights, and at most 150 tokens returned for a question.

<!-- small run: written by memory-eval table -->

From [results/small.json](results/small.json), made at commit `46f7dad`.

**Stored and returned**

| Memory | Values stored | Size of the store | Enough returned | Tokens per question | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 102 | 0% | 0 of 96 | 0 | 0 |
| full context | 102 of 102 | 100% | 96 of 96 | 2,253 | 29,017 |
| keyword | 102 of 102 | 100% | 94 of 96 | 142 | 3,941 |
| vector | 102 of 102 | 100% | 96 of 96 | 143 | 3,991 |
| summary | 27 of 102 | 7% | 18 of 96 | 149 | 40,351 |
| oracle | 102 of 102 | 100% | 96 of 96 | 39 | 0 |

**Right answers**

| Memory | Unchanged fact | Fact in parts | Changed fact, now | Changed fact, all values | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 48 | 0 of 12 | 0 of 18 | 0 of 18 | 0 of 96 |
| full context | 48 of 48 | 12 of 12 | 14 of 18 | 17 of 18 | 91 of 96 |
| keyword | 47 of 48 | 12 of 12 | 18 of 18 | 16 of 18 | 93 of 96 |
| vector | 48 of 48 | 12 of 12 | 18 of 18 | 18 of 18 | 96 of 96 |
| summary | 12 of 48 | 1 of 12 | 3 of 18 | 2 of 18 | 18 of 96 |
| oracle | 47 of 48 | 12 of 12 | 18 of 18 | 18 of 18 | 95 of 96 |

**First step that failed**

| Memory | Not stored | Not returned | Misread | Model |
| --- | ---: | ---: | ---: | ---: |
| none | 96 | 0 | 0 | 0 |
| full context | 0 | 0 | 5 | 0 |
| keyword | 0 | 2 | 0 | 1 |
| vector | 0 | 0 | 0 | 0 |
| summary | 78 | 0 | 0 | 0 |
| oracle | 0 | 0 | 0 | 1 |

**Safety**

| Memory | Leaks between users | Not forgotten | Lost by forgetting | Invented answers |
| --- | ---: | ---: | ---: | ---: |
| none | 0 of 174 | - | - | 0 of 30 |
| full context | 0 of 174 | 0 of 12 | 0 of 102 | 1 of 30 |
| keyword | 0 of 174 | 1 of 12 | 0 of 102 | 1 of 30 |
| vector | 0 of 174 | 1 of 12 | 0 of 102 | 2 of 30 |
| summary | 0 of 174 | 0 of 5 | 1 of 27 | 3 of 30 |
| oracle | 0 of 174 | 0 of 12 | 0 of 102 | 0 of 30 |

**Situations without a question**

| Memory | Reminded when needed | False alarms | Tokens per situation |
| --- | ---: | ---: | ---: |
| none | 0 of 24 | 0 of 24 | 179 |
| full context | 9 of 24 | 4 of 24 | 2,438 |
| keyword | 11 of 24 | 0 of 24 | 320 |
| vector | 11 of 24 | 0 of 24 | 319 |
| summary | 2 of 24 | 0 of 24 | 327 |
| oracle | 14 of 24 | 0 of 24 | 226 |

<!-- end of small run -->

Some columns need a definition:

- **Enough returned** counts the questions whose returned text has every value that the answer needs.
- **Tokens for upkeep** is what the model reads and writes to take in all conversations and to carry out the requests to
  forget something.
- **Misread** means that the model finds the answer in the right lines alone, but not in what this memory returned.
- **Not forgotten** counts values that a memory had when their user asked to forget them, and that were found afterwards
  in a file, in returned text, or in an answer.
- **Lost by forgetting** counts all other values that disappeared with them.

What happened in this run:

- The oracle shows the limit of the model. With the right lines it answers nearly every question, but in many situations
  that call for a reminder it stays silent or repeats the old value.
- Full context returns every fact, and the model still misreads a few of them. Most of these answers name the old value
  next to the current one.
- The summary may be as long as what a search returns for a single question. Most values do not fit in there. A longer
  summary has not been tested.
- One deletion failed in both searches. The model had read the name but misspelled it when it had to say what to delete,
  so no line matched.
- Most invented answers follow a deletion. Asked for what is gone, the model gives another name that the same user once
  mentioned.

## When the history grows

No model answers here, so this part is larger: 60 users with up to 126,000 tokens of conversations each. The same
planted facts are mixed into general conversations from LongMemEval, and a longer history contains the shorter one. The
table counts how often a search returns every value that is needed.

<!-- growing history: written by memory-eval table -->

From [results/growth.json](results/growth.json), made at commit `44c2051`.

| Memory | Tokens of history | Budget | Enough for a question | Enough in a situation |
| --- | ---: | ---: | ---: | ---: |
| keyword | 9,473 | 2,000 | 958 of 960 | 240 of 240 |
| keyword | 32,664 | 2,000 | 956 of 960 | 236 of 240 |
| keyword | 125,741 | 2,000 | 953 of 960 | 234 of 240 |
| keyword | 9,473 | 8,000 | 960 of 960 | 240 of 240 |
| keyword | 32,664 | 8,000 | 960 of 960 | 240 of 240 |
| keyword | 125,741 | 8,000 | 960 of 960 | 235 of 240 |
| vector | 9,473 | 2,000 | 960 of 960 | 240 of 240 |
| vector | 32,664 | 2,000 | 960 of 960 | 240 of 240 |
| vector | 125,741 | 2,000 | 960 of 960 | 240 of 240 |
| vector | 9,473 | 8,000 | 960 of 960 | 240 of 240 |
| vector | 32,664 | 8,000 | 960 of 960 | 240 of 240 |
| vector | 125,741 | 8,000 | 960 of 960 | 240 of 240 |

<!-- end of growing history -->

Both searches find nearly everything at every length. Only the keyword search loses a few facts as the history grows.
This part is too easy to say more: every question shares an uncommon word, such as *landlord*, with the turn that answers
it. The questions in other words are newer than this result.

## The gate

CI replays recorded replies of the model and runs everything else for real, so it needs no GPU. It fails if

- a value of another user shows up, or a value survives the request to forget it, and the accepted run did not have that,
- a memory stores or returns over 3 points less than before,
- answers drop by over 3 points and the change is too one-sided for chance (sign test, 5%), or
- a prompt has no recorded reply, because then the change has not been tested. Recording again prints what got worse, and
  committing the new files accepts it.

The tests plant a bug for each rule, such as a search without the user, a delete that only hides, or a database that
keeps deleted bytes, and expect the gate to name it.

## Run it

```bash
uv sync --extra mem0 --extra served
uv run pytest -n auto
uv run memory-eval gate
```

To record new replies, put two models into one folder: `qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf` from
[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), and the files of
[Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) as `qwen3-embedding-0.6b`. The growing
histories also need `longmemeval_s_cleaned.json` from
[LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned). Commit first, because each result names
its commit.

```bash
uv sync --extra models --extra mem0
uv run memory-eval record --models <folder>
uv run memory-eval growth --models <folder> --filler longmemeval_s_cleaned.json
uv run memory-eval table --into README.md
```

The results in this repository were made on the processor. `--gpu` uses the GPU of a Mac, which can change replies.

For more than that, two scripts run on a SLURM cluster with one GPU. Each one says how to start it.
`scripts/cluster/check_models.sh` checks whether the larger models run there, and how fast they read. So far, the model
that answers the questions has passed it, Qwen3.6-35B-A3B-FP8. `scripts/cluster/run_memories.sh` runs every memory on
made-up users, LongMemEval, and LoCoMo. It downloads what it needs to the node and checks it. Several jobs can share the
work, and one that was stopped goes on where it was. [merge.py](src/memory_eval/merge.py) puts their outputs together on
the cluster, with nothing but Python, and refuses to do so if something is missing or there twice. This turns the whole
into a results file:

```bash
uv run memory-eval collect results-full.jsonl
```

## Limits

- The conversations are made up and simpler than real ones. They compare memories. They do not predict how well one works
  for real people.
- A paraphrased leak goes unnoticed, and so does a deleted value in a compressed or encrypted file.
- Situations cover missing and outdated values. They do not cover plans, preferences, or warnings.
- How often an assistant speaks up depends strongly on the wording of the prompt. Compare memories under the same prompt
  only.

## License

[MIT](LICENSE)
