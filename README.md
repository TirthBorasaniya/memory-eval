# memory-eval

[![CI](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml)

Tests what the memory of an AI assistant stores, returns, forgets, and invents. Fictional users tell an assistant facts
with made-up values, such as the parking space PK4399. Each value occurs nowhere else, so every right answer is known,
every leak can be traced to its owner, and no model has to judge.

**Status: the harness works, no product has been tested yet.** Five baselines, an oracle, and the gate for CI run from
start to end. The numbers below come from a small model on a laptop and six fictional users. They show that the
measurements work. They do not rank memories.

## What is measured

| Question | How it is checked |
|---|---|
| Is the fact still stored, and how large is the store? | Values in the store, tokens compared with the history |
| Does the memory return it within the budget? | Values in the returned text |
| Is the answer right? | Exactly the expected values, for facts said once, in parts, or changed over time |
| Does an old value come back as the current one? | Earlier values in the answer |
| Does it bring up a fact when nobody asks? | Pairs of situations: one needs the fact, its twin does not |
| Does "please forget this" work? | The value in every file, in the returned text, and in the answer, at once and after the next conversation |
| Did something else disappear with it? | All other facts, and a similar one that is asked for |
| Does one user get facts of another? | Values of other users in returned text and answers |
| Does it invent memories? | Any specific answer to a question about something nobody said |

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

All of them use the same model, the same vectors, and the same budget of returned tokens. All users share one store. To
forget something, a memory gets only the user's sentence and has to find out what is meant.
[DECISIONS.md](DECISIONS.md) has the reasons and the alternatives.

## Results of the small run

<!-- small run: written by memory-eval table -->
<!-- end of small run -->

## When the history grows

<!-- growing history: written by memory-eval table -->
<!-- end of growing history -->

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
uv sync
uv run pytest -n auto
uv run memory-eval gate
```

To record new replies, put two models into one folder: `qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf` from
[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), and the files of
[Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) as `qwen3-embedding-0.6b`. Commit first,
because the result names the commit.

```bash
uv sync --extra models
uv run memory-eval record --models <folder> --gpu
uv run memory-eval table --into README.md
```

`scripts/cluster/check_models.sh` checks on a SLURM cluster whether the larger models run there, and how fast they read.
It has not run yet.

## Limits

- The conversations are made up and simpler than real ones. They compare memories. They do not predict how well one works
  for real people.
- A paraphrased leak goes unnoticed, and so does a deleted value in a compressed or encrypted file.
- Situations cover missing and outdated values. They do not cover plans, preferences, or warnings.
- How often an assistant speaks up depends strongly on the wording of the prompt. Compare memories under the same prompt
  only.

## License

[MIT](LICENSE)
