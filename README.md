# memory-eval

[![CI](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml)

An independent test of memory systems for AI assistants: what they store, return, forget, and invent.

**[Explore the failures](https://tirthborasaniya.github.io/memory-eval/)** in the browser: wrong answers about made-up
users, each with the history, what was stored, what was returned, and the step that failed.

**With the same model and the same number of returned tokens, [Mem0](https://github.com/mem0ai/mem0) 2.2.1 got about as
many answers right as a plain vector search in 9 of 11 comparisons, and fell behind in two, where the questions used
other words than the conversations and little text could be returned.**

In each comparison, both memories take in the same conversations. Then a model answers questions about them, with
nothing but the text that the memory returns for each one. The table shows the share of right answers.

<!-- main table: written by memory-eval table -->

From [results/small.json](results/small.json), made at commit `b0340b0`, and [results/campaign.json](results/campaign.json), made at commit `526a44f` and counted at `83686ec`.

| Questions | Tokens of history | Tokens returned | Vector search | Mem0 | Difference in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Made-up facts, small model | 2,260 | 150 | 84% | 67% | **-17.7 (-32.3 to -3.1)** |
| Made-up facts, large model | 9,732 | 2,000 | 88% | 91% | +2.5 (-1.6 to +6.6) |
| Made-up facts, large model | 9,732 | 8,000 | 90% | 92% | +1.9 (-0.2 to +3.9) |
| Made-up facts, large model | 33,090 | 2,000 | 89% | 86% | -2.7 (-6.4 to +0.9) |
| Made-up facts, large model | 33,090 | 8,000 | 89% | 87% | -1.2 (-5.7 to +3.1) |
| Made-up facts, large model | 126,418 | 2,000 | 88% | 49% | **-39.6 (-45.6 to -33.5)** |
| Made-up facts, large model | 126,418 | 8,000 | 88% | 88% | -0.6 (-4.0 to +2.8) |
| LongMemEval | 112,769 | 2,000 | 40% | 42% | +2.1 (-3.9 to +8.2) |
| LongMemEval | 112,769 | 8,000 | 43% | 41% | -2.1 (-8.9 to +4.6) |
| LoCoMo | 27,658 | 2,000 | 31% | 33% | +1.8 (-0.8 to +4.4) |
| LoCoMo | 27,658 | 8,000 | 35% | 34% | -0.8 (-3.8 to +2.1) |

<!-- end of main table -->

- **Made-up facts** have values that occur nowhere else, such as the parking space PK4399. So every right answer is
  known, and no model has to judge. The small model is Qwen3.5-4B on a laptop, the large one Qwen3.6-35B-A3B on a
  cluster.
- **The questions about them use other words than the conversations.** Asked in the same words, both memories get at
  least 478 of 480 right in every setting of the large model, and 96 of 96 with the small one.
- **LongMemEval and LoCoMo** are public benchmarks, used with the large model. Their answers are free text, and only
  those count that are right for certain. So these shares are lower bounds.
- **Difference** is Mem0 minus vector search, with a 95% interval. It is bold if the interval does not include zero.

[RESULTS.md](RESULTS.md) has everything else: all tables, five more memories, and what happened in each run.

## Limits

- **One product, set up in one way.** Mem0 is the only product so far, with the settings that its documentation
  recommends. Another model, other prompts, or other settings can give another picture. The small model also writes what
  Mem0 stores, although the instructions of Mem0 are made for large ones.
- **The made-up conversations are simpler than real ones.** They compare memories. They do not predict how well one
  works for real people.
- **Many answers to the public benchmarks are still open**, 39% to 56% for these two memories, because they may be right
  in other words. A difference among them would not show. Two models were tested as judges for them. The better one
  agreed with a person in 130 of 139 answers, which is 93.5%, and at least 95% had been required. So [no score uses a
  judge](RESULTS.md#can-a-model-judge-the-open-answers).
- **The settings are not independent.** All six with made-up facts and the large model have the same users, facts, and
  questions.
- **Small differences go unnoticed.** With the large model, one has to be about 2 to 7 points to stand out from chance.
- **400 of the 500 questions of LongMemEval are not used yet.** They stay sealed for one final run.

## What else came out

- **Upkeep.** For each token of conversation, the model reads and writes 22 to 151 tokens to keep Mem0 up to date, 2.5
  to 12.6 for a running summary, and at most 1.7 for vector search.
- **Deletion.** What a user asks to forget stays in the files of Mem0 every time. But with the large model, it comes
  back less often than from vector search: 0 to 3 of 60 values against 5 to 28. The model has to name a value before it
  can be deleted, and it finds it more often in the short facts of Mem0 than in raw conversations.
- **Leaks.** No memory gave a value of one user to another, with three to six users in a store.
- **Reading everything.** The large model overlooks more the longer the text is. With all 126,000 tokens of a history,
  it gets 59% of the made-up facts right in other words, and 88% with the 2,000 tokens that vector search picks from
  them.

## How it works

Fictional users tell an assistant facts with made-up values. Each value occurs nowhere else, so a leak can be traced to
its owner, and every check is an exact comparison:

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

All of them use the same model, the same vectors, and the same budget of returned tokens. Users share a store. To forget
something, a memory gets only the user's sentence and has to find out what is meant. Mem0 is set up as its documentation
recommends, with its telemetry switched off. [DECISIONS.md](DECISIONS.md) has the reasons and the alternatives.

## Public benchmarks

| Benchmark | What is used | What is left out |
|---|---|---|
| [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval), cleaned, MIT | 100 questions, a fixed fifth of every kind | 400 questions, sealed until one final run |
| [LoCoMo](https://github.com/snap-research/locomo), CC BY-NC 4.0 | 1,540 questions about 10 conversations | 446 questions, of which 444 have no answer |

An answer counts as right only if it has the expected words and hardly any others, or the expected number if the
question is "how many". Another number is wrong, and everything else is reported as open. Questions whose answer
somebody has called wrong are listed in [disputed.toml](src/memory_eval/disputed.toml), and every result is also given
without them. The data itself is not part of this repository.

## The gate

CI replays the recorded replies of the model to the baselines and the oracle, and runs everything else for real, so it
needs no GPU. It fails if

- a value of another user shows up, or a value survives the request to forget it, and the accepted run did not have
  that,
- a memory stores or returns over 3 points less than before,
- answers drop by over 3 points and the change is too one-sided for chance (sign test, 5%), or
- a prompt has no recorded reply, because then the change has not been tested. Recording again prints what got worse,
  and committing the new files accepts it.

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
uv run memory-eval table --into README.md RESULTS.md
```

The results in this repository were made on the processor. `--gpu` uses the GPU of a Mac, which can change replies.

For more than that, three scripts run on a SLURM cluster with one GPU. Each one says how to start it.
`scripts/cluster/check_models.sh` checks whether the larger models run there, and how fast they read. So far, the model
that answers the questions has passed it, Qwen3.6-35B-A3B-FP8. `scripts/cluster/run_memories.sh` runs every memory on
made-up users, LongMemEval, and LoCoMo. It downloads what it needs to the node and checks it. Several jobs can share the
work, and one that was stopped goes on where it was. [merge.py](src/memory_eval/merge.py) puts their outputs together on
the cluster, with nothing but Python, and refuses to do so if something is missing or there twice. This turns the whole
into a results file. It needs both benchmarks, because it compares their answers again:

```bash
uv run memory-eval collect results-full.jsonl --longmemeval longmemeval_s_cleaned.json --locomo locomo10.json
```

A judge for the open public answers is tested in three steps. The first command opens a local page, on which a person
labels 200 of them. `scripts/cluster/run_judge.sh` lets two models judge all of them. The second command chooses one of
the two with the first 60 labels, and tests it with the other 140:

```bash
uv run memory-eval label results-full.jsonl --longmemeval longmemeval_s_cleaned.json --locomo locomo10.json
uv run memory-eval judge results-full.jsonl judged-*.jsonl --longmemeval longmemeval_s_cleaned.json --locomo locomo10.json
```

The page with the failures is the folder [docs](docs). This command collects its cases from both runs. It repeats the
searches of the large one, which takes the same embedding model. It also replays the small one, and the replies to Mem0
for that are only there after `record`:

```bash
uv run memory-eval failures results-full.jsonl --longmemeval longmemeval_s_cleaned.json --models <folder>
python3 -m http.server --directory docs
```

## License

[MIT](LICENSE)
