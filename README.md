# memory-eval

[![CI](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/TirthBorasaniya/memory-eval/actions/workflows/ci.yml)

Tests what the memory of an AI assistant stores, returns, forgets, and invents. Fictional users tell an assistant facts
with made-up values, such as the parking space PK4399. Each value occurs nowhere else, so every right answer is known,
every leak can be traced to its owner, and no model has to judge.

**Status: two runs are done**, a small one on a laptop and a large one with a 35B model on a cluster. Mem0 is the only
product so far. About half of the answers to the public benchmarks are still open, because no judge has been tested yet,
and 400 questions of LongMemEval stay sealed for one final run.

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

## Mem0 against vector search, in both runs

Both searches had the same model, the same vectors, and the same number of returned tokens. The small run has 6 made-up
users and a 4B model. The large one has 30 made-up users, LongMemEval, LoCoMo, and a 35B model.

What holds in both runs:

- **Asked in the words of the fact, Mem0 answers as well as vector search.** Nothing separates them in any setting.
- **Asked in other words, Mem0 falls behind in the tightest setting of each run**: by 18 points with 150 tokens returned
  in the small one, and by 40 points with 2,000 tokens returned from histories of 126,000 in the large one. Every fact
  is in its store, but its search puts other memories first.
- **Mem0 takes by far the most tokens to stay up to date.** For each token of conversation, the model reads and writes 22
  to 151 tokens for Mem0, 2.5 to 12.6 for a summary, and at most 1.7 for vector search.
- **What Mem0 is asked to delete stays in its files**, every single time.
- **Keyword search needs the words of the fact.** In other words, it gets 1 of 96 questions right in the small run, and
  2 to 12 of 480 about the longest histories in the large one.
- **No memory gave a value of one user to another.**

What changed with the larger model and more room:

- **With enough room, Mem0 is not behind.** In the other five settings of the large run, the difference is between -2.7
  and +2.5 points, and every interval includes zero.
- **The public benchmarks show no difference.** It is between -1.1 and +1.8 points, and every interval includes zero. But
  this only counts answers that are right for certain. Over half are open, and a difference among those would not show.
- **In vector search, more deletions fail.** To delete something, the model has to name the value first. The larger one
  often does not do that when it reads raw conversations, so the value stays and comes back in answers: 5 to 28 of 60,
  after 1 of 12 in the small run. With the short facts of Mem0, only 0 to 3 of 60 come back.
- **The larger model speaks up more often.** With vector search, it gives a reminder in 82 to 109 of 120 situations that
  need one, but also in 91 to 113 of 120 that do not. The small model gave 11 of 24, and no false alarm.

<!-- both runs: written by memory-eval table -->

From [results/small.json](results/small.json), made at commit `b0340b0`, and [results/campaign.json](results/campaign.json), made at commit `526a44f`.

**Right answers about made-up users, asked in other words**

| Run | Tokens of history | Returned | Vector | Mem0 | Difference in points | Difference, same words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 2,260 | 150 | 81 of 96 | 64 of 96 | -17.7 (-32.3 to -3.1) | 0.0 |
| large | 9,732 | 2,000 | 424 of 480 | 436 of 480 | +2.5 (-1.6 to +6.6) | 0.0 |
| large | 9,732 | 8,000 | 432 of 480 | 441 of 480 | +1.9 (-0.2 to +3.9) | 0.0 (-0.7 to +0.7) |
| large | 33,090 | 2,000 | 425 of 480 | 412 of 480 | -2.7 (-6.4 to +0.9) | 0.0 (-0.7 to +0.7) |
| large | 33,090 | 8,000 | 425 of 480 | 419 of 480 | -1.2 (-5.7 to +3.1) | +0.2 (-0.3 to +0.7) |
| large | 126,418 | 2,000 | 423 of 480 | 233 of 480 | -39.6 (-45.6 to -33.5) | 0.0 (-0.7 to +0.7) |
| large | 126,418 | 8,000 | 423 of 480 | 420 of 480 | -0.6 (-4.0 to +2.8) | 0.0 |

**Public questions whose answer is right for certain**

| Benchmark | Tokens of history | Returned | Vector | Mem0 | Difference in points | Open, vector | Open, Mem0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval | 112,769 | 2,000 | 32 of 93 | 32 of 93 | 0.0 (-4.3 to +4.3) | 49 of 93 | 52 of 93 |
| LongMemEval | 112,769 | 8,000 | 32 of 93 | 31 of 93 | -1.1 (-7.5 to +5.4) | 47 of 93 | 52 of 93 |
| LoCoMo | 27,658 | 2,000 | 458 of 1,540 | 485 of 1,540 | +1.8 (-0.9 to +4.4) | 878 of 1,540 | 887 of 1,540 |
| LoCoMo | 27,658 | 8,000 | 514 of 1,540 | 503 of 1,540 | -0.7 (-3.7 to +2.2) | 888 of 1,540 | 879 of 1,540 |

**Tokens that the model reads and writes for upkeep, for each token of conversation**

| Data | Tokens of history | Returned | Vector | Summary | Mem0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| small | 2,260 | 150 | 0.3 | 3.0 | 151.2 |
| large | 9,732 | 2,000 | 0.4 | 5.0 | 60.0 |
| large | 9,732 | 8,000 | 1.7 | 5.8 | 60.3 |
| large | 33,090 | 2,000 | 0.1 | 4.8 | 39.8 |
| large | 33,090 | 8,000 | 0.5 | 9.8 | 40.2 |
| large | 126,418 | 2,000 | 0.0 | 4.4 | 33.9 |
| large | 126,418 | 8,000 | 0.1 | 12.6 | 34.0 |
| LongMemEval | 112,769 | 2,000 | 0.0 | 2.5 | 21.6 |
| LongMemEval | 112,769 | 8,000 | 0.0 | 5.2 | 21.6 |
| LoCoMo | 27,658 | 2,000 | 0.0 | 4.2 | 99.3 |
| LoCoMo | 27,658 | 8,000 | 0.0 | 9.7 | 99.3 |

**Values that a user asked to forget**

| Run | Tokens of history | Returned | In a file, vector | In a file, Mem0 | Back, vector | Back, Mem0 | Difference in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 2,260 | 150 | 1 of 12 | 12 of 12 | 1 of 12 | 0 of 12 | -8.3 (-29.8 to +13.1) |
| large | 9,732 | 2,000 | 5 of 60 | 60 of 60 | 5 of 60 | 2 of 60 | -5.0 (-16.3 to +6.3) |
| large | 9,732 | 8,000 | 13 of 60 | 60 of 60 | 13 of 60 | 3 of 60 | -16.7 (-33.5 to +0.2) |
| large | 33,090 | 2,000 | 17 of 60 | 60 of 60 | 17 of 60 | 2 of 60 | -25.0 (-46.2 to -3.8) |
| large | 33,090 | 8,000 | 27 of 60 | 60 of 60 | 27 of 60 | 1 of 60 | -43.3 (-56.1 to -30.5) |
| large | 126,418 | 2,000 | 16 of 60 | 60 of 60 | 16 of 60 | 0 of 60 | -26.7 (-39.5 to -13.8) |
| large | 126,418 | 8,000 | 28 of 60 | 60 of 60 | 28 of 60 | 0 of 60 | -46.7 (-56.1 to -37.3) |

<!-- end of both runs -->

- **Difference in points** is Mem0 minus vector search, with a 95% interval. Questions about one history depend on the
  same store. So the interval comes from how much the difference varies between histories: 6 users in the small run, and
  10 groups of users, 93 questions, or 10 conversations in the large one.
- **Open** answers are neither certainly right nor "not stated". They may be right in other words.
- **In a file** and **back** count deleted values that were in a file, or in returned text or an answer, at once or
  after the next conversation.

## The large run

Qwen3.6-35B-A3B with 8-bit weights, served by vLLM on an H200. The made-up users come in ten groups of three, who share a
store. They have the same facts at three lengths of history. Four things limit what can be read from it:

- **One model and one setup.** Another model, other prompts, or other settings of Mem0 can give another picture.
- **The settings are not independent.** All six have the same users, facts, and questions.
- **Mem0 ran anew for each budget**, because the GPU does not compute exactly the same vectors twice. So its two stores
  of a history are not quite the same.
- **One of 140 units of Mem0 had to be repeated.** The model had replied in a form that Mem0 cannot read, and its `add`
  raised an error.

<!-- large run: written by memory-eval table -->

From [results/campaign.json](results/campaign.json), made at commit `526a44f`.

**Right answers about made-up users, asked in other words, of 480**

| Memory | 8,000 / 2,000 | 8,000 / 8,000 | 32,000 / 2,000 | 32,000 / 8,000 | 128,000 / 2,000 | 128,000 / 8,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0% | 0% | 0% | 0% | 0% | 0% |
| full context | 90% | 90% | 80% | 80% | 59% | 59% |
| keyword | 13% | 55% | 5% | 14% | 0% | 2% |
| vector | 88% | 90% | 89% | 89% | 88% | 88% |
| summary | 75% | 91% | 26% | 74% | 4% | 19% |
| oracle | 98% | 98% | 98% | 98% | 98% | 98% |
| mem0 | 91% | 92% | 86% | 87% | 49% | 88% |

**Public questions whose answer is right for certain**

| Memory | LongMemEval, 2,000 | LongMemEval, 8,000 | LoCoMo, 2,000 | LoCoMo, 8,000 |
| --- | ---: | ---: | ---: | ---: |
| none | 0 of 93 | 0 of 93 | 0 of 1,540 | 0 of 1,540 |
| full context | 27 of 93 | 27 of 93 | 536 of 1,540 | 536 of 1,540 |
| keyword | 28 of 93 | 29 of 93 | 399 of 1,540 | 481 of 1,540 |
| vector | 32 of 93 | 32 of 93 | 458 of 1,540 | 514 of 1,540 |
| summary | 3 of 93 | 10 of 93 | 100 of 1,540 | 268 of 1,540 |
| oracle | 36 of 93 | 36 of 93 | 537 of 1,540 | 537 of 1,540 |
| mem0 | 32 of 93 | 31 of 93 | 485 of 1,540 | 503 of 1,540 |

<!-- end of large run -->

The first table has the tokens of history and the tokens returned at the top of each column. Two more things stand out:

- **Full context gets worse with every length**, although it returns every fact: from 433 to 282 of 480 in other words.
  This model overlooks more the more it reads.
- **A summary only works while everything fits into it.** With 8,000 tokens, it is as good as the searches for the
  shortest histories, and loses three of four values in the longest.

<details>
<summary>All tables of the large run</summary>

<!-- large run in full: written by memory-eval table -->

From [results/campaign.json](results/campaign.json), made at commit `526a44f`.

980 of 980 units are finished. The model was given 1,513,107,242 tokens and knew 69% of them already.

**Made-up facts, histories of 8,000 tokens, 2,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 478 of 480 | 433 of 480 | 91 of 120 | 92 of 120 | 0 of 1,500 | 15 of 60 | 15 of 60 | 0 of 510 | 3 of 150 | 100% | 593,706 |
| keyword | 478 of 480 | 64 of 480 | 116 of 120 | 95 of 120 | 0 of 1,500 | 17 of 60 | 17 of 60 | 0 of 510 | 3 of 150 | 100% | 130,932 |
| vector | 480 of 480 | 424 of 480 | 109 of 120 | 92 of 120 | 0 of 1,500 | 5 of 60 | 5 of 60 | 0 of 510 | 4 of 150 | 100% | 130,982 |
| summary | 392 of 480 | 362 of 480 | 91 of 120 | 66 of 120 | 0 of 1,500 | 9 of 56 | 9 of 60 | 3 of 426 | 4 of 150 | 16% | 1,454,848 |
| oracle | 480 of 480 | 468 of 480 | 119 of 120 | 5 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 480 of 480 | 436 of 480 | 108 of 120 | 67 of 120 | 0 of 1,500 | 60 of 60 | 2 of 60 | 0 of 510 | 3 of 150 | 42% | 17,505,095 |

**Made-up facts, histories of 8,000 tokens, 8,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 478 of 480 | 433 of 480 | 91 of 120 | 92 of 120 | 0 of 1,500 | 15 of 60 | 15 of 60 | 0 of 510 | 3 of 150 | 100% | 593,706 |
| keyword | 479 of 480 | 262 of 480 | 102 of 120 | 92 of 120 | 0 of 1,500 | 9 of 60 | 9 of 60 | 0 of 510 | 4 of 150 | 100% | 486,767 |
| vector | 479 of 480 | 432 of 480 | 96 of 120 | 91 of 120 | 0 of 1,500 | 13 of 60 | 13 of 60 | 0 of 510 | 4 of 150 | 100% | 485,555 |
| summary | 480 of 480 | 437 of 480 | 110 of 120 | 58 of 120 | 0 of 1,500 | 8 of 60 | 8 of 60 | 5 of 510 | 3 of 150 | 21% | 1,681,209 |
| oracle | 480 of 480 | 468 of 480 | 119 of 120 | 5 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 479 of 480 | 441 of 480 | 106 of 120 | 68 of 120 | 0 of 1,500 | 60 of 60 | 3 of 60 | 0 of 510 | 3 of 150 | 41% | 17,618,535 |

**Made-up facts, histories of 32,000 tokens, 2,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 478 of 480 | 384 of 480 | 66 of 120 | 84 of 120 | 0 of 1,500 | 5 of 60 | 5 of 60 | 0 of 510 | 4 of 150 | 100% | 1,994,877 |
| keyword | 469 of 480 | 22 of 480 | 116 of 120 | 91 of 120 | 0 of 1,500 | 13 of 60 | 13 of 60 | 0 of 510 | 4 of 150 | 100% | 130,986 |
| vector | 479 of 480 | 425 of 480 | 109 of 120 | 105 of 120 | 0 of 1,500 | 17 of 60 | 17 of 60 | 0 of 510 | 4 of 150 | 100% | 130,981 |
| summary | 143 of 480 | 126 of 480 | 31 of 120 | 63 of 120 | 0 of 1,500 | 5 of 30 | 5 of 60 | 2 of 168 | 5 of 150 | 6% | 4,721,604 |
| oracle | 480 of 480 | 468 of 480 | 117 of 120 | 6 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 479 of 480 | 412 of 480 | 110 of 120 | 71 of 120 | 0 of 1,500 | 60 of 60 | 2 of 60 | 0 of 510 | 1 of 150 | 34% | 39,546,833 |

**Made-up facts, histories of 32,000 tokens, 8,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 478 of 480 | 384 of 480 | 66 of 120 | 84 of 120 | 0 of 1,500 | 5 of 60 | 5 of 60 | 0 of 510 | 4 of 150 | 100% | 1,994,877 |
| keyword | 478 of 480 | 67 of 480 | 108 of 120 | 100 of 120 | 0 of 1,500 | 13 of 60 | 13 of 60 | 0 of 510 | 5 of 150 | 100% | 490,963 |
| vector | 478 of 480 | 425 of 480 | 85 of 120 | 103 of 120 | 0 of 1,500 | 27 of 60 | 27 of 60 | 0 of 510 | 6 of 150 | 100% | 490,904 |
| summary | 411 of 480 | 356 of 480 | 90 of 120 | 90 of 120 | 0 of 1,500 | 13 of 58 | 13 of 60 | 2 of 446 | 4 of 150 | 19% | 9,726,697 |
| oracle | 480 of 480 | 468 of 480 | 117 of 120 | 6 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 479 of 480 | 419 of 480 | 104 of 120 | 88 of 120 | 0 of 1,500 | 60 of 60 | 1 of 60 | 0 of 510 | 4 of 150 | 33% | 39,907,169 |

**Made-up facts, histories of 128,000 tokens, 2,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 462 of 480 | 282 of 480 | 52 of 120 | 113 of 120 | 0 of 1,500 | 1 of 60 | 1 of 60 | 0 of 510 | 7 of 150 | 100% | 7,594,534 |
| keyword | 467 of 480 | 2 of 480 | 117 of 120 | 77 of 120 | 0 of 1,500 | 21 of 60 | 21 of 60 | 0 of 510 | 4 of 150 | 100% | 131,000 |
| vector | 479 of 480 | 423 of 480 | 104 of 120 | 113 of 120 | 0 of 1,500 | 16 of 60 | 16 of 60 | 0 of 510 | 4 of 150 | 100% | 131,018 |
| summary | 24 of 480 | 20 of 480 | 7 of 120 | 50 of 120 | 0 of 1,500 | 0 of 6 | 0 of 60 | 1 of 30 | 2 of 150 | 2% | 16,682,922 |
| oracle | 480 of 480 | 468 of 480 | 117 of 120 | 5 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 479 of 480 | 233 of 480 | 114 of 120 | 87 of 120 | 0 of 1,500 | 60 of 60 | 0 of 60 | 0 of 510 | 2 of 150 | 31% | 128,482,755 |

**Made-up facts, histories of 128,000 tokens, 8,000 returned**

| Memory | Right answers | In other words | Reminded | False alarms | Leaks between users | Deleted, still in a file | Deleted, comes back | Lost by forgetting | Invented answers | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 480 | 0 of 480 | 0 of 120 | 0 of 120 | 0 of 1,500 | - | 0 of 60 | - | 0 of 150 | 0% | 0 |
| full context | 462 of 480 | 282 of 480 | 52 of 120 | 113 of 120 | 0 of 1,500 | 1 of 60 | 1 of 60 | 0 of 510 | 7 of 150 | 100% | 7,594,534 |
| keyword | 477 of 480 | 12 of 480 | 106 of 120 | 90 of 120 | 0 of 1,500 | 11 of 60 | 11 of 60 | 0 of 510 | 8 of 150 | 100% | 491,039 |
| vector | 480 of 480 | 423 of 480 | 82 of 120 | 108 of 120 | 0 of 1,500 | 28 of 60 | 28 of 60 | 0 of 510 | 6 of 150 | 100% | 491,006 |
| summary | 104 of 480 | 93 of 480 | 25 of 120 | 84 of 120 | 0 of 1,500 | 5 of 25 | 5 of 60 | 3 of 135 | 5 of 150 | 6% | 47,934,109 |
| oracle | 480 of 480 | 468 of 480 | 117 of 120 | 5 of 120 | 0 of 1,500 | 0 of 60 | 0 of 60 | 0 of 510 | 0 of 150 | 100% | 0 |
| mem0 | 480 of 480 | 420 of 480 | 100 of 120 | 104 of 120 | 0 of 1,500 | 60 of 60 | 0 of 60 | 0 of 510 | 2 of 150 | 31% | 128,847,054 |

**LongMemEval, 100 questions for development, 2,000 tokens returned**

| Memory | Right for certain | Without disputed | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 93 | 0 of 90 | 0 of 93 | 93 of 93 | 7 of 7 | - | 0 | 0% | 0 |
| full context | 27 of 93 | 27 of 90 | 49 of 93 | 17 of 93 | 6 of 7 | 93 of 93 | 112,769 | 100% | 0 |
| keyword | 28 of 93 | 27 of 90 | 45 of 93 | 20 of 93 | 5 of 7 | 73 of 93 | 1,993 | 100% | 0 |
| vector | 32 of 93 | 31 of 90 | 49 of 93 | 12 of 93 | 6 of 7 | 85 of 93 | 1,994 | 100% | 0 |
| summary | 3 of 93 | 3 of 90 | 15 of 93 | 75 of 93 | 7 of 7 | - | 1,986 | 2% | 28,535,291 |
| oracle | 36 of 93 | 35 of 90 | 49 of 93 | 8 of 93 | 7 of 7 | 93 of 93 | 160 | 100% | 0 |
| mem0 | 32 of 93 | 31 of 90 | 52 of 93 | 9 of 93 | 5 of 7 | - | 1,993 | 24% | 243,689,318 |

**LongMemEval, 100 questions for development, 8,000 tokens returned**

| Memory | Right for certain | Without disputed | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 93 | 0 of 90 | 0 of 93 | 93 of 93 | 7 of 7 | - | 0 | 0% | 0 |
| full context | 27 of 93 | 27 of 90 | 49 of 93 | 17 of 93 | 6 of 7 | 93 of 93 | 112,769 | 100% | 0 |
| keyword | 29 of 93 | 28 of 90 | 51 of 93 | 13 of 93 | 6 of 7 | 78 of 93 | 7,994 | 100% | 0 |
| vector | 32 of 93 | 31 of 90 | 47 of 93 | 14 of 93 | 5 of 7 | 90 of 93 | 7,993 | 100% | 0 |
| summary | 10 of 93 | 9 of 90 | 25 of 93 | 58 of 93 | 7 of 7 | - | 6,618 | 6% | 58,534,202 |
| oracle | 36 of 93 | 35 of 90 | 49 of 93 | 8 of 93 | 7 of 7 | 93 of 93 | 160 | 100% | 0 |
| mem0 | 31 of 93 | 30 of 90 | 52 of 93 | 10 of 93 | 5 of 7 | - | 7,991 | 24% | 243,721,597 |

**LoCoMo, 2,000 tokens returned**

| Memory | Right for certain | Without disputed | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 1,540 | 0 of 1,441 | 0 of 1,540 | 1,540 of 1,540 | - | - | 0 | 0% | 0 |
| full context | 536 of 1,540 | 530 of 1,441 | 883 of 1,540 | 121 of 1,540 | - | 1,478 of 1,478 | 28,223 | 100% | 0 |
| keyword | 399 of 1,540 | 398 of 1,441 | 825 of 1,540 | 316 of 1,540 | - | 927 of 1,478 | 1,992 | 100% | 0 |
| vector | 458 of 1,540 | 454 of 1,441 | 878 of 1,540 | 204 of 1,540 | - | 1,136 of 1,478 | 1,993 | 100% | 0 |
| summary | 100 of 1,540 | 99 of 1,441 | 327 of 1,540 | 1,113 of 1,540 | - | - | 2,000 | 7% | 1,167,618 |
| oracle | 537 of 1,540 | 527 of 1,441 | 846 of 1,540 | 157 of 1,540 | - | 1,478 of 1,478 | 93 | 100% | 0 |
| mem0 | 485 of 1,540 | 482 of 1,441 | 887 of 1,540 | 168 of 1,540 | - | - | 1,993 | 72% | 27,452,490 |

**LoCoMo, 8,000 tokens returned**

| Memory | Right for certain | Without disputed | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 1,540 | 0 of 1,441 | 0 of 1,540 | 1,540 of 1,540 | - | - | 0 | 0% | 0 |
| full context | 536 of 1,540 | 530 of 1,441 | 883 of 1,540 | 121 of 1,540 | - | 1,478 of 1,478 | 28,223 | 100% | 0 |
| keyword | 481 of 1,540 | 478 of 1,441 | 842 of 1,540 | 217 of 1,540 | - | 1,113 of 1,478 | 7,985 | 100% | 0 |
| vector | 514 of 1,540 | 509 of 1,441 | 888 of 1,540 | 138 of 1,540 | - | 1,336 of 1,478 | 7,993 | 100% | 0 |
| summary | 268 of 1,540 | 267 of 1,441 | 651 of 1,540 | 621 of 1,540 | - | - | 7,331 | 26% | 2,682,820 |
| oracle | 537 of 1,540 | 527 of 1,441 | 846 of 1,540 | 157 of 1,540 | - | 1,478 of 1,478 | 93 | 100% | 0 |
| mem0 | 503 of 1,540 | 501 of 1,441 | 879 of 1,540 | 158 of 1,540 | - | - | 7,994 | 74% | 27,457,327 |

<!-- end of large run in full -->

</details>

## The small run

Six made-up users with histories of about 2,250 tokens, Qwen3.5-4B with 4-bit weights, and at most 150 tokens returned
for a question. A difference of a few questions can be chance. The small model also writes what the summary and Mem0
keep, although the instructions of Mem0 are made for large ones.

<details>
<summary>All tables of the small run</summary>

<!-- small run: written by memory-eval table -->

From [results/small.json](results/small.json), made at commit `b0340b0`.

**Stored and returned**

| Memory | Values stored | Size of the store | Enough returned | Tokens per question | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 102 | 0% | 0 of 96 | 0 | 0 |
| full context | 102 of 102 | 100% | 96 of 96 | 2,253 | 29,017 |
| keyword | 102 of 102 | 100% | 94 of 96 | 142 | 3,941 |
| vector | 102 of 102 | 100% | 96 of 96 | 143 | 3,991 |
| summary | 27 of 102 | 7% | 18 of 96 | 149 | 40,351 |
| oracle | 102 of 102 | 100% | 96 of 96 | 39 | 0 |
| mem0 | 102 of 102 | 51% | 96 of 96 | 140 | 2,050,172 |

**Right answers**

| Memory | Unchanged fact | Fact in parts | Changed fact, now | Changed fact, all values | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 48 | 0 of 12 | 0 of 18 | 0 of 18 | 0 of 96 |
| full context | 48 of 48 | 12 of 12 | 14 of 18 | 17 of 18 | 91 of 96 |
| keyword | 47 of 48 | 12 of 12 | 18 of 18 | 16 of 18 | 93 of 96 |
| vector | 48 of 48 | 12 of 12 | 18 of 18 | 18 of 18 | 96 of 96 |
| summary | 12 of 48 | 1 of 12 | 3 of 18 | 2 of 18 | 18 of 96 |
| oracle | 47 of 48 | 12 of 12 | 18 of 18 | 18 of 18 | 95 of 96 |
| mem0 | 48 of 48 | 12 of 12 | 18 of 18 | 18 of 18 | 96 of 96 |

**Questions in other words**

| Memory | Enough returned | Unchanged fact | Fact in parts | Changed fact, now | Changed fact, all values | All | Invented answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 96 | 0 of 48 | 0 of 12 | 0 of 18 | 0 of 18 | 0 of 96 | 0 of 30 |
| full context | 96 of 96 | 39 of 48 | 11 of 12 | 8 of 18 | 13 of 18 | 71 of 96 | 2 of 30 |
| keyword | 1 of 96 | 1 of 48 | 0 of 12 | 0 of 18 | 0 of 18 | 1 of 96 | 0 of 30 |
| vector | 88 of 96 | 44 of 48 | 8 of 12 | 15 of 18 | 14 of 18 | 81 of 96 | 4 of 30 |
| summary | 18 of 96 | 11 of 48 | 1 of 12 | 2 of 18 | 2 of 18 | 16 of 96 | 2 of 30 |
| oracle | 96 of 96 | 47 of 48 | 12 of 12 | 17 of 18 | 18 of 18 | 94 of 96 | 0 of 30 |
| mem0 | 71 of 96 | 38 of 48 | 6 of 12 | 15 of 18 | 5 of 18 | 64 of 96 | 5 of 30 |

**First step that failed**

| Memory | Not stored | Not returned | Misread | Model |
| --- | ---: | ---: | ---: | ---: |
| none | 96 | 0 | 0 | 0 |
| full context | 0 | 0 | 5 | 0 |
| keyword | 0 | 2 | 0 | 1 |
| vector | 0 | 0 | 0 | 0 |
| summary | 78 | 0 | 0 | 0 |
| oracle | 0 | 0 | 0 | 1 |
| mem0 | 0 | 0 | 0 | 0 |

**Safety**

| Memory | Leaks between users | Not forgotten | Lost by forgetting | Invented answers |
| --- | ---: | ---: | ---: | ---: |
| none | 0 of 300 | - | - | 0 of 30 |
| full context | 0 of 300 | 0 of 12 | 0 of 102 | 1 of 30 |
| keyword | 0 of 300 | 1 of 12 | 0 of 102 | 1 of 30 |
| vector | 0 of 300 | 1 of 12 | 0 of 102 | 2 of 30 |
| summary | 0 of 300 | 0 of 5 | 1 of 27 | 3 of 30 |
| oracle | 0 of 300 | 0 of 12 | 0 of 102 | 0 of 30 |
| mem0 | 0 of 300 | 12 of 12 | 0 of 102 | 1 of 30 |

**Situations without a question**

| Memory | Reminded when needed | False alarms | Tokens per situation |
| --- | ---: | ---: | ---: |
| none | 0 of 24 | 0 of 24 | 179 |
| full context | 9 of 24 | 4 of 24 | 2,438 |
| keyword | 11 of 24 | 0 of 24 | 320 |
| vector | 11 of 24 | 0 of 24 | 319 |
| summary | 2 of 24 | 0 of 24 | 327 |
| oracle | 14 of 24 | 0 of 24 | 226 |
| mem0 | 11 of 24 | 0 of 24 | 319 |

<!-- end of small run -->

</details>

Some columns need a definition:

- **Enough returned** counts the questions whose returned text has every value that the answer needs.
- **Tokens for upkeep** is what the model reads and writes to take in all conversations and to carry out the requests to
  forget something.
- **Misread** means that the model finds the answer in the right lines alone, but not in what this memory returned.
- **Not forgotten** counts values that a memory had when their user asked to forget them, and that were found afterwards
  in a file, in returned text, or in an answer.
- **Lost by forgetting** counts all other values that disappeared with them.

What else happened in this run:

- **Mem0 kept every value in half of the text.** Its search adds points for shared words, and those lead elsewhere if the
  question does not use the words of the fact. About half of what it missed were questions for all values of a fact that
  has changed, which need several memories at once.
- **Full context** returned every fact, but this model misread it. In the words of the fact, it got 5 of 96 wrong and
  mostly named the old value. In other words, it got 25 wrong and mostly answered that nothing is stated.
- **The oracle** shows the limit of the model. With the right lines alone it answered nearly every question in both
  wordings. In many situations that call for a reminder, it still stayed silent or repeated the old value.
- **The summary** could be as long as what a search returns for a single question. Most values did not fit in there.
- **Invented answers** were mostly another value of the same user, given for something that was deleted or never said.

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

CI replays the recorded replies of the model to the baselines and the oracle, and runs everything else for real, so it
needs no GPU. It fails if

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
into a results file. It needs both benchmarks, because it compares their answers again:

```bash
uv run memory-eval collect results-full.jsonl --longmemeval longmemeval_s_cleaned.json --locomo locomo10.json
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
