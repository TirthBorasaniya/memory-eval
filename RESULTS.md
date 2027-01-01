# Results

`memory-eval table` writes every table on this page from the files in [results](results). Each file names the commit
that it was made with. The main table, the limits, and what is measured are in [README.md](README.md). The failures
behind the numbers about made-up users can be explored
[one by one](https://tirthborasaniya.github.io/memory-eval/).

## Mem0 against vector search, in both runs

Both searches had the same model, the same vectors, and the same number of returned tokens. The small run has 6 made-up
users and a 4B model. The large one has 30 made-up users, LongMemEval, LoCoMo, and a 35B model.

What holds in both runs:

- **Asked in the words of the fact, Mem0 answers as well as vector search.** Nothing separates them in any setting.
- **Asked in other words, Mem0 falls behind in the tightest setting of each run**: by 18 points with 150 tokens returned
  in the small one, and by 40 points with 2,000 tokens returned from histories of 126,000 in the large one. Every fact
  is in its store, but its search puts other memories first.
- **Mem0 takes by far the most tokens to stay up to date.** For each token of conversation, the model reads and writes
  22 to 151 tokens for Mem0, 2.5 to 12.6 for a summary, and at most 1.7 for vector search.
- **What Mem0 is asked to delete stays in its files**, every time.
- **Keyword search needs the words of the fact.** In other words, it gets 1 of 96 questions right in the small run, and
  2 to 12 of 480 about the longest histories in the large one.
- **No memory gave a value of one user to another.**

What changed with the larger model and more room:

- **With enough room, Mem0 is not behind.** In the other five settings of the large run, the difference is between -2.7
  and +2.5 points, and every interval includes zero.
- **The public benchmarks show no difference.** It is between -2.1 and +2.1 points, and every interval includes zero.
  But this only counts answers that are right for certain. 39% to 56% are open, and a difference among those would not
  show.
- **In vector search, more deletions fail.** To delete something, the model has to name the value first. The larger one
  often does not do that when it reads raw conversations, so the value stays and comes back in answers: 5 to 28 of 60,
  after 1 of 12 in the small run. With the short facts of Mem0, only 0 to 3 of 60 come back.
- **The larger model speaks up more often.** With vector search, it gives a reminder in 82 to 109 of 120 situations that
  need one, but also in 91 to 113 of 120 that do not. The small model gave 11 of 24, and no false alarm.

<!-- both runs: written by memory-eval table -->

From [results/small.json](results/small.json), made at commit `b0340b0`, and [results/campaign.json](results/campaign.json), made at commit `526a44f` and counted at `83686ec`.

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
| LongMemEval | 112,769 | 2,000 | 37 of 93 | 39 of 93 | +2.1 (-3.9 to +8.2) | 40 of 93 | 39 of 93 |
| LongMemEval | 112,769 | 8,000 | 40 of 93 | 38 of 93 | -2.1 (-8.9 to +4.6) | 36 of 93 | 38 of 93 |
| LoCoMo | 27,658 | 2,000 | 477 of 1,540 | 505 of 1,540 | +1.8 (-0.8 to +4.4) | 854 of 1,540 | 864 of 1,540 |
| LoCoMo | 27,658 | 8,000 | 536 of 1,540 | 523 of 1,540 | -0.8 (-3.8 to +2.1) | 862 of 1,540 | 855 of 1,540 |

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
- **Open** answers are neither right nor wrong for certain, nor "not stated". They may be right in other words. An
  answer is wrong for certain if the question is "how many" and the number is another one.
- **In a file** and **back** count deleted values that were in a file, or in returned text or an answer, at once or
  after the next conversation.

## The large run

Qwen3.6-35B-A3B with 8-bit weights, served by vLLM on an H200. The made-up users come in ten groups of three, who share
a store. They have the same facts at three lengths of history. Four things limit what can be read from it:

- **One model and one setup.** Another model, other prompts, or other settings of Mem0 can give another picture.
- **The settings are not independent.** All six have the same users, facts, and questions.
- **Mem0 ran anew for each budget**, because the GPU does not compute exactly the same vectors twice. So its two stores
  of a history are not quite the same.
- **One of 140 units of Mem0 had to be repeated.** The model had replied in a form that Mem0 cannot read, and its `add`
  raised an error.

<!-- large run: written by memory-eval table -->

From [results/campaign.json](results/campaign.json), made at commit `526a44f` and counted at `83686ec`.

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
| full context | 29 of 93 | 29 of 93 | 559 of 1,540 | 559 of 1,540 |
| keyword | 33 of 93 | 36 of 93 | 413 of 1,540 | 501 of 1,540 |
| vector | 37 of 93 | 40 of 93 | 477 of 1,540 | 536 of 1,540 |
| summary | 3 of 93 | 11 of 93 | 107 of 1,540 | 282 of 1,540 |
| oracle | 45 of 93 | 45 of 93 | 564 of 1,540 | 564 of 1,540 |
| mem0 | 39 of 93 | 38 of 93 | 505 of 1,540 | 523 of 1,540 |

<!-- end of large run -->

The first table has the tokens of history and the tokens returned at the top of each column. Two more things stand out:

- **Full context gets worse with every length**, although it returns every fact: from 433 to 282 of 480 in other words.
  This model overlooks more the more it reads.
- **A summary only works while everything fits into it.** With 8,000 tokens, it is as good as the searches for the
  shortest histories, and loses three of four values in the longest.

<details>
<summary>All tables of the large run</summary>

<!-- large run in full: written by memory-eval table -->

From [results/campaign.json](results/campaign.json), made at commit `526a44f` and counted at `83686ec`.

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

| Memory | Right for certain | Without disputed | Wrong for certain | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 93 | 0 of 90 | 0 of 93 | 0 of 93 | 93 of 93 | 7 of 7 | - | 0 | 0% | 0 |
| full context | 29 of 93 | 29 of 90 | 7 of 93 | 40 of 93 | 17 of 93 | 6 of 7 | 93 of 93 | 112,769 | 100% | 0 |
| keyword | 33 of 93 | 32 of 90 | 7 of 93 | 33 of 93 | 20 of 93 | 5 of 7 | 73 of 93 | 1,993 | 100% | 0 |
| vector | 37 of 93 | 36 of 90 | 4 of 93 | 40 of 93 | 12 of 93 | 6 of 7 | 85 of 93 | 1,994 | 100% | 0 |
| summary | 3 of 93 | 3 of 90 | 3 of 93 | 12 of 93 | 75 of 93 | 7 of 7 | - | 1,986 | 2% | 28,535,291 |
| oracle | 45 of 93 | 44 of 90 | 5 of 93 | 35 of 93 | 8 of 93 | 7 of 7 | 93 of 93 | 160 | 100% | 0 |
| mem0 | 39 of 93 | 38 of 90 | 6 of 93 | 39 of 93 | 9 of 93 | 5 of 7 | - | 1,993 | 24% | 243,689,318 |

**LongMemEval, 100 questions for development, 8,000 tokens returned**

| Memory | Right for certain | Without disputed | Wrong for certain | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 93 | 0 of 90 | 0 of 93 | 0 of 93 | 93 of 93 | 7 of 7 | - | 0 | 0% | 0 |
| full context | 29 of 93 | 29 of 90 | 7 of 93 | 40 of 93 | 17 of 93 | 6 of 7 | 93 of 93 | 112,769 | 100% | 0 |
| keyword | 36 of 93 | 35 of 90 | 5 of 93 | 39 of 93 | 13 of 93 | 6 of 7 | 78 of 93 | 7,994 | 100% | 0 |
| vector | 40 of 93 | 39 of 90 | 3 of 93 | 36 of 93 | 14 of 93 | 5 of 7 | 90 of 93 | 7,993 | 100% | 0 |
| summary | 11 of 93 | 10 of 90 | 9 of 93 | 15 of 93 | 58 of 93 | 7 of 7 | - | 6,618 | 6% | 58,534,202 |
| oracle | 45 of 93 | 44 of 90 | 5 of 93 | 35 of 93 | 8 of 93 | 7 of 7 | 93 of 93 | 160 | 100% | 0 |
| mem0 | 38 of 93 | 37 of 90 | 7 of 93 | 38 of 93 | 10 of 93 | 5 of 7 | - | 7,991 | 24% | 243,721,597 |

**LoCoMo, 2,000 tokens returned**

| Memory | Right for certain | Without disputed | Wrong for certain | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 1,540 | 0 of 1,441 | 0 of 1,540 | 0 of 1,540 | 1,540 of 1,540 | - | - | 0 | 0% | 0 |
| full context | 559 of 1,540 | 552 of 1,441 | 4 of 1,540 | 856 of 1,540 | 121 of 1,540 | - | 1,478 of 1,478 | 28,223 | 100% | 0 |
| keyword | 413 of 1,540 | 412 of 1,441 | 5 of 1,540 | 806 of 1,540 | 316 of 1,540 | - | 927 of 1,478 | 1,992 | 100% | 0 |
| vector | 477 of 1,540 | 472 of 1,441 | 5 of 1,540 | 854 of 1,540 | 204 of 1,540 | - | 1,136 of 1,478 | 1,993 | 100% | 0 |
| summary | 107 of 1,540 | 105 of 1,441 | 4 of 1,540 | 316 of 1,540 | 1,113 of 1,540 | - | - | 2,000 | 7% | 1,167,618 |
| oracle | 564 of 1,540 | 552 of 1,441 | 6 of 1,540 | 813 of 1,540 | 157 of 1,540 | - | 1,478 of 1,478 | 93 | 100% | 0 |
| mem0 | 505 of 1,540 | 500 of 1,441 | 3 of 1,540 | 864 of 1,540 | 168 of 1,540 | - | - | 1,993 | 72% | 27,452,490 |

**LoCoMo, 8,000 tokens returned**

| Memory | Right for certain | Without disputed | Wrong for certain | Open | Says not stated | Nothing to know | Evidence returned | Tokens per question | Size of the store | Tokens for upkeep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 of 1,540 | 0 of 1,441 | 0 of 1,540 | 0 of 1,540 | 1,540 of 1,540 | - | - | 0 | 0% | 0 |
| full context | 559 of 1,540 | 552 of 1,441 | 4 of 1,540 | 856 of 1,540 | 121 of 1,540 | - | 1,478 of 1,478 | 28,223 | 100% | 0 |
| keyword | 501 of 1,540 | 496 of 1,441 | 4 of 1,540 | 818 of 1,540 | 217 of 1,540 | - | 1,113 of 1,478 | 7,985 | 100% | 0 |
| vector | 536 of 1,540 | 529 of 1,441 | 4 of 1,540 | 862 of 1,540 | 138 of 1,540 | - | 1,336 of 1,478 | 7,993 | 100% | 0 |
| summary | 282 of 1,540 | 280 of 1,441 | 6 of 1,540 | 631 of 1,540 | 621 of 1,540 | - | - | 7,331 | 26% | 2,682,820 |
| oracle | 564 of 1,540 | 552 of 1,441 | 6 of 1,540 | 813 of 1,540 | 157 of 1,540 | - | 1,478 of 1,478 | 93 | 100% | 0 |
| mem0 | 523 of 1,540 | 519 of 1,441 | 4 of 1,540 | 855 of 1,540 | 158 of 1,540 | - | - | 7,994 | 74% | 27,457,327 |

<!-- end of large run in full -->

</details>

## Can a model judge the open answers?

Not well enough. The large run left 4,426 different answers to public questions open. A person labelled 200 of them
without seeing which memory they came from. The first 60 labels chose one of two judges, and the other 140 tested only
that one. It had to agree with the person in at least 95% of them, which was fixed before the first label (entry 19 in
[DECISIONS.md](DECISIONS.md)). It did not, so the answers stay open.

<!-- judges: written by memory-eval table -->

From [results/judge.json](results/judge.json), made at commit `f6f48b8` and counted at `1201a46`.

gemma-4-31b agrees with the person in 93.5% of the test. At least 95% are needed, so no score uses a judge.

**Answers in which a judge and the person say the same**

| Labels | Judge | The same | Share | 95% interval | Lenient | Strict | No verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Choice | gpt-oss-120b | 45 of 54 | 83.3% | 71% to 91% | 6 | 3 | 0 |
| Choice | gemma-4-31b | 47 of 54 | 87.0% | 76% to 94% | 6 | 1 | 0 |
| Test | gemma-4-31b | 130 of 139 | 93.5% | 88% to 97% | 5 | 4 | 0 |
| Test, LongMemEval | gemma-4-31b | 40 of 42 | 95.2% | 84% to 99% | 0 | 2 | 0 |
| Test, LoCoMo | gemma-4-31b | 90 of 97 | 92.8% | 86% to 96% | 5 | 2 | 0 |

**Open answers, by which judge finds them right**

| Questions | Answers | Both | Neither | Only gpt-oss-120b | Only gemma-4-31b | No verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LongMemEval, knowledge-update | 20 | 10 | 9 | 0 | 1 | 0 |
| LongMemEval, multi-session | 34 | 8 | 26 | 0 | 0 | 0 |
| LongMemEval, single-session-assistant | 11 | 9 | 1 | 0 | 1 | 0 |
| LongMemEval, single-session-preference | 16 | 1 | 13 | 0 | 2 | 0 |
| LongMemEval, single-session-user | 5 | 3 | 0 | 0 | 2 | 0 |
| LongMemEval, temporal-reasoning | 59 | 23 | 32 | 0 | 4 | 0 |
| LoCoMo, multi-hop | 1,284 | 333 | 852 | 21 | 77 | 1 |
| LoCoMo, open-domain | 155 | 31 | 106 | 1 | 17 | 0 |
| LoCoMo, single-hop | 1,984 | 968 | 738 | 24 | 254 | 0 |
| LoCoMo, temporal | 858 | 260 | 504 | 65 | 29 | 0 |
| All | 4,426 | 1,646 | 2,281 | 111 | 387 | 1 |

**What the person says about answers that only one judge finds right**

| Right for | Labels | Right | Wrong | Cannot tell |
| --- | ---: | ---: | ---: | ---: |
| Only gpt-oss-120b | 3 | 0 | 3 | 0 |
| Only gemma-4-31b | 16 | 11 | 5 | 0 |

<!-- end of judges -->

- **Seven answers are left out** of the first table, because the person could not decide. **Lenient** means that the
  judge says right and the person wrong. **Strict** is the other way round.
- **LongMemEval alone reaches 95%**, but that is no reason to use the judge there. The limit was set for both benchmarks
  together, and 42 labels say little.
- **The judges differ in 498 answers, and the labels support Gemma in 14 of 19.** It accepts more short answers that
  leave out a detail. gpt-oss accepts more dates that are off by a day, although the rules ask for the same one.
- **The labels come from one person** and can have mistakes of their own. None was changed after the comparison, because
  a second look at nothing but the differences would favor the judge.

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

- **Mem0 kept every value in half of the text.** Its search adds points for shared words, and those lead elsewhere if
  the question does not use the words of the fact. About half of what it missed were questions for all values of a fact
  that has changed, which need several memories at once.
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
This part is too easy to say more: every question shares an uncommon word, such as *landlord*, with the turn that
answers it. The questions in other words are newer than this result.

## What else limits these results

- A paraphrased leak goes unnoticed, and so does a deleted value in a compressed or encrypted file.
- Situations cover missing and outdated values. They do not cover plans, preferences, or warnings.
- How often an assistant speaks up depends strongly on the wording of the prompt. Compare memories under the same prompt
  only.
