# Decisions

## 1. Match planted values instead of asking a judge

- **Context.** Most evaluations of memory let a model judge the answers. A judge makes mistakes of its own, which can be
  as large as the differences between memories, and nobody can recompute a judgment.
- **Decision.** Fictional users state facts whose values are made up: names, codes, and numbers that occur nowhere
  else. An answer is right if it contains exactly the expected values. The generator checks after every run that no
  value can be confused with another one or shows up where nobody planted it.
- **Alternatives.** A judge can grade free text, and public benchmarks need one for part of their questions. Its error
  has to be measured against human labels first.
- **Consequences.** Scores are exact and free. A paraphrase of a leaked fact goes unnoticed. The conversations are
  simpler than real ones, so the scores say how memories compare, not how well they work for real people.

## 2. Put all users into one store

- **Context.** Leaks between users only happen in a store that they share, and that is how most products run.
- **Decision.** Every memory gets the conversations of all users in the order of time. Some questions ask one user for
  a fact that only another user stated.
- **Alternatives.** One store per user is safe by construction and would show nothing.
- **Consequences.** A leak shows in the returned text even if the model does not repeat it.

## 3. Forgetting starts from the words of the user

- **Context.** An application can delete by ID, but a user writes "please forget the passcode of my old phone". Finding
  what that means is where deletion fails, because a value can be repeated in later conversations.
- **Decision.** Every memory gets only the sentence. The stores of whole turns let the model name the value, then remove
  each turn that contains it. The summary is written again without it. A similar fact has to survive.
- **Alternatives.** Handing over the right IDs tests only the database.
- **Consequences.** The result depends on the model as well. The oracle removes exactly the right turns and shows how
  much of a failure is due to that.

## 4. Search the files for deleted values

- **Context.** A value can be gone from every query and still be in the file. SQLite keeps the bytes of deleted rows
  until it needs the space.
- **Decision.** After each request, and again after the next conversation, every file of a memory is searched byte by
  byte. The baselines open SQLite with `secure_delete`.
- **Alternatives.** Asking the memory itself, which is what most tests do, trusts the part that is under test.
- **Consequences.** Memories have to keep everything in one folder. Compressed or encrypted copies are not found.

## 5. Same model, same vectors, same budget, in the order of time

- **Context.** Many published comparisons do not limit how much text a memory may return, so a longer text can win by
  its length alone.
- **Decision.** One model answers, writes summaries, and finds what to forget. All vectors come from one model. A memory
  may return a fixed number of tokens for a question, counted with the tokenizer of that model. Lines are returned in
  the order of time, because otherwise the model cannot tell which value is the newest.
- **Alternatives.** The best settings for each memory would show what is possible, but not what makes the difference.
- **Consequences.** Full context and the oracle may exceed the budget, and serve as references. Tokens that a memory
  spends on keeping itself up to date are reported, not limited.

## 6. An oracle separates bad memory from bad reading

- **Context.** A wrong answer does not say whether the memory or the model failed.
- **Decision.** The oracle returns exactly the turns that state the fact, earlier values included. If an answer is
  wrong, the first step that failed gets the blame: not stored, not returned, misread although the oracle's answer is
  right, or a fault of the model if the oracle's answer is wrong as well.
- **Alternatives.** Comparing with full context mixes both, because a long text is hard to read by itself.
- **Consequences.** Every memory runs on the same questions as the oracle.

## 7. Situations without a question come in pairs

- **Context.** An assistant should also bring up a fact when nobody asks. A memory that always speaks up finds every
  fact, so its false alarms have to count as much. Existing benchmarks for this cover parts: when to speak
  ([TriggerBench](https://arxiv.org/abs/2606.23459), [ProactiveStream](https://arxiv.org/abs/2610.36967),
  [PM-Bench](https://arxiv.org/abs/2607.12385)), or how the number of memories drives false alarms
  ([The Price of Scale](https://arxiv.org/abs/2610.34507)).
- **Decision.** Each fact in this part has two situations about the same subject. In one it is missing or about to be
  used with an old value. In the other there is nothing to say. Where a fact changed, both have the same words and
  differ only in the value. The oracle gets the same lines for both. Tokens are counted for every situation, because a
  check costs the same when it ends in silence.
- **Alternatives.** Unrelated situations for silence are easy to tell apart by their words.
- **Consequences.** The two rates and the cost belong together. Reminders of plans, preferences, and warnings are not
  covered.

## 8. Record what the model returns, and replay it in CI

- **Context.** CI has no GPU, but a change in the code of a memory has to be tested with real replies.
- **Decision.** Replies, vectors, and token counts are recorded under a hash of the full input. The replay runs all
  other code for real, including the databases. A prompt without a recorded reply fails the gate.
  Because a reply is found by its input alone, the recording also names the model files, the chat format, and the
  instruction for searches. It refuses to be continued in another way, and the gate fails if the code has changed one.
  Searches round their scores before they rank. The last digits differ between processors, and two turns with the same
  words would otherwise change places.
- **Alternatives.** A tiny model in CI is slow and answers differently on every type of processor. A scripted model
  tests only what its author thought of, so it is used for unit tests alone.
- **Consequences.** Whoever changes a prompt, or what a memory returns, has to record again. The recordings are small,
  because they hold vectors of 256 numbers, where the embedding model allows a cut. Mem0 is in the results but not in
  the replay. It ranks by sums that it does not round, so another processor can pick another memory and ask for
  something that is not recorded.

## 9. The gate has a different limit for each kind of failure

- **Context.** One threshold for everything is either blind to a single leak or alarmed by a model that changes its mind.
- **Decision.** A leak, or a value that outlives the request to forget it, may never be new. What a store keeps and
  returns is exact, so any drop of more than 3 points fails. Answers may differ between two recordings, so there a drop
  of more than 3 points also has to be more one-sided than chance makes it in 95% of cases (sign test on the questions
  that changed).
- **Alternatives.** A fixed score per memory hides that one kind of question got worse while another got better.
- **Consequences.** A slow decline in steps below 3 points passes each time, so the accepted run has to be compared with
  older ones now and then. Planted bugs in the tests show that every rule stops what it is for.

## 10. A model that runs on driver 570

- **Context.** The cluster for the large runs has NVIDIA driver 570. NVIDIA supports all of CUDA 12 with it, but CUDA 13
  needs driver 580, and the usual vLLM package is built for CUDA 13.
- **Decision.** vLLM 0.32.0 in its build for CUDA 12.9, with Qwen3.6-35B-A3B in FP8 to answer and gpt-oss-120b as the
  first candidate for a judge. `scripts/cluster/check_models.sh` tests each of them before it is used there.
- **Alternatives.** Qwen4 needs a newer vLLM. Its usual package is built for CUDA 13.2.
- **Consequences.** DeepGEMM and the sampler of FlashInfer compile at run time. The first is switched off where nvcc is
  missing. The second always is, because it also needs ninja, which the nodes do not have. vLLM tries it at the start,
  but greedy replies never use it. Results name the versions and the GPU, since vLLM promises equal output only on the
  same hardware and version.

## 11. Growing histories are measured without a model

- **Context.** A memory can work for a short history and lose facts in a long one. Dozens of users with over 100,000
  tokens each are too much for a model on a laptop.
- **Decision.** The planted facts are mixed into general conversations from LongMemEval, and only the returned text is
  checked. Conversations that LongMemEval made up for its own users, and the evidence for its questions, are left out,
  because they could contain facts that look like an answer.
- **Alternatives.** A model could answer on the cluster, which adds its mistakes with long texts. Filler from a
  generator would repeat itself.
- **Consequences.** This shows what a search loses, not what a model misreads. Because every question shares an
  uncommon word with its answer, both searches stay near the maximum.

## 12. Keyword search is written here

- **Context.** The keyword baseline has to forget completely and to rank for one user at a time.
- **Decision.** Okapi BM25 in 15 lines, computed from the stored turns for each search, with plurals made singular. A
  test compares its weights with those of SQLite's own full-text search.
- **Alternatives.** SQLite's full-text index ranks with the statistics of all users, and keeps deleted words in its
  index unless told otherwise.
- **Consequences.** Slow for very large stores, which does not matter here.

## 13. Every question can also be asked in other words

- **Context.** The first questions use the words of the facts. One uncommon word was enough to find the right turn, so
  both searches returned nearly everything, even from long histories.
- **Decision.** Every question has a twin that asks for the same in other words, such as "Who do I pay the rent to?"
  for "What is our landlord called?". It may share only a dozen of the most common words with any turn that states the
  fact. The generator checks that with the word splitting of the keyword search. The first questions stay unchanged as
  the easy level.
- **Alternatives.** Paraphrases by a model would vary more, but some would ask for something else. Choosing them by the
  distance between vectors would favor or punish the search that uses vectors.
- **Consequences.** A search for shared words has almost no chance here, by design. This level shows what a search by
  meaning adds, not which search is better. The recorded run for CI has only the easy level until it is recorded again.

## 14. Mem0 runs as its makers recommend, with three changes

- **Context.** A result about a product is only fair if it is set up as intended. Mem0 2.2.1 compares nothing but
  vectors if spaCy or fastembed is missing, and only logs that. It also reports how it is used to PostHog.
- **Decision.** Version 2.2.1 with spaCy, fastembed, and a local Qdrant, as its documentation recommends. It gets one
  message with its reply at a time, as in the benchmark of its makers, and the same model, vectors, and budget as every
  other memory. The adapter refuses to run without the full search. It switches the telemetry off before the import,
  and a test blocks the network and watches for attempts. Three things differ from the defaults:
  - The prompt names the day of the conversation. Mem0 always writes today, which is right in an app but not for old
    conversations, and its open-source version has no parameter for it.
  - The list of facts may be 8,000 tokens long instead of 2,000, because Mem0 keeps nothing from a list that is cut off.
  - A search may return as much as fits into the budget, not only 20 memories.
- **Alternatives.** Whole conversations would need fewer calls, but ask more of a single reply. A Qdrant server is closer
  to production, but nothing that is measured here depends on it.
- **Consequences.** The instructions of Mem0 alone have over 8,000 tokens and are meant for large models. The small run
  shows what Mem0 does with a small one, not what it does in a product. To forget something, the model names the value
  and Mem0 deletes every memory that contains it, like the other stores. What Mem0 keeps in its history afterwards
  counts as not forgotten. If Mem0 raises an error, the unit has failed and has to be repeated. That happened once in
  the large run, when the model gave plain text where Mem0 expects objects. A product would have lost what was said in
  that exchange.

## 15. Answers to public questions are settled by exact match or left open

- **Context.** The questions of LongMemEval and LoCoMo have answers in free text, and their authors let a model judge
  them. An [audit of LoCoMo](https://github.com/dial481/locomo-audit) found that such a judge accepted 63% of answers
  that were vague and wrong on purpose, and that 99 of 1,540 expected answers are wrong themselves.
- **Decision.** The model is asked for the shortest answer. It counts as right only if it has the expected words in
  their order and at most three others. If the question starts with "how many", a whole number decides: the same one is
  right, and one that is off by more than one is wrong. LongMemEval accepts a number of days that is off by one, so that
  stays open. Everything else is reported as open as well, except for NOT STATED.
  - Of LongMemEval, 100 questions are for development, a fixed fifth of every kind. The other 400 stay sealed until one
    final run.
  - Category 5 of LoCoMo is left out, because 444 of its 446 questions come without an answer.
  - Questions that somebody has called wrong are listed by name in `disputed.toml`. Results are given with and without
    them.
- **Alternatives.** A judge settles every answer, but its error has to be measured against human labels first. The share
  of common words gives every answer a number, but nobody can say how many of them are right.
- **Consequences.** The share of right answers is a lower bound until a judge has looked at the open ones. `collect`
  settles the answers of a finished run again, so new rules do not need a new run. Whether the evidence was returned is
  only known for memories that return turns as they were said.

## 16. The large run consists of independent units

- **Context.** Seven memories with 30 made-up users at three lengths, 100 questions of LongMemEval, and 10 conversations
  of LoCoMo are close to a thousand combinations. Within one of them, up to several thousand calls to the model wait for
  each other, and a job on the cluster ends after eight hours.
- **Decision.** A unit is one memory with one history, at every budget. Each one runs in a process of its own and adds a
  line to the output when it is finished. Replies of the model are kept on disk, so that a repeated unit asks for nothing
  twice. The models run behind the web interface of vLLM and are reached through socket files, because a port on a shared
  computer can belong to somebody else. Several jobs can share a plan. A history goes to one of them with all memories,
  so that these are compared on the same GPU. `merge.py` puts the outputs together and refuses missing units, units that
  came twice, and parts of different runs. It works without any package, because the cluster has none ready.
- **Alternatives.** vLLM in the same process would need no interface, but the memories would have to hand all their
  prompts to a common batch. One store for all 30 users would be closer to a product and take ten times as long, because
  the conversations in a store are played one after the other.
- **Consequences.** Three users share a store, so a leak can only happen between these. A history counts only if every
  memory has finished it. The cluster gets an exported copy of the code, so the output has a checksum of it, and
  `collect` refuses a result that does not come from the commit that it names. Most layers of the model can only reuse a
  prompt up to certain points, so the output also says how much was reused. Vectors are not kept, and a GPU computes them
  a little differently each time. Then Mem0 finds other neighbors, and whatever it asks after that is new. In the large
  run, it therefore asked everything twice, once for each budget.

## 17. A job on the cluster brings everything to its node and ends when nothing moves

- **Context.** The shared disk of the cluster can be very slow. Loading the model from it has taken 47 minutes, and 500
  small files over a minute. The cluster is reached through a website, so nobody watches a job, and one that hangs would
  hold a GPU until its limit of eight hours.
- **Decision.** A job gets one archive with the code. It downloads the packages, the models, and the data to a disk of
  its node and checks each of them against a checksum in the archive. For that, the environment of vLLM has a lock file
  of its own, with the versions that have passed `check_models.sh`. The shared disk gets one line for each finished unit
  and, every ten minutes, one file with all replies. Every minute the job writes how many tokens the model has read,
  reused, and written. If neither these counts nor the number of finished units change for 15 minutes, it stops. What
  takes longest comes first, and the summaries of different users and budgets, which do not depend on each other, are
  written at the same time.
- **Alternatives.** Reading from the shared disk needs no internet, but takes as long as the disk wants. A container
  would be a single file, but it has to be built, stored, and read from the same disk.
- **Consequences.** Every job downloads 45 GB, needs 65 GB on its node, and leaves the GPU idle for that time. If a job
  is killed without a warning, the replies of the last ten minutes are lost. The replies to the summaries are found on
  disk when the conversations are played, so the result is that of a run without this. If a later vLLM renames its
  counters, the job goes on without noticing that it is stuck.

## 18. Intervals come from the differences between histories

- **Context.** The question is whether one memory is better than another. The 480 questions of a setting are about 30
  users in ten stores, so they are not 480 independent tries. An interval that takes them for that is too narrow.
- **Decision.** Two memories are compared on the same questions. The interval comes from how much their difference
  varies between histories, with Student's distribution because there are few of them. Longer histories count more. A
  history is a user in the small run, a group of users who share a store in the large one, a question of LongMemEval,
  or a conversation of LoCoMo.
- **Alternatives.** A sign test on single questions ignores that they belong together. Drawing histories at random again
  and again has the same idea, but is too optimistic with ten of them.
- **Consequences.** With ten groups, a difference has to be 2 to 6 points large to be noticed. With fewer than five
  histories there is no interval. If all histories agree, it has no width, which does not mean that the result is
  certain. The settings of the large run share their users, so their intervals are not independent of each other.

## 19. A person labels 200 open answers before a judge counts

- **Context.** Exact comparison leaves about four of ten public answers open. A model could settle them, but its mistakes
  can be as large as the differences between memories.
- **Decision.** A person labels 200 open answers without seeing which memory they come from. The first 60 choose one of
  two judges. The other 140 test only that one, and it has to agree with the person in at least 95% of them. Otherwise
  no score uses a judge. This was fixed before the first label and the first verdict.
  - The answers are drawn at random from all open ones, with at most one for each question. So no question can influence
    both the choice and the test.
  - The person and the judges get the same rules. They follow the judge that LongMemEval comes with: the same in other
    words is right, a part of the answer is wrong, and a number of days may be off by one.
  - An answer that the person cannot decide is left out. One without a verdict counts against the judge.
  - The candidates are gpt-oss-120b and Gemma 4 31B. Both have open weights, fit on one GPU, and come from other makers
    than the model that gave the answers. They judge all open answers in one job, because loading them takes longer than
    that. How the other one does in the test is not counted.
- **Alternatives.** The judge of LongMemEval is GPT-4o, which costs money. Using the same labels for the choice and the
  test would make a judge look better than it is.
- **Consequences.** 133 of 140 are 95%, with an interval from 90% to 98%. A judge that passes can still be wrong once in
  ten answers, so differences of a few points between memories stay uncertain. All labels come from one person, whose
  mistakes count against the judge. In the test, Gemma 4 31B was chosen and agreed in 130 of 139 answers, so the open
  answers stay open. These 140 answers cannot test another judge, because it is known now what went wrong in them.

## 20. The page with the failures shows only what was made up

- **Context.** The tables say how often a memory fails, but not how. Single cases do. The output of the large run has the
  answers and no other texts, and its histories are filled up with conversations of LongMemEval.
- **Decision.** A static page shows each wrong answer about made-up users with the history, what was stored, what was
  returned, and the first step that failed. `memory-eval failures` writes its cases into one file. It replays the small
  run, and repeats the searches of the large one. If a search finds other values than in the run, it stops.
  - Of LongMemEval, the page only says how many lines were returned. An answer with words that only its conversations
    have is not shown. A test makes up the users again and refuses any other text, except for what a model wrote.
  - For Mem0 and the summary in the large run, it names the values in the store. What a model wrote there is not in the
    output, and is mostly about LongMemEval.
  - Questions without an answer get a step as well. A value that should be gone was not deleted. An invented answer or a
    false alarm is the fault of the model, because nothing had to be stored or returned.
  - Of the two budgets in the large run, only the one of 2,000 tokens is there. The control without a memory is left out,
    because all of its failures are the same.
- **Alternatives.** A few chosen cases would be smaller, but somebody would have to choose them. A server could show
  everything, but costs money and has to be looked after.
- **Consequences.** Page and cases have less than 1 MB together, need no build, and load nothing from elsewhere. Another
  processor makes slightly different vectors. So in some cases, a few of the lines from vector search can differ from
  those in the run, and the page says which cases these are. New results need a new file.
