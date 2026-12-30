#!/bin/bash
# Runs every memory on made-up users, LongMemEval, and LoCoMo, on one GPU of a SLURM cluster.
#
#   cd <folder for the results>
#   sbatch --partition=<with GPU> --gres=gpu:h200:1 run_memories.sh <archive> small
#   for i in 1 2 3; do
#       sbatch --partition=<with GPU> --gres=gpu:h200:1 run_memories.sh <archive> full --part $i/3
#   done
#   python3 merge.py campaign-full-*.jsonl
#
# "small" shows that everything works, and how fast. "full" is the real run, which several jobs can share. The archive
# has the code: git archive --format=tar.gz --prefix=memory-eval/ -o <archive> HEAD
#
# A job downloads everything else to a disk of its node, which needs 65 GB there: the packages, both models, and the
# data. The archive has the checksum of each of them. The disk is that of /tmp, or of the folder in SLURM_TMPDIR. The
# shared disk only gets a few files, in the folder in which the job was submitted:
#
#   campaign-<plan>.jsonl     results, one line for each finished unit
#   campaign-<plan>.tar.gz    replies of the model and logs of the servers, saved every ten minutes
#   memory-eval-<job>.log     what the job says
#
# With --part, the first two have the part in their name, as in campaign-full-1of3.jsonl. If a job is stopped or a unit
# fails, submit the same command for this part again, once the old job has ended: it does what is missing. That needs
# the same kind of GPU, because the results of a run have to come from the same one. merge.py, which is next to the code
# in the archive, puts all parts together and packs them. It says so if something is missing or there twice.
#
# The log gets a line about every minute. As long as the numbers in it change, the job is slow and not stuck. If
# nothing moves for 10 to 30 minutes, depending on the step, it says so and ends by itself.
#SBATCH --job-name=memory-eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=memory-eval-%j.log
set -euo pipefail

say() { echo "$(date +%T) $1"; }
fail() {
    say "$1" >&2
    exit 1
}

archive=${1:?name the archive with the code}
plan=${2:-}
part=1/1
[ "${3:-}" != --part ] || part=${4:-}
[[ $plan =~ ^(small|full)$ ]] || fail "say small or full after the archive"
if ! [[ $part =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] || ((BASH_REMATCH[1] > BASH_REMATCH[2])); then
    fail "${part:-nothing} is not a part such as 2/3"
fi
results=${SLURM_SUBMIT_DIR:-$PWD}
job=${SLURM_JOB_ID:-local}
name=campaign-$plan
[ "$part" = 1/1 ] || name=$name-${part/\//of}

# A folder on this node. TMPDIR would be the one of the computer that sent the job.
here=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/memory-eval-XXXXXX")
mkdir "$here/bin" "$here/home" "$here/tmp" "$here/sockets" "$here/replies" "$here/logs"
logs=$here/logs/$job

save() { # a name for the file while it is written
    # 1 means that a file grew at that moment. Its last line is left out when it is read.
    tar czf "$results/$name.tar.gz.$1" -C "$here" replies logs || [ $? = 1 ] || return
    mv "$results/$name.tar.gz.$1" "$results/$name.tar.gz"
}
finish() {
    # shellcheck disable=SC2046
    kill $(jobs -p) 2> /dev/null || true
    # What an earlier job has saved is kept, unless this one has taken it over.
    [ ! -e "$logs" ] || save last || say "could not save the replies" >&2
    # A server that is about to end can still write something.
    rm -rf "${here:?}" 2> /dev/null || { sleep 10 && rm -rf "${here:?}"; }
}
trap finish EXIT
# Comes three minutes before the time is up.
trap 'say "the time is up, submit the same command again to go on"; exit 143' TERM

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
free=$(df -Pk "$here" | awk 'NR == 2 { print int($4 / 1000000) }')
((free >= ${SPACE:-65})) || fail "this needs 65 GB on a disk of the node, and $here has $free GB"
tar xzf "$archive" -C "$here"
code=$here/memory-eval
[ ! -e "$results/$name.tar.gz" ] || tar xzf "$results/$name.tar.gz" -C "$here"
mkdir -p "$logs"
# shellcheck source=scripts/cluster/node.sh
. "$code/scripts/cluster/node.sh"
bring reader embedder longmemeval locomo words

campaign=("$here/client/bin/python" -m memory_eval.cli campaign --plan "$plan" --part "$part"
    --about "$here/about.json" --sockets "$here/sockets" --tokenizer "$here/reader/tokenizer.json"
    --longmemeval "$here/longmemeval/longmemeval_s_cleaned.json" --locomo "$here/locomo/locomo10.json"
    --replies "$here/replies" --output "$results/$name.jsonl" --workers "${WORKERS:-48}")
"$here/server/bin/python" "$code/scripts/cluster/fetch.py" --about reader embedder > "$here/about.json"
# What is wrong with the results of an earlier job should come up before the models are loaded.
"${campaign[@]}" --dry-run

healthy() { # name
    curl --silent --fail --max-time 10 --unix-socket "$here/sockets/$1" http://localhost/health > /dev/null
}
serve() { # name, options
    local log=$logs/$1.log code=0
    # A server that failed before leaves its socket behind, which would stop the next one.
    rm -f "${here:?}/sockets/${1:?}"
    "$here/server/bin/vllm" serve "$here/$1" --served-model-name "$1" --uds "$here/sockets/$1" \
        --disable-uvicorn-access-log "${@:2}" > "$log" 2>&1 &
    follow $! "$log" "starting the $1" healthy "$1" || code=$?
    if ((code == 1)); then
        echo "the $1 did not start:" >&2
        tail -n 50 "$log" >&2
        return 1
    fi
    ((code == 0)) || fail "the $1 is stuck: its log has stopped growing"
    say "the $1 is ready"
}

# One after the other, because each one measures how much memory is free. The first needs little.
serve embedder --runner pooling --max-model-len 8192 --gpu-memory-utilization 0.08
options=(--language-model-only --max-model-len 200000 --gpu-memory-utilization 0.85 --seed 0
    --enable-prefix-caching --enable-prompt-tokens-details)
# Three of four layers of this model can only continue at the end of an earlier prompt, rounded down to a block. With
# the usual 16 tokens, that is within the question, so nothing would be reused for the next question about a memory.
serve reader "${options[@]}" --mamba-block-size 512 || serve reader "${options[@]}"
# The weights are on the GPU now, and others on this node may need the space.
rm -f "${here:?}"/reader/*.safetensors "${here:?}"/embedder/*.safetensors

# Many processes run at once, so each one gets a single thread.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
# A sleep that outlives the job must not hold on to its output, because the job would then seem to go on.
(while sleep "${SAVE:-600}" > /dev/null 2>&1; do save now || say "could not save the replies" >&2; done) &
# In the background, because the shell only listens to signals while it waits.
"${campaign[@]}" &
wait $!
say "$name is finished"
