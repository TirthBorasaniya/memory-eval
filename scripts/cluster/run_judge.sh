#!/bin/bash
# Lets two models judge the public answers of a finished run that exact comparison leaves open, on one GPU of a SLURM
# cluster.
#
#   cd <folder with the results>
#   sbatch --partition=<with GPU> --gres=gpu:h200:1 run_judge.sh <archive> results-full.jsonl
#
# The archive has the code: git archive --format=tar.gz --prefix=memory-eval/ -o <archive> HEAD
#
# The job downloads everything else to a disk of its node, which needs 155 GB there: the packages, both models, and the
# data. The archive has the checksum of each of them. The disk is that of /tmp, or of the folder in SLURM_TMPDIR. The
# shared disk only gets a few files, in the folder in which the job was submitted:
#
#   judged-<model>.jsonl            one line for each answer, with the verdict and the thoughts behind it
#   judged.tar.gz                   both of them with the logs of the models, to download
#   memory-eval-judge-<job>.log     what the job says
#
# Both models judge every answer, one after the other. The labels of a person decide later which of them counts. If one
# fails, the other one still does its part. Submit the same command again to do what is missing.
#
# The log gets a line about every minute. If the log of a model does not grow for 15 minutes, the model is stuck and
# the job goes on without it.
#SBATCH --job-name=memory-eval-judge
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=memory-eval-judge-%j.log
set -euo pipefail
# Every program in the background gets a group, so that it can be stopped with all that it has started.
set -m

say() { echo "$(date +%T) $1"; }
fail() {
    say "$1" >&2
    exit 1
}

archive=${1:?name the archive with the code}
run=${2:?name the file with the whole run after the archive}
results=${SLURM_SUBMIT_DIR:-$PWD}
judges=(gpt-oss-120b gemma-4-31b)
cd "$results"
[ -f "$run" ] || fail "there is no $run in $results"

# A folder on this node. TMPDIR would be the one of the computer that sent the job.
here=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/memory-eval-XXXXXX")
mkdir "$here/bin" "$here/home" "$here/tmp" "$here/logs"
logs=$here/logs/${SLURM_JOB_ID:-local}

stop() { # process
    kill -- "-$1" 2> /dev/null || return 0
    sleep 5
    kill -KILL -- "-$1" 2> /dev/null || true
}
pack() {
    local files=(-C "$here" logs -C "$results")
    for judge in "${judges[@]}"; do
        [ ! -e "judged-$judge.jsonl" ] || files+=("judged-$judge.jsonl")
    done
    tar czf judged.tar.gz.new "${files[@]}" && mv judged.tar.gz.new judged.tar.gz &&
        say "download $results/judged.tar.gz"
}
finish() {
    for process in $(jobs -p); do
        stop "$process"
    done
    # What an earlier job has packed is kept, unless this one has taken it over.
    [ ! -e "$logs" ] || pack || say "could not pack the results" >&2
    rm -rf "${here:?}"
}
trap finish EXIT
# Comes three minutes before the time is up.
trap 'say "the time is up, submit the same command again to go on"; exit 143' TERM

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
free=$(df -Pk "$here" | awk 'NR == 2 { print int($4 / 1000000) }')
((free >= ${SPACE:-155})) || fail "this needs 155 GB on a disk of the node, and $here has $free GB"
tar xzf "$archive" -C "$here"
code=$here/memory-eval
[ ! -e judged.tar.gz ] || tar xzf judged.tar.gz -C "$here" logs
mkdir -p "$logs"
# shellcheck source=scripts/cluster/node.sh
. "$code/scripts/cluster/node.sh"
bring "${judges[@]}" longmemeval locomo

ended() { ! kill -0 "$1" 2> /dev/null; }
PATIENCE=${PATIENCE:-900}
missing=0
for judge in "${judges[@]}"; do
    log=$logs/$judge.log
    say "$judge is starting"
    "$here/server/bin/python" "$code/scripts/cluster/judge_answers.py" "$judge" "$here" "$run" "judged-$judge.jsonl" \
        > "$log" 2>&1 &
    process=$! problem=
    if ! follow "$process" "$log" "$judge" ended "$process"; then
        problem="is stuck: its log has stopped growing"
    elif ! wait "$process"; then
        problem="has failed:"
    fi
    if [ "$problem" ]; then
        say "$judge $problem" >&2
        tail -n 50 "$log" >&2
        missing=1
    else
        say "$judge has $(grep -o 'judged all .*' "$log" | tail -n 1)"
    fi
    stop "$process"
done
((missing == 0)) || fail "not everything is judged. Submit the same command again to do what is missing"
