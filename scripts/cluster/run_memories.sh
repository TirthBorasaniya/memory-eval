#!/bin/bash
# Runs every memory on made-up users, LongMemEval, and LoCoMo, on one GPU of a SLURM cluster.
#
# It uses the folder of check_models.sh, with the vLLM and the first model in it, so that one has to pass before.
#
#   job=$(sbatch --parsable --partition=<without GPU> --mem=16G --time=01:00:00 \
#       scripts/cluster/run_memories.sh prepare <folder>)
#   sbatch --dependency=afterok:$job --partition=<with GPU> --gres=gpu:h200:1 \
#       scripts/cluster/run_memories.sh run <folder> small
#   bash scripts/cluster/run_memories.sh pack <folder> small
#
# "small" shows that everything works, and how fast. "full" is the real run. "small full" loads the models once for
# both, and does not start the second if something failed in the first. Results go to campaign-<plan>.jsonl, one line
# for each finished part. If a job is stopped or a part fails, submit the same command again: it does what is missing.
# That needs the same kind of GPU, because all results in one file have to come from the same one.
#
# The log gets a line about every minute. As long as the numbers in it change, the job is slow and not stuck. If
# nothing moves for 10 to 30 minutes, depending on the step, it says so and ends by itself. "pack" puts the results, the
# logs, and the replies of the model into memory-eval-<plan>.tar.gz, also after a job that failed.
#SBATCH --job-name=memory-eval-run
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=memory-eval-run-%j.log
set -euo pipefail

fail() {
    echo "$(date +%T) $1" >&2
    exit 1
}

step=${1:?say prepare, run, or pack}
work=${2:?name the folder of check_models.sh}
shift 2
[ -x "$work/venv/bin/vllm" ] || fail "$work is not the folder of check_models.sh"
[ "$step" = prepare ] || [ $# -gt 0 ] || fail "say small or full after the folder"
for plan; do
    [[ $plan =~ ^(small|full)$ ]] || fail "$plan is neither small nor full"
done
repo=${SLURM_SUBMIT_DIR:-$PWD}
client=$work/client

if [ "$step" = pack ]; then
    cd "$repo"
    shopt -s nullglob
    files=(campaign-"$1".jsonl* memory-eval-*.log check-models-*.jsonl)
    [ ! -d "$work/replies/$1" ] || files+=(-C "$work/replies" "$1")
    # 1 means that a log grew at that moment.
    tar czf "memory-eval-$1.tar.gz" "${files[@]}" || [ $? = 1 ]
    ls -lh "$repo/memory-eval-$1.tar.gz"
    exit
fi

export UV_CACHE_DIR=$work/uv-cache UV_PYTHON_INSTALL_DIR=$work/python HF_HOME=$work/hf XDG_CACHE_HOME=$work/cache
export FASTEMBED_CACHE_PATH=$work/fastembed
fetch() { "$client/bin/python" "$repo/scripts/cluster/fetch.py" "$work" "$@"; }
if [ "$step" = prepare ]; then
    command -v uv > /dev/null || fail "install uv first: https://docs.astral.sh/uv/"
    # The memories do not share an environment with vLLM, whose packages they could replace.
    (cd "$repo" && UV_PROJECT_ENVIRONMENT=$client uv sync --locked --no-dev --extra mem0 --extra served)
    fetch words
else
    export HF_HUB_OFFLINE=1
fi
embedder=$(fetch embedder)
reader=$(fetch reader)
longmemeval=$(fetch longmemeval)
locomo=$(fetch locomo)

# A folder on this node for models, sockets, and stores. TMPDIR would be the one of the computer that sent the job.
here=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/memory-eval-XXXXXX")
trap 'kill $(jobs -p) 2> /dev/null || true; rm -rf "${here:?}"' EXIT
export TMPDIR=$here

campaign() { # plan, description of the models, output, options
    "$client/bin/memory-eval" campaign --plan "$1" --about "$2" --output "$3" --sockets "$here" \
        --tokenizer "$reader/tokenizer.json" --longmemeval "$longmemeval" --locomo "$locomo" \
        --replies "$work/replies/$1" --workers "${WORKERS:-48}" "${@:4}"
}

if [ "$step" = prepare ]; then
    # What is wrong with the packages or the files should come up here, and not on the GPU.
    campaign small <(echo '{}') "$here/none.jsonl" --dry-run
    exit
fi

# See check_models.sh for these two.
export VLLM_USE_FLASHINFER_SAMPLER=0
if ! command -v nvcc > /dev/null; then
    export VLLM_USE_DEEP_GEMM=0
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$work/venv/bin/python" "$repo/scripts/cluster/fetch.py" --about > "$here/about.json"
for plan; do
    campaign "$plan" "$here/about.json" "$repo/campaign-$plan.jsonl" --dry-run
done

# From the shared disk, one start has taken 47 minutes. From this node it can be repeated if an option is refused.
mkdir "$here/models"
models=$("$client/bin/python" "$repo/scripts/cluster/local_copy.py" "$here/models" "$embedder" "$reader")
{ read -r embedder && read -r reader; } <<< "$models"

serve() { # name, folder of the model, options
    local name=$1 log=$repo/memory-eval-$1-${SLURM_JOB_ID:-local}.log
    local size=0 grown=$SECONDS told=$SECONDS
    # A server that failed before leaves its socket behind, which would stop the next one.
    rm -f "${here:?}/${name:?}"
    "$work/venv/bin/vllm" serve "$2" --served-model-name "$name" --uds "$here/$name" \
        --disable-uvicorn-access-log --safetensors-load-strategy prefetch "${@:3}" > "$log" 2>&1 &
    local process=$!
    until curl --silent --fail --max-time 10 --unix-socket "$here/$name" http://localhost/health > /dev/null; do
        if ! kill -0 "$process" 2> /dev/null; then
            echo "the $name did not start:" >&2
            tail -n 50 "$log" >&2
            return 1
        fi
        if [ "$(wc -c < "$log")" -ne "$size" ]; then
            size=$(wc -c < "$log")
            grown=$SECONDS
        fi
        # Without a copy on this node, a single file of the model can take a quarter of an hour.
        ((SECONDS - grown < ${PATIENCE:-1800})) || fail "the $name is stuck: its log has stopped growing"
        if ((SECONDS - told >= ${EVERY:-60})); then
            told=$SECONDS
            echo "$(date +%T) starting the $name: $(tr '\r' '\n' < "$log" | tail -n 1 | cut -c 1-150)"
        fi
        sleep 2
    done
    echo "$(date +%T) the $name is ready"
}

# One after the other, because each one measures how much memory is free. The first needs little.
serve embedder "$embedder" --runner pooling --max-model-len 8192 --gpu-memory-utilization 0.08
options=(--language-model-only --max-model-len 200000 --gpu-memory-utilization 0.85 --seed 0
    --enable-prefix-caching --enable-prompt-tokens-details)
# Three of four layers of this model can only continue at the end of an earlier prompt, rounded down to a block. With
# the usual 16 tokens, that is within the question, so nothing would be reused for the next question about a memory.
serve reader "$reader" "${options[@]}" --mamba-block-size 512 || serve reader "$reader" "${options[@]}"
# The weights are on the GPU now, and others on this node may need the space.
rm -f "${here:?}"/models/*/*.safetensors

# Many processes run at once, so each one gets a single thread.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
for plan; do
    campaign "$plan" "$here/about.json" "$repo/campaign-$plan.jsonl"
done
