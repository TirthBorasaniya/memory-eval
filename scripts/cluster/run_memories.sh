#!/bin/bash
# Runs every memory on made-up users, LongMemEval, and LoCoMo, on one GPU of a SLURM cluster.
#
# It uses the folder of check_models.sh, with the vLLM and the first model in it, so that one has to pass before.
#
#   job=$(sbatch --parsable --partition=<without GPU> scripts/cluster/run_memories.sh prepare <folder>)
#   sbatch --dependency=afterok:$job --partition=<with GPU> --gres=gpu:h200:1 \
#       scripts/cluster/run_memories.sh run <folder> small
#
# "small" only shows that everything works. "full" is the real run. Results go to campaign-<plan>.jsonl, one line for
# each finished part. If a job is stopped or a part fails, submit the same command again: it does what is missing.
# That needs the same kind of GPU, because all results in one file have to come from the same one.
#SBATCH --job-name=memory-eval-run
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=07:55:00
#SBATCH --output=memory-eval-run-%j.log
set -euo pipefail

step=${1:?say prepare or run}
work=${2:?name the folder of check_models.sh}
repo=${SLURM_SUBMIT_DIR:-$PWD}
client=$work/client
export UV_CACHE_DIR=$work/uv-cache UV_PYTHON_INSTALL_DIR=$work/python HF_HOME=$work/hf XDG_CACHE_HOME=$work/cache
export FASTEMBED_CACHE_PATH=$work/fastembed

fetch() { "$client/bin/python" "$repo/scripts/cluster/fetch.py" "$work" "$@"; }

if [ "$step" = prepare ]; then
    command -v uv > /dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
    # The memories do not share an environment with vLLM, whose packages they could replace.
    (cd "$repo" && UV_PROJECT_ENVIRONMENT=$client uv sync --locked --no-dev --extra mem0 --extra served)
    fetch reader embedder longmemeval locomo words
    exit
fi

plan=${3:?say small or full}
export HF_HUB_OFFLINE=1
# See check_models.sh for these two.
export VLLM_USE_FLASHINFER_SAMPLER=0
if ! command -v nvcc > /dev/null; then
    export VLLM_USE_DEEP_GEMM=0
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Socket files on this node. Somebody else could already listen at a port.
sockets=$(mktemp -d "${TMPDIR:-/tmp}/memory-eval-XXXXXX")
trap 'kill $(jobs -p) 2> /dev/null || true; rm -rf "$sockets"' EXIT

serve() { # name, folder of the model, options
    local name=$1 log=$repo/memory-eval-$1-${SLURM_JOB_ID:-local}.log
    # A server that failed before leaves its socket behind, which would stop the next one.
    rm -f "$sockets/$name"
    "$work/venv/bin/vllm" serve "$2" --served-model-name "$name" --uds "$sockets/$name" \
        --disable-uvicorn-access-log "${@:3}" > "$log" 2>&1 &
    local process=$!
    until curl --silent --fail --unix-socket "$sockets/$name" http://localhost/health > /dev/null; do
        if ! kill -0 "$process" 2> /dev/null; then
            echo "the $name did not start:" >&2
            tail -n 50 "$log" >&2
            return 1
        fi
        sleep 2
    done
    echo "$(date +%T) the $name is ready"
}

embedder=$(fetch embedder)
reader=$(fetch reader)
longmemeval=$(fetch longmemeval)
locomo=$(fetch locomo)
# One after the other, because each one measures how much memory is free. The first needs little.
serve embedder "$embedder" --runner pooling --max-model-len 8192 --gpu-memory-utilization 0.08
options=(--language-model-only --max-model-len 200000 --gpu-memory-utilization 0.85 --seed 0
    --enable-prefix-caching --enable-prompt-tokens-details)
# Three of four layers of this model can only continue at the end of an earlier prompt, rounded down to a block. With
# the usual 16 tokens, that is within the question, so nothing would be reused for the next question about a memory.
serve reader "$reader" "${options[@]}" --mamba-block-size 512 || serve reader "$reader" "${options[@]}"

"$work/venv/bin/python" "$repo/scripts/cluster/fetch.py" --about > "$sockets/about.json"
# Many processes run at once, so each one gets a single thread.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$client/bin/memory-eval" campaign \
    --plan "$plan" \
    --sockets "$sockets" \
    --tokenizer "$reader/tokenizer.json" \
    --about "$sockets/about.json" \
    --longmemeval "$longmemeval" \
    --locomo "$locomo" \
    --replies "$work/replies" \
    --output "$repo/campaign-$plan.jsonl" \
    --workers "${WORKERS:-32}"
