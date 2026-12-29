#!/bin/bash
# Checks that the models run on a SLURM cluster with NVIDIA driver 570, whose newest CUDA is 12.8.
#
#   job=$(sbatch --parsable --partition=<without GPU> scripts/cluster/check_models.sh prepare <folder>)
#   sbatch --dependency=afterok:$job --partition=<with GPU> --gres=gpu:h200:1 \
#       scripts/cluster/check_models.sh check <folder>
#
# Partitions and GPUs are named on the command line, because they differ between clusters. The folder needs about
# 120 GB: 15 for the packages and 103 for the two models. Everything in it can be made again. The first job can be
# submitted again and goes on where it stopped.
#
# To check one model only, write qwen or gpt-oss after the folder. The second job adds a line to
# check-models-<job>.jsonl after every step, and the reason if a model fails.
#SBATCH --job-name=memory-eval-check
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=memory-eval-check-%j.log
set -euo pipefail

step=${1:?say prepare or check}
work=${2:?name a folder with 120 GB of space}
shift 2
repo=${SLURM_SUBMIT_DIR:-$PWD}
script=$repo/scripts/cluster/check_models.py
python=$work/venv/bin/python
export UV_CACHE_DIR=$work/uv-cache UV_PYTHON_INSTALL_DIR=$work/python HF_HOME=$work/hf XDG_CACHE_HOME=$work/cache
export PYTHONPATH=$repo/src

if [ "$step" = prepare ]; then
    command -v uv > /dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
    [ -x "$python" ] || uv venv --python 3.13 "$work/venv"
    # The usual vLLM package needs CUDA 13 and with it driver 580. This one is built for CUDA 12.9, and NVIDIA
    # supports all of CUDA 12 from driver 525 on. torchcodec is only for audio and video, and has no build for
    # CUDA 12.
    vllm=https://github.com/vllm-project/vllm/releases/download/v0.32.0
    vllm=$vllm/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
    echo "torchcodec ; sys_platform == 'never'" > "$work/overrides.txt"
    uv pip install --python "$python" --overrides "$work/overrides.txt" --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu129 "vllm @ $vllm"
    "$python" "$script" --download "$@"
    exit
fi

export HF_HUB_OFFLINE=1
# vLLM tries out its sampler when it starts. The one from FlashInfer is compiled at that moment, with nvcc and
# ninja, and stops everything if one of them is missing. The check takes the most likely token and needs no sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
# On an H200, FP8 models use DeepGEMM, which compiles with nvcc at run time. Without nvcc, vLLM has other code.
if ! command -v nvcc > /dev/null; then
    export VLLM_USE_DEEP_GEMM=0
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$python" "$script" "$repo/check-models-${SLURM_JOB_ID:-local}.jsonl" "$@"
