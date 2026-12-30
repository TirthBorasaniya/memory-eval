# What the jobs on the cluster have in common. A job unpacks the archive to a disk of its node and sources this file.
# It has set these before:
#
#   here, code, logs    folders on the node: for everything, with the code, and for the logs of this job
#   free                how many GB there are on that disk
#   say, fail           print a line with the time, and end the job after that
#
# shellcheck shell=bash disable=SC2154

UV=https://github.com/astral-sh/uv/releases/download/0.13.0/uv-x86_64-unknown-linux-gnu.tar.gz
UV_SHA256=1468ebd5a5541121837c5a2817b9972ba6090fa6caa3d142620850a47fb75154

packages() { # name, folder of the project, options
    UV_PROJECT_ENVIRONMENT=$here/$1 uv sync --frozen --no-dev --project "$2" "${@:3}" > "$logs/$1-packages.log" 2>&1 || {
        tail -n 20 "$logs/$1-packages.log" >&2
        fail "cannot install the packages of the $1"
    }
    say "the packages of the $1 are here"
}

# Downloads uv, all packages, and some groups of files.toml, and checks each of them.
bring() { # groups
    say "downloading everything to $here, which has $free GB"
    curl --silent --show-error --fail --location --retry 5 --max-time 600 --output "$here/uv.tar.gz" "$UV" ||
        fail "this node cannot download uv from github.com"
    [ "$(sha256sum "$here/uv.tar.gz" | cut -d ' ' -f 1)" = "$UV_SHA256" ] || fail "uv is not the expected file"
    tar xzf "$here/uv.tar.gz" -C "$here/bin" --strip-components=1
    "$here/bin/uv" --version ||
        fail "programs cannot run from $here. Name another disk of the node with SLURM_TMPDIR"
    # The home folder is on the shared disk, and libraries keep things there.
    export HOME=$here/home PATH=$here/bin:$PATH TMPDIR=$here/tmp
    export XDG_CACHE_HOME=$here/cache HF_HOME=$here/hf FASTEMBED_CACHE_PATH=$here/words
    export UV_CACHE_DIR=$here/uv UV_PYTHON_INSTALL_DIR=$here/python
    export UV_PYTHON=3.13.16 UV_PYTHON_PREFERENCE=only-managed

    # The memories do not share an environment with vLLM, whose packages they could replace. The code itself is not
    # installed, because that would download tools to build it, and nothing would check those.
    packages client "$code" --extra mem0 --extra served --no-install-project
    export PYTHONPATH=$code/src
    "$here/client/bin/python" "$code/scripts/cluster/fetch.py" "$here" "$@" &
    local fetching=$!
    packages server "$code/scripts/cluster/server"
    wait $fetching || fail "cannot download the models and the data"

    export HF_HUB_OFFLINE=1
    # See check_models.sh for these two.
    export VLLM_USE_FLASHINFER_SAMPLER=0
    if ! command -v nvcc > /dev/null; then
        export VLLM_USE_DEEP_GEMM=0
    fi
}

# Waits for a program in the background, and shows the last line of its log every minute. Returns 1 if the program has
# ended before, and 2 if it is stuck, which means that its log does not grow any more.
follow() { # process, log, what it is doing, command that succeeds when the waiting is over
    local size=0 grown=$SECONDS told=$SECONDS
    # The program may not have made it yet.
    touch "$2"
    until "${@:4}"; do
        kill -0 "$1" 2> /dev/null || return 1
        if [ "$(wc -c < "$2")" -ne "$size" ]; then
            size=$(wc -c < "$2")
            grown=$SECONDS
        fi
        ((SECONDS - grown < ${PATIENCE:-1800})) || return 2
        if ((SECONDS - told >= ${EVERY:-60})); then
            told=$SECONDS
            say "$3: $(tr '\r' '\n' < "$2" | tail -n 1 | cut -c 1-150)"
        fi
        sleep 2
    done
}
