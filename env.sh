# source this: . env.sh
cd "$(dirname "${BASH_SOURCE[0]}")"
export LD_LIBRARY_PATH=$PWD/.syslibs/usr/lib/aarch64-linux-gnu/openblas-pthread:$PWD/.syslibs/usr/lib/aarch64-linux-gnu:$LD_LIBRARY_PATH
export PATH=/usr/local/cuda/bin:$PATH
. .venv/bin/activate
