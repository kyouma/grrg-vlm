#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:---cpu}"
[[ $# -le 1 && ( "$mode" == --cpu || "$mode" == --gpu ) ]] || { echo 'Usage: bash scripts/setup_envs.sh [--cpu|--gpu]' >&2; exit 2; }
if [[ "$mode" == --gpu ]]; then
  docker build -t "${CXR_RUNTIME_IMAGE:-cxr-diagnosis-runtime}" "$root"
  exit 0
fi
command -v uv >/dev/null || { echo 'Install uv separately: https://docs.astral.sh/uv/' >&2; exit 2; }
name=cpu
[[ "$mode" != --gpu ]] || name=runtime
[[ ! -e "$root/.venvs/$name" ]] || { echo "Refusing to overwrite .venvs/$name" >&2; exit 2; }
uv venv --python 3.12 --seed "$root/.venvs/$name"
req=cpu
[[ "$mode" != --gpu ]] || req=runtime
uv pip install --python "$root/.venvs/$name/bin/python" --torch-backend cu129 -r "$root/requirements/$req.txt"
uv pip check --python "$root/.venvs/$name/bin/python"
echo "Ready: .venvs/$name/bin/python"
