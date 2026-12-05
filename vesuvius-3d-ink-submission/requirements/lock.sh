#!/bin/sh
# Regenerate the hashed environments from the exact pins in pyproject.toml.
# Needs uv (https://docs.astral.sh/uv/). Run from the repository root:  sh requirements/lock.sh
#
#   requirements/cpu.txt   PyTorch without CUDA: CI, laptops, CPU-only checks
#   requirements/cuda.txt  PyTorch built for CUDA 12.6: GPU machines
#
# Both target Linux x86-64 and Python 3.12. Every package is pinned with its SHA-256 hashes, so
#   pip install --require-hashes --no-deps -r requirements/<variant>.txt
# installs exactly these files or fails.
set -eu

lock() {
  uv pip compile pyproject.toml --extra build --extra test \
    --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
    --generate-hashes --emit-index-url --index-strategy unsafe-best-match \
    --extra-index-url "$1" -o "$2"
}

lock https://download.pytorch.org/whl/cpu requirements/cpu.txt
lock https://download.pytorch.org/whl/cu126 requirements/cuda.txt

grep -q '^torch==[0-9.]*+cpu ' requirements/cpu.txt
grep -q '^torch==[0-9.]*+cu126 ' requirements/cuda.txt
echo "locks written: requirements/cpu.txt requirements/cuda.txt"
