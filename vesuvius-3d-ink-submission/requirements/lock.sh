#!/bin/sh
# Regenerate the hashed environments from the exact pins in pyproject.toml.
# Needs uv (https://docs.astral.sh/uv/). Run from the repository root:  sh requirements/lock.sh
#
#   requirements/cpu.txt   PyTorch without CUDA: CI, laptops, CPU-only checks
#   requirements/cuda.txt  PyTorch built for CUDA 12.6: GPU machines
#
# Both target Linux x86-64 and Python 3.12. Every package is pinned with its SHA-256 hashes, so
#   pip install --require-hashes --no-deps -r requirements/cpu.txt
# installs exactly these files or fails.
#
# The resolver is pinned too: the locks were made with uv 0.11.32, and another version may resolve
# differently. PyPI and the PyTorch index are both searched for the best match, because the PyTorch
# index mirrors only some packages; every pin is exact and hashed, so a rerun cannot change a file
# silently, only show up as a diff to review.
set -eu

UV_VERSION=0.11.32
found=$(uv --version | cut -d' ' -f2)
if [ "$found" != "$UV_VERSION" ]; then
  echo "requirements/lock.sh needs uv $UV_VERSION (found $found): pip install uv==$UV_VERSION" >&2
  exit 1
fi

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
