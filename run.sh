#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <input_directory> <output_directory>"
  exit 2
fi
make
exec ./build/sobel_batch "$1" "$2"
