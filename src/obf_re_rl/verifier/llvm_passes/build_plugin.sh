#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Builds the LLVM-18 New-Pass-Manager obfuscation plugin (libObfPass.so).
#
# Usage:
#   ./build_plugin.sh [OUTPUT_PATH]
#
# Defaults to /opt/obf/libObfPass.so when /opt/obf is writable, otherwise
# places libObfPass.so alongside this script.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/ObfPassPlugin.cpp"

if [ "${1:-}" != "" ]; then
  OUT="$1"
elif [ -n "${OBF_PASS_PLUGIN_OUT:-}" ]; then
  OUT="${OBF_PASS_PLUGIN_OUT}"
else
  OUT="${SCRIPT_DIR}/libObfPass.so"
fi

LLVM_CONFIG="${LLVM_CONFIG:-$(command -v llvm-config-18 || command -v llvm-config || true)}"
if [ -z "${LLVM_CONFIG}" ]; then
  echo "error: llvm-config-18 (llvm-18-dev) not found in PATH" >&2
  exit 1
fi

CXX="${CXX:-$(command -v clang++-18 || command -v clang++ || command -v g++ || true)}"
if [ -z "${CXX}" ]; then
  echo "error: clang++ or g++ not found in PATH" >&2
  exit 1
fi

mkdir -p "$(dirname "${OUT}")"

# shellcheck disable=SC2046
"${CXX}" -O2 -shared -fPIC \
  -Wall -Wextra -Wno-unused-parameter \
  $("${LLVM_CONFIG}" --cxxflags) \
  "${SRC}" -o "${OUT}"

chmod 0755 "${OUT}"
echo "Built LLVM-18 obfuscation pass plugin: ${OUT}"
