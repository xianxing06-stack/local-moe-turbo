#!/usr/bin/env bash
# Builds the custom mixed-precision `Inkling-2-Mini-Base-6GB-Turbo.gguf` (~9.60 GiB, 3.16 BPW)
# engineered for low-VRAM (6GB+) GPUs and 16GB+ system RAM (verified via llama-quantize --dry-run).
#
# Usage:
#   ./tools/quantize_base_6gb_turbo.sh INPUT_BF16.gguf [OUTPUT.gguf] [IMATRIX.gguf] [--dry-run]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_MODEL="${1:?Usage: $0 INPUT_BF16.gguf [OUTPUT.gguf] [IMATRIX.gguf] [--dry-run]}"
OUTPUT_MODEL="${2:-$REPO_ROOT/models/Inkling-2-Mini-Base-6GB-Turbo.gguf}"
IMATRIX="${3:-}"
EXTRA_FLAGS=("${@:4}")

QUANT_BIN=""
for cand in \
    "$REPO_ROOT/build-llama-cuda/bin/llama-quantize" \
    "$REPO_ROOT/build-llama-cpu/bin/llama-quantize"; do
    if [[ -x "$cand" ]]; then
        QUANT_BIN="$cand"
        break
    fi
done
if [[ -z "$QUANT_BIN" ]]; then
    echo "ERROR: llama-quantize not found in build-llama-cuda or build-llama-cpu." >&2
    exit 1
fi

ARGS=()
if [[ -n "$IMATRIX" && "$IMATRIX" != "--dry-run" && "$IMATRIX" != "--allow-requantize" ]]; then
    ARGS+=(--imatrix "$IMATRIX")
elif [[ -n "$IMATRIX" ]]; then
    ARGS+=("$IMATRIX")
fi
if (( ${#EXTRA_FLAGS[@]} > 0 )); then
    ARGS+=("${EXTRA_FLAGS[@]}")
fi

exec "$QUANT_BIN" \
    "${ARGS[@]}" \
    --output-tensor-type q5_k \
    --token-embedding-type q8_0 \
    --tensor-type "attn_.*=q8_0" \
    --tensor-type 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_down_exps=q2_0' \
    --tensor-type 'blk\.(6|7|8|9|10|11|12|13|14|15|16|17)\.ffn_down_exps=iq4_nl' \
    --tensor-type "ffn_gate_up_exps=iq2_s" \
    --tensor-type "ffn_gate_exps=iq2_s" \
    --tensor-type "ffn_up_exps=iq2_s" \
    "$INPUT_MODEL" \
    "$OUTPUT_MODEL" \
    IQ2_S \
    "$(nproc 2>/dev/null || echo 8)"
