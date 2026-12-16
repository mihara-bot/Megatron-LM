#!/usr/bin/env bash
# Polaris, from a Megatron environment. No arguments only previews the graph.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
joint=(python -m data_mixing.r2_anneal --experiment joint)
if (( $# == 0 )); then set -- --dry-run; fi
if (( $# == 1 )); then
    case "$1" in
        --dry-run|--check-spacing) exec "${joint[@]}" "$1" ;;
        --submit)
            "${joint[@]}" --check-spacing
            exec "${joint[@]}"
            ;;
    esac
fi
echo "usage: bash data_mixing/r2_joint.sh [--dry-run|--check-spacing|--submit]" >&2
exit 2
