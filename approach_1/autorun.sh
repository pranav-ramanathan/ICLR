#!/usr/bin/env bash
# autorun.sh — fixed-budget experiment runner for autoresearch-n3l
#
# Usage:
#   bash autorun.sh <n> [extra julia args...]
#
# Examples:
#   bash autorun.sh 11
#   bash autorun.sh 11 --alpha 12.0 --gamma 5.0
#   bash autorun.sh 11 --T 15.0 --dt 0.004
#
# Output goes to run.log. Key metric:
#   grep "Best violations:" run.log | tail -1
#   grep -E "Best violations:|SUCCESS|NO SOLUTION|traj/s" run.log | tail -5

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash autorun.sh <n> [extra julia args...]"
    exit 1
fi

N="$1"
shift

# Fixed budget: 9999 trajectories cap, 8 batches max = 8192 trajectories
# Keeps wall-clock bounded regardless of batch-size or architecture changes.
FIXED_ARGS="--R 9999 --max-batches 8"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JULIA_FILE="$SCRIPT_DIR/autoresearch_n3l.jl"

echo "=== autorun.sh: n=$N budget=$FIXED_ARGS extra=$* ==="
echo "=== started: $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
echo ""

# Time the run
START=$(date +%s)

julia --project="$SCRIPT_DIR" "$JULIA_FILE" "$N" $FIXED_ARGS "$@"
EXIT_CODE=$?

END=$(date +%s)
WALL=$((END - START))

echo ""
echo "=== finished: $(date -u '+%Y-%m-%dT%H:%M:%SZ') | wall=${WALL}s | exit=${EXIT_CODE} ==="
