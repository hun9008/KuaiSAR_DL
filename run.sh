#!/usr/bin/env bash
set -euo pipefail
umask 002

if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="$PYTHON_BIN"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  python_bin="$CONDA_PREFIX/bin/python"
elif [[ -x .venv/bin/python ]]; then
  python_bin=".venv/bin/python"
else
  python_bin="python"
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 {download|prepare|ctr|member1|member2|search|member3|member4|end30|aggregate} [args...]" >&2
  exit 2
fi

command_name="$1"
shift

# Search and END30 are fresh-run commands: completed metrics from an older run
# must never cause one of the six baselines to be skipped.
fresh_args=()
resume_removed=0
for arg in "$@"; do
  if [[ "$arg" == "--resume" ]]; then
    resume_removed=1
  else
    fresh_args+=("$arg")
  fi
done

case "$command_name" in
  download) scripts/download_data.sh "$@" ;;
  prepare) "$python_bin" scripts/prepare_data.py "$@" ;;
  ctr) "$python_bin" scripts/run_assignment.py --config configs/ctr_click.json "$@" ;;
  member1) "$python_bin" scripts/run_assignment.py --config configs/member1_like.json "$@" ;;
  member2|search)
    if (( resume_removed )); then
      echo "[INFO] Ignoring --resume: Search/END30 always rerun all six models." >&2
    fi
    "$python_bin" scripts/run_assignment.py --config configs/member2_search.json "${fresh_args[@]}"
    "$python_bin" scripts/run_assignment.py --config configs/end_30m.json "${fresh_args[@]}"
    ;;
  member3) "$python_bin" scripts/run_assignment.py --config configs/member3_follow.json "$@" ;;
  member4) "$python_bin" scripts/run_assignment.py --config configs/member4_share.json "$@" ;;
  end30)
    if (( resume_removed )); then
      echo "[INFO] Ignoring --resume: END30 always reruns all six models." >&2
    fi
    "$python_bin" scripts/run_assignment.py --config configs/end_30m.json "${fresh_args[@]}"
    ;;
  aggregate) "$python_bin" scripts/aggregate_results.py "$@" ;;
  *) echo "Unknown command: $command_name" >&2; exit 2 ;;
esac
