#!/usr/bin/env bash
# Reproducible end-to-end orchestration for Project 1 (ManiSkill3 x Pi0.5 Pipeline).
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MS_ASSET_DIR="${MS_ASSET_DIR:-$HOME/.maniskill}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RLINF_ROOT="${RLINF_ROOT:-$HOME/embodied_intern_proj/RLinf}"
PY="${RLINF_ROOT}/.venv/bin/python"
SFT_MODEL="${SFT_MODEL:-$HOME/embodied_intern_proj/models/RLinf-Pi05-ManiSkill-25Main-SFT}"

echo "=== [Step 0] GPU + Headless ManiSkill3 Smoke Test ==="
"$PY" "$ROOT/scripts/00_env_smoke_test.py" "$ROOT"

echo "=== [Step 1] Unit & Integration Tests ==="
cd "$ROOT"
"$PY" -m pytest -q tests/

echo "=== [Step 2] Baseline Eval (ID + OOD) ==="
"$PY" "$ROOT/scripts/02_eval_suite.py" \
  --model-path "$SFT_MODEL" \
  --label "official_sft_base" \
  --out-json "$ROOT/results/eval_official_sft.json" \
  --compare-json "$ROOT/results/eval_comparison.json" \
  --num-envs 32 --num-steps 4 --save-videos --save-replays

echo "=== [Step 3] Done! See scripts/01..07 for data QC, SFT comparison, RL, and server benchmarks. ==="
