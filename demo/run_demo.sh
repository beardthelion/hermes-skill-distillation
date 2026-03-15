#!/bin/bash
# ============================================================
# Hermes Agent Hackathon — Skill Distillation Demo
# ============================================================
# Runs the full pipeline:
#   1. Generate 50 training trajectories (process mode)
#   2. Print trajectory stats
#   3. Compare baseline vs fine-tuned (if FINETUNED_MODEL is set)
#
# Usage:
#   OPENROUTER_API_KEY=sk-or-... bash demo/run_demo.sh
#   FINETUNED_MODEL="http://localhost:8000/v1::my-model" bash demo/run_demo.sh

set -e

BASELINE="${BASELINE_MODEL:-NousResearch/Hermes-4-14B}"
OUTPUT="trajectories.jsonl"
DEMO_DIR="$(dirname "$0")"
ROOT="$(cd "$DEMO_DIR/.." && pwd)"
ENV="$ROOT/environments/real_world_task_env"

echo "╔══════════════════════════════════════════════════╗"
echo "║   Hermes Skill Distillation Pipeline — Demo      ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "Baseline model: $BASELINE"
echo "Output: $OUTPUT"
echo ""

# ── Step 1: Generate trajectories ──────────────────────────
echo "▶ Step 1: Generating training trajectories..."
python "$ENV/real_world_task_env.py" process \
    --config "$ENV/default.yaml" \
    --env.data_path_to_save_groups "$OUTPUT" \
    --openai.model_name "$BASELINE" \
    --env.difficulties '["easy", "medium"]' \
    --env.shuffle true

echo ""
echo "▶ Trajectory stats:"
if [ -f "$OUTPUT" ]; then
    TOTAL=$(wc -l < "$OUTPUT")
    echo "  Total trajectories: $TOTAL"
    python3 -c "
import json, sys
scores = []
with open('$OUTPUT') as f:
    for line in f:
        try:
            d = json.loads(line)
            if 'reward' in d: scores.append(d['reward'])
        except: pass
if scores:
    print(f'  Mean reward: {sum(scores)/len(scores):.3f}')
    print(f'  Min reward:  {min(scores):.3f}')
    print(f'  Max reward:  {max(scores):.3f}')
    high = sum(1 for s in scores if s >= 0.7)
    print(f'  High quality (>=0.7): {high}/{len(scores)} ({100*high//len(scores)}%)')
"
fi

# ── Step 2: Before/after comparison (optional) ─────────────
if [ -n "$FINETUNED_MODEL" ]; then
    echo ""
    echo "▶ Step 2: Before/After comparison..."
    python "$DEMO_DIR/compare_models.py" \
        --baseline "$BASELINE" \
        --finetuned "$FINETUNED_MODEL" \
        --tasks 10 \
        --output comparison_results.json
else
    echo ""
    echo "ℹ  Skipping comparison (set FINETUNED_MODEL=base_url::model_name to enable)"
    echo "   Example: FINETUNED_MODEL='http://localhost:8000/v1::my-finetuned' bash demo/run_demo.sh"
fi

echo ""
echo "✓ Done. Trajectories saved to: $OUTPUT"
