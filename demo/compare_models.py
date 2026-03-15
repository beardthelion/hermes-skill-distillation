"""
compare_models.py — Before/after comparison for the hackathon demo.

Runs the same 10 held-out tasks on two models and prints a side-by-side table.

Usage:
    python demo/compare_models.py \\
        --baseline NousResearch/Hermes-4-14B \\
        --finetuned http://localhost:8000/v1::my-finetuned-model \\
        --tasks 10

The --finetuned argument accepts "base_url::model_name" format for local VLLM.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

# Add parent to path so we can import the environment
sys.path.insert(0, str(Path(__file__).parent.parent))

EVAL_TASKS = [
    "code-debug-001",
    "code-tests-001",
    "code-refactor-001",
    "file-ops-001",
    "file-ops-002",
    "sysadmin-001",
    "sysadmin-002",
    "data-001",
    "data-002",
    "web-extract-001",
]

SUMMARY_TEMPLATE = """
╔══════════════════════════════════════════════════════════════════╗
║          HERMES 4 — Before vs After Fine-tuning                  ║
╠══════════════════════════╦══════════════╦══════════════╦═════════╣
║ Task                     ║ Baseline     ║ Fine-tuned   ║ Delta   ║
╠══════════════════════════╬══════════════╬══════════════╬═════════╣
{rows}
╠══════════════════════════╬══════════════╬══════════════╬═════════╣
║ MEAN                     ║ {b_mean:>12.3f} ║ {f_mean:>12.3f} ║ {delta:>+7.3f} ║
╚══════════════════════════╩══════════════╩══════════════╩═════════╝
"""

ROW_TEMPLATE = "║ {task:<24} ║ {baseline:>12.3f} ║ {finetuned:>12.3f} ║ {delta:>+7.3f} ║"


async def run_eval(model_spec: str, task_ids: list[str]) -> dict[str, float]:
    """
    Run eval tasks against a model. Returns {task_id: score}.
    
    model_spec: "model_name" or "base_url::model_name"
    """
    from atroposlib.envs.server_handling.server_manager import APIServerConfig
    from environments.real_world_task_env.real_world_task_env import (
        RealWorldTaskEnv, RealWorldTaskEnvConfig
    )

    if "::" in model_spec:
        base_url, model_name = model_spec.split("::", 1)
    else:
        base_url = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
        model_name = model_spec

    env_config = RealWorldTaskEnvConfig(
        enabled_toolsets=["terminal", "file", "web"],
        terminal_backend="local",
        max_agent_turns=20,
        eval_task_ids=task_ids,
    )
    server_config = APIServerConfig(
        base_url=base_url,
        model_name=model_name,
        server_type="openai",
        health_check=False,
    )

    env = RealWorldTaskEnv(env_config, [server_config])
    await env.setup()

    results = await env.evaluate()
    return results.get("scores", {})


def print_comparison(baseline_scores: dict, finetuned_scores: dict):
    all_tasks = sorted(set(list(baseline_scores.keys()) + list(finetuned_scores.keys())))
    rows = []
    b_scores = []
    f_scores = []

    for task in all_tasks:
        b = baseline_scores.get(task, 0.0)
        f = finetuned_scores.get(task, 0.0)
        delta = f - b
        b_scores.append(b)
        f_scores.append(f)
        rows.append(ROW_TEMPLATE.format(
            task=task[:24],
            baseline=b,
            finetuned=f,
            delta=delta,
        ))

    b_mean = sum(b_scores) / len(b_scores) if b_scores else 0.0
    f_mean = sum(f_scores) / len(f_scores) if f_scores else 0.0

    print(SUMMARY_TEMPLATE.format(
        rows="\n".join(rows),
        b_mean=b_mean,
        f_mean=f_mean,
        delta=f_mean - b_mean,
    ))


async def main():
    parser = argparse.ArgumentParser(description="Compare baseline vs fine-tuned model")
    parser.add_argument("--baseline", default="NousResearch/Hermes-4-14B",
                        help="Baseline model (name or base_url::model_name)")
    parser.add_argument("--finetuned", required=True,
                        help="Fine-tuned model (name or base_url::model_name)")
    parser.add_argument("--tasks", type=int, default=10,
                        help="Number of eval tasks to run")
    parser.add_argument("--output", default="comparison_results.json",
                        help="Save raw scores to JSON")
    args = parser.parse_args()

    task_ids = EVAL_TASKS[:args.tasks]

    print(f"Running {len(task_ids)} tasks on baseline: {args.baseline}")
    baseline_scores = await run_eval(args.baseline, task_ids)

    print(f"\nRunning {len(task_ids)} tasks on fine-tuned: {args.finetuned}")
    finetuned_scores = await run_eval(args.finetuned, task_ids)

    print_comparison(baseline_scores, finetuned_scores)

    output = {
        "baseline_model": args.baseline,
        "finetuned_model": args.finetuned,
        "baseline_scores": baseline_scores,
        "finetuned_scores": finetuned_scores,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Raw scores saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
