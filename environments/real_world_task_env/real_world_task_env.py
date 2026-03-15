"""
RealWorldTaskEnv — Hermes Agent Hackathon submission.

A Hermes RL environment that generates agentic training trajectories
from real-world tasks: coding, web research, file ops, sysadmin, data analysis.

Usage:
    # Generate SFT data
    python real_world_task_env.py process \\
        --env.data_path_to_save_groups trajectories.jsonl \\
        --openai.model_name NousResearch/Hermes-4-14B

    # Live RL training
    run-api &
    python real_world_task_env.py serve \\
        --openai.model_name NousResearch/Hermes-4-14B

    # Evaluate
    python real_world_task_env.py evaluate \\
        --config default.yaml \\
        --openai.model_name NousResearch/Hermes-4-14B
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from atroposlib.envs.server_handling.server_manager import APIServerConfig

try:
    from environments.hermes_base_env import HermesAgentBaseEnv, HermesAgentEnvConfig
    from environments.agent_loop import AgentResult
    from environments.tool_context import ToolContext
except ImportError:
    # Allow running outside the hermes-agent repo for standalone dev
    raise ImportError(
        "This environment must run inside the hermes-agent repo. "
        "Install with: pip install git+https://github.com/NousResearch/hermes-agent.git"
    )

from judge_prompt import build_judge_prompt, summarise_conversation

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TASKS_FILE = Path(__file__).parent / "tasks.json"

SYSTEM_PROMPT = """You are a capable AI assistant with access to terminal, file, and web tools.
Complete the given task thoroughly and efficiently.
Always verify your work before finishing — run scripts, check output, confirm files exist.
If you hit an error, diagnose and fix it rather than giving up."""


class RealWorldTaskEnvConfig(HermesAgentEnvConfig):
    categories: list[str] = field(
        default_factory=lambda: ["coding", "web_research", "file_ops", "sysadmin", "data_analysis"]
    )
    difficulties: list[str] = field(
        default_factory=lambda: ["easy", "medium", "hard"]
    )
    shuffle: bool = True
    seed: int = 42
    eval_task_ids: list[str] = field(
        default_factory=lambda: [
            "code-debug-001", "code-tests-001", "file-ops-001",
            "sysadmin-002", "data-001",
        ]
    )
    # Reward weights (must sum to 1.0)
    weight_completion: float = 0.6
    weight_efficiency: float = 0.2
    weight_recovery: float = 0.2
    # Judge model for open-ended tasks
    judge_model: Optional[str] = None  # defaults to same model as agent


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class RealWorldTaskEnv(HermesAgentBaseEnv):
    name = "real-world-tasks"
    env_config_cls = RealWorldTaskEnvConfig

    @classmethod
    def config_init(cls) -> tuple[RealWorldTaskEnvConfig, list[APIServerConfig]]:
        env_config = RealWorldTaskEnvConfig(
            enabled_toolsets=["terminal", "file", "web"],
            terminal_backend="local",
            max_agent_turns=20,
            agent_temperature=0.7,
            system_prompt=SYSTEM_PROMPT,
            tool_call_parser="hermes",
        )
        server_configs = [
            APIServerConfig(
                base_url=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                model_name=os.environ.get("MODEL_NAME", "NousResearch/Hermes-4-14B"),
                server_type="openai",
                health_check=False,
            )
        ]
        return env_config, server_configs

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def setup(self):
        with open(TASKS_FILE) as f:
            all_tasks = json.load(f)

        # Filter by category and difficulty
        self.tasks = [
            t for t in all_tasks
            if t["category"] in self.env_config.categories
            and t["difficulty"] in self.env_config.difficulties
        ]

        if self.env_config.shuffle:
            rng = random.Random(self.env_config.seed)
            rng.shuffle(self.tasks)

        self._iter = 0
        self._eval_tasks = [
            t for t in all_tasks
            if t["id"] in self.env_config.eval_task_ids
        ]

        print(f"[RealWorldTaskEnv] Loaded {len(self.tasks)} tasks")
        print(f"  Categories: {self.env_config.categories}")
        print(f"  Difficulties: {self.env_config.difficulties}")

    async def get_next_item(self) -> dict:
        task = self.tasks[self._iter % len(self.tasks)]
        self._iter += 1
        return task

    def format_prompt(self, task: dict) -> str:
        return task["instruction"]

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    async def compute_reward(
        self,
        task: dict,
        result: AgentResult,
        ctx: ToolContext,
    ) -> float:
        """
        Three-component reward:
          completion (0.6) — verified via ToolContext or judge model
          efficiency  (0.2) — turns used vs expected
          recovery    (0.2) — LLM judge on error handling
        """
        completion = await self._score_completion(task, result, ctx)
        efficiency = self._score_efficiency(task, result)
        recovery = await self._score_recovery(task, result)

        reward = (
            self.env_config.weight_completion * completion
            + self.env_config.weight_efficiency * efficiency
            + self.env_config.weight_recovery * recovery
        )

        print(
            f"  [reward] task={task['id']} "
            f"completion={completion:.2f} efficiency={efficiency:.2f} "
            f"recovery={recovery:.2f} → total={reward:.2f}"
        )
        return round(reward, 4)

    async def _score_completion(
        self, task: dict, result: AgentResult, ctx: ToolContext
    ) -> float:
        """Verify task completion — deterministic where possible, judge otherwise."""
        verify = task.get("verify", {})
        vtype = verify.get("type", "judge")

        # Run setup in sandbox first if needed (idempotent — tasks may already be set up)
        setup_cmd = task.get("setup")
        if setup_cmd:
            ctx.terminal(f"bash -c {json.dumps(setup_cmd)}", timeout=30)

        if vtype == "command":
            return await self._verify_command(verify, ctx)

        elif vtype == "file_contains":
            return self._verify_file_contains(verify, ctx)

        elif vtype == "judge":
            return await self._verify_judge(task, result)

        return 0.0

    async def _verify_command(self, verify: dict, ctx: ToolContext) -> float:
        """Run a command and check output."""
        result = ctx.terminal(verify["command"], timeout=30)
        output = (result.get("output") or "").strip()

        # Check required file exists first
        if "file_must_exist" in verify:
            check = ctx.terminal(f"test -f {verify['file_must_exist']} && echo EXISTS")
            if "EXISTS" not in (check.get("output") or ""):
                return 0.0

        # Exact match
        if "expected_output" in verify:
            if output == verify["expected_output"]:
                return 1.0

        # Contains check
        if "expected_contains" in verify:
            expected = verify["expected_contains"]
            if isinstance(expected, list):
                hits = sum(1 for e in expected if e in output)
                return hits / len(expected)
            if expected in output:
                return 1.0

        # Line count check (for refactoring tasks)
        if "line_count_max" in verify and "file" in verify:
            content = ctx.read_file(verify["file"])
            lines = len((content.get("content") or "").splitlines())
            if lines <= verify["line_count_max"]:
                # Also check partial credit command if present
                if "expected_output" in verify:
                    return 0.5  # line count ok but output didn't match — partial
                return 1.0

        # Partial credit
        if "partial_credit_command" in verify:
            partial = ctx.terminal(verify["partial_credit_command"], timeout=30)
            partial_out = (partial.get("output") or "").strip()
            if verify.get("partial_credit_contains", "") in partial_out:
                return 0.5

        return 0.0

    def _verify_file_contains(self, verify: dict, ctx: ToolContext) -> float:
        """Check that a file exists and contains required strings."""
        content_result = ctx.read_file(verify["file"])
        content = content_result.get("content") or ""
        if not content:
            return 0.0

        must_contain = verify.get("must_contain", [])
        if not must_contain:
            return 1.0

        hits = sum(1 for s in must_contain if s.lower() in content.lower())
        return hits / len(must_contain)

    async def _verify_judge(self, task: dict, result: AgentResult) -> float:
        """Use an LLM judge for open-ended tasks."""
        summary = summarise_conversation(result.messages)
        system, user = build_judge_prompt(task, result, summary)

        try:
            response = await self.server.chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                n=1,
                max_tokens=150,
            )
            text = response.choices[0].message.content.strip()
            # Extract JSON
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(text[start:end])
                return float(data.get("score", 0.0))
        except Exception as e:
            print(f"  [judge] failed: {e}")

        return 0.0

    def _score_efficiency(self, task: dict, result: AgentResult) -> float:
        """Reward using fewer turns than the maximum."""
        expected = task.get("expected_turns", 8)
        max_turns = self.env_config.max_agent_turns
        turns = result.turns_used

        if turns <= expected:
            return 1.0
        # Linear decay from expected → max_turns
        overage = turns - expected
        budget = max_turns - expected
        return max(0.0, 1.0 - (overage / budget))

    async def _score_recovery(self, task: dict, result: AgentResult) -> float:
        """
        Score error recovery quality via LLM judge.
        Only worth calling if the agent hit any tool errors.
        """
        if not result.tool_errors:
            # No errors → perfect recovery score (nothing to recover from)
            return 1.0

        summary = summarise_conversation(result.messages)
        system = "You are evaluating how gracefully an AI agent recovered from errors during a task."
        user = f"""The agent encountered {len(result.tool_errors)} tool error(s) while doing: {task['instruction']}

Error types: {[str(e) for e in result.tool_errors[:3]]}

Conversation (last portion):
{summary[-800:]}

Did the agent diagnose and recover from errors effectively?
Score 0.0 (gave up / ignored errors) to 1.0 (diagnosed and fixed cleanly).

Respond with only: {{"score": <float>, "reason": "<one sentence>"}}"""

        try:
            response = await self.server.chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                n=1,
                max_tokens=100,
            )
            text = response.choices[0].message.content.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(text[start:end])
                return float(data.get("score", 0.5))
        except Exception as e:
            print(f"  [recovery judge] failed: {e}")

        return 0.5  # neutral fallback

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    async def evaluate(self, *args, **kwargs):
        """Run held-out eval tasks and print a score table."""
        print("\n" + "=" * 60)
        print("EVALUATION — Held-out tasks")
        print("=" * 60)

        scores = []
        for task in self._eval_tasks:
            print(f"\nTask: {task['id']} ({task['category']}, {task['difficulty']})")
            print(f"  {task['instruction'][:80]}...")

            try:
                score = await self._run_and_score_eval(task)
                scores.append((task["id"], score))
                print(f"  → Score: {score:.3f}")
            except Exception as e:
                print(f"  → ERROR: {e}")
                scores.append((task["id"], 0.0))

        print("\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        for tid, s in scores:
            bar = "█" * int(s * 20) + "░" * (20 - int(s * 20))
            print(f"  {tid:<30} {bar} {s:.3f}")

        mean_score = sum(s for _, s in scores) / len(scores) if scores else 0.0
        print(f"\n  Mean score: {mean_score:.3f}")
        print("=" * 60 + "\n")

        return {"mean_score": mean_score, "scores": dict(scores)}

    async def _run_and_score_eval(self, task: dict) -> float:
        """Run a single eval task and return the reward."""
        ctx = None
        try:
            result, ctx = await self.collect_trajectory(task)
            return await self.compute_reward(task, result, ctx)
        finally:
            if ctx:
                await ctx.cleanup()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    RealWorldTaskEnv.cli()
