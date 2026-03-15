# Hermes Agent Hackathon — Submission

## What We Built

Two things:

### 1. RealWorldTaskEnv (Skill Distillation Pipeline)
A Hermes RL environment that generates agentic training trajectories from real-world tasks.

The core idea: Hermes agent already runs real tasks for real users. Every session is a potential training example. This project captures that signal and closes the loop: **agent serves users → trajectories → Atropos trains Hermes 4 → better model → better agent**.

**Files:** `environments/real_world_task_env/`

- 25 diverse tasks across coding, web research, file ops, sysadmin, data analysis
- 3-component reward: completion (ToolContext verification) + efficiency + error recovery (LLM judge)
- Works in all 3 modes: `process` (SFT data), `serve` (live RL), `evaluate` (benchmark)
- Before/after comparison script: `demo/compare_models.py`

### 2. OpenClaw vs Hermes Feature Showcase
A structured comparison of what Hermes can do that OpenClaw can't, with runnable demos.

**File:** `FEATURE_DIFF.md`, `demo/showcase/`

Key exclusive features demoed:
- **Discord Voice Channel** — bot joins VC, listens, responds in spoken audio
- **RL Training from Chat** — start a training run from a Telegram message
- **Agent-Created Skills** — agent writes its own procedural memory after complex tasks
- **Cross-Session Search** — FTS5 search across all past conversations with LLM summarisation

## Quickstart

```bash
# Install
pip install git+https://github.com/NousResearch/hermes-agent.git
pip install git+https://github.com/NousResearch/atropos.git

# Generate SFT trajectories
python environments/real_world_task_env/real_world_task_env.py process \
  --env.data_path_to_save_groups trajectories.jsonl \
  --openai.model_name NousResearch/Hermes-4-14B

# Run the feature demos
python demo/showcase/demo_c_skill_creation.py  # skill creation demo
bash demo/run_demo.sh                           # full pipeline
```

## Why Hermes Agent Is The Right Foundation For This

The key insight from the dev docs: Hermes was built by model trainers *for* model training.
The trajectory export, Atropos integration, and RL tools aren't bolted on — they're first-class.

Our `RealWorldTaskEnv` uses exactly the infrastructure Nous Research designed:
`HermesAgentBaseEnv` → `HermesAgentLoop` → `ToolContext` for reward verification → `process/serve/evaluate` CLI.

The data we generate isn't synthetic. It's an agent doing real things — debugging code, fetching URLs, analysing CSVs, checking ports — and being scored on whether it actually worked. That's the distribution Hermes 4 needs.

## Team

Built by Beardy 🐻 and Beard the Lion 🦁
