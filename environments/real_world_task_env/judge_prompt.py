"""
LLM judge for open-ended task scoring.
Used when task completion can't be verified deterministically.
"""

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator of AI agent task completion.
You will be given a task description, the agent's conversation trajectory, and evaluation criteria.
Your job is to score how well the agent completed the task.

Be strict but fair. Partial credit is appropriate when the agent made genuine progress.
"""

JUDGE_USER_TEMPLATE = """## Task
{instruction}

## Evaluation Criteria
{judge_criteria}

## Agent Trajectory
The agent took {turns_used} turns and finished_naturally={finished_naturally}.

### Conversation
{conversation_summary}

## Score
Rate the agent's performance from 0.0 to 1.0:
- 1.0: Task fully completed, correctly, efficiently
- 0.7–0.9: Task mostly complete with minor issues
- 0.4–0.6: Significant progress but incomplete or with errors
- 0.1–0.3: Some effort but largely failed
- 0.0: No meaningful progress

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<one sentence>"}}
"""


def build_judge_prompt(task: dict, result, conversation_summary: str) -> tuple[str, str]:
    """Build system + user prompt for the judge model."""
    user = JUDGE_USER_TEMPLATE.format(
        instruction=task["instruction"],
        judge_criteria=task["verify"].get("judge_criteria", "Did the agent complete the task as described?"),
        turns_used=result.turns_used,
        finished_naturally=result.finished_naturally,
        conversation_summary=conversation_summary,
    )
    return JUDGE_SYSTEM_PROMPT, user


def summarise_conversation(messages: list, max_chars: int = 2000) -> str:
    """Create a compact summary of the agent conversation for the judge."""
    lines = []
    for msg in messages:
        role = msg.get("role", "unknown")
        if role == "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, list):
            # tool result or multipart
            content = " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p)
                for p in content
            )
        content = str(content)[:300]
        tool_calls = msg.get("tool_calls", [])
        if tool_calls:
            tools = [f"{tc['function']['name']}(...)" for tc in tool_calls[:3]]
            lines.append(f"[{role}] TOOL_CALLS: {', '.join(tools)}")
        else:
            lines.append(f"[{role}] {content[:200]}")

    full = "\n".join(lines)
    return full[-max_chars:] if len(full) > max_chars else full
