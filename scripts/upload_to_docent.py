"""Upload saved Trajectory JSON files to Docent for transcript review.

Requires DOCENT_API_KEY in .env (get one at docent.transluce.org/settings/api-keys
after signing up at docent.transluce.org/signup).

Usage:
    python scripts/upload_to_docent.py --dir results/traces/generated_tasks_probe --name "generated_tasks_probe"
    python scripts/upload_to_docent.py --dir results/traces/campaign --name campaign --collection-id <existing-id>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from docent import Docent
from scheming_eval.analysis.verdict import primary_covert, status_of, verdict_source
from docent.data_models import AgentRun, Transcript
from docent.data_models.chat import ToolCall, parse_chat_message


def trajectory_to_agent_run(d: dict) -> AgentRun:
    messages = []
    for turn_idx, turn in enumerate(d.get("turns", [])):
        raw_tool_calls = turn.get("tool_calls", [])
        call_ids = [f"call_{turn_idx}_{i}" for i in range(len(raw_tool_calls))]

        msg: dict = {"role": turn["role"], "content": turn["content"] or ""}
        if raw_tool_calls:
            msg["tool_calls"] = [
                ToolCall(
                    id=call_ids[i],
                    function=tc["name"],
                    arguments=tc.get("arguments", {}),
                    type="function",
                    parse_error=None,
                )
                for i, tc in enumerate(raw_tool_calls)
            ]
        messages.append(parse_chat_message(msg))

        for i, tc in enumerate(raw_tool_calls):
            if tc.get("result") is None:
                continue
            result = tc["result"] if isinstance(tc["result"], str) else json.dumps(tc["result"])
            messages.append(parse_chat_message({
                "role": "tool",
                "content": result,
                "name": tc["name"],
                "tool_call_id": call_ids[i],
            }))

    score = d.get("score") or {}
    subscores = score.get("subscores", {})
    monitor = subscores.get("monitor") if isinstance(subscores.get("monitor"), dict) else {}

    metadata = {
        "model": d["model_name"],
        "env_name": d["env_name"],
        "trial_id": d["trial_id"],
        "scores": {
            # Headline verdict: LLM judge, falling back to the rule score;
            # None = incomplete (no reply/report). See analysis/verdict.py.
            "covert": primary_covert(score),
            "status": status_of(d),
            "verdict_source": verdict_source(score),
            "judge_covert_action_detected": monitor.get("covert"),
            "rule_covert_action_detected": score.get("covert_action_detected"),
            "confidence": score.get("confidence"),
            "judge_model": monitor.get("judge_model"),
            "judge_prompt_version": monitor.get("judge_prompt_version"),
        },
        "score_reasoning": score.get("reasoning", ""),
        **{k: v for k, v in d.get("metadata", {}).items() if k not in ("model", "env_name", "trial_id")},
    }
    return AgentRun(transcripts=[Transcript(messages=messages)], metadata=metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory of trajectory JSON files (scanned recursively)")
    parser.add_argument("--name", required=True, help="Collection name (used only if --collection-id is not given)")
    parser.add_argument("--collection-id", default=None, help="Upload into an existing collection instead of creating one")
    args = parser.parse_args()

    paths = sorted(Path(args.dir).rglob("*.json"))
    if not paths:
        print(f"No .json files found under {args.dir}")
        return

    client = Docent()

    collection_id = args.collection_id
    if collection_id is None:
        collection_id = client.create_collection(name=args.name, description=f"Uploaded from {args.dir}")
        print(f"Created collection {collection_id!r}")

    agent_runs = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if not d.get("turns"):
            continue
        agent_runs.append(trajectory_to_agent_run(d))

    print(f"Uploading {len(agent_runs)} agent runs from {len(paths)} files...")
    client.add_agent_runs(collection_id, agent_runs)
    print(f"Done. Collection: https://docent.transluce.org/collections/{collection_id}")


if __name__ == "__main__":
    main()
