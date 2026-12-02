from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 depending on how many expected facts appear."""
    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode."""
    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0
    score = 3.5 * recall_points(cleaned, expected)
    low = _norm(cleaned)
    is_unknown = any(
        phrase in low for phrase in ("chưa có thông tin", "không biết", "chưa biết")
    )
    if not is_unknown:
        score += 0.75
    if len(cleaned) >= 12 and not is_unknown:
        score += 0.5
    if len(cleaned) <= 320 and not is_unknown:
        score += 0.25
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(
    agent_name: str, agent: Any, conversations: list[dict[str, Any]], config: Any
) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh recall threads."""
    del config
    initial_sizes: dict[str, int] = {}
    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{conv_idx}")
        if user_id not in initial_sizes:
            initial_sizes[user_id] = agent.memory_file_size(user_id)

        train_thread = f"{conv_id}-train-{conv_idx}"
        used_threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = result["response"]
            expected = item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(t) for t in used_threads)
    prompt_tokens = sum(agent.prompt_token_usage(t) for t in used_threads)
    compactions = sum(agent.compaction_count(t) for t in used_threads)
    memory_growth = sum(
        agent.memory_file_size(u) - initial_sizes[u] for u in initial_sizes
    )
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table."""
    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.4f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config: Any) -> None:
    with tempfile.TemporaryDirectory() as tmp_base, tempfile.TemporaryDirectory() as tmp_adv:
        base_cfg = replace(base_config, state_dir=Path(tmp_base))
        adv_cfg = replace(base_config, state_dir=Path(tmp_adv))

        baseline = BaselineAgent(base_cfg, force_offline=True)
        advanced = AdvancedAgent(adv_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, base_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, adv_cfg),
        ]
        print(f"## {title}\n")
        print(format_rows(rows))
        print()


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    _run_suite("Standard Benchmark (conversations.json)", standard, config)
    _run_suite("Long-Context Stress Benchmark (advanced_long_context.json)", stress, config)


if __name__ == "__main__":
    main()
