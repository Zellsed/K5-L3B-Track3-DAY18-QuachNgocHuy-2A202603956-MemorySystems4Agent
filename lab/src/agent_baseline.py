from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import find_known_locations, normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_from_facts(facts: dict[str, str], message: str) -> str:
    low = normalize_text(message).casefold()
    is_question = "?" in message or any(
        kw in low
        for kw in (
            "tên gì",
            "tên mình",
            "ở đâu",
            "nơi ở",
            "làm nghề",
            "nghề nghiệp",
            "style",
            "kiểu trả lời",
            "đồ uống",
            "món ăn",
            "nuôi con gì",
            "nhắc lại",
            "mối quan tâm",
            "biết",
            "tóm tắt",
        )
    )
    if not is_question:
        return "Mình đã ghi nhận trong phiên hiện tại."

    matched: list[str] = []
    if any(k in low for k in ("tên", "là ai", "biết", "tóm tắt")) and "name" in facts:
        matched.append(f"Tên bạn là {facts['name']}")
    if (
        any(k in low for k in ("ở đâu", "nơi", "sống", "địa điểm", "còn ở"))
        or bool(find_known_locations(message))
    ) and "location" in facts:
        matched.append(f"Nơi ở hiện tại là {facts['location']}")
    if any(k in low for k in ("nghề", "công việc", "làm gì", "tóm tắt")) and "profession" in facts:
        matched.append(f"Nghề nghiệp hiện tại là {facts['profession']}")
    if any(k in low for k in ("style", "kiểu trả lời", "trả lời")) and "response_style" in facts:
        matched.append(f"Style trả lời bạn thích: {facts['response_style']}")
    if any(k in low for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
        matched.append(f"Đồ uống yêu thích là {facts['favorite_drink']}")
    if any(k in low for k in ("món ăn", "ăn")) and "favorite_food" in facts:
        matched.append(f"Món ăn yêu thích là {facts['favorite_food']}")
    if any(k in low for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
        matched.append(f"Bạn nuôi {facts['pet']}")
    if any(k in low for k in ("quan tâm", "kỹ thuật", "tóm tắt")) and "interests" in facts:
        matched.append(f"Mối quan tâm kỹ thuật: {facts['interests']}")

    if matched:
        return "; ".join(matched) + "."
    return "Mình chưa có thông tin đó trong phiên hiện tại."


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        del user_id  # Baseline only tracks memory per thread_id.
        if self.langchain_agent is not None and not self.force_offline:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            text = str(result["messages"][-1].content)
            return {"response": text, "mode": "live"}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        if thread_id not in self.sessions:
            return 0
        return self.sessions[thread_id].prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        thread_facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                thread_facts.update(extract_profile_updates(msg["content"]))

        response_text = _answer_from_facts(thread_facts, message)
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        return build_chat_model(self.config.model)
