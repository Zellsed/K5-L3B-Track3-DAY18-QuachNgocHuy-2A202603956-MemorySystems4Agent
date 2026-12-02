from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_CLAUSE_SPLIT_RE = re.compile(r"[,;]+|\b(?:nhưng|chứ|dù)\b", re.IGNORECASE)
_QUESTION_HINT_RE = re.compile(
    r"(\?\s*$|^(?:bạn có biết|cho mình hỏi|hỏi lại|nhắc lại giúp)\b|"
    r"\b(?:phải không|không nhỉ|gì vậy|là gì|ở đâu|như thế nào|nuôi con gì|tên gì|nghề gì)\b)",
    re.IGNORECASE,
)
_NOISE_OR_NEGATION_RE = re.compile(
    r"\b(?:không còn|không sống|không ở|không phải|chỉ là câu đùa|câu đùa|đùa với|"
    r"mình đùa|đùa là|nói đùa|bỏ qua|chỉ là nơi|đi họp|công tác|thông tin cũ|"
    r"đừng nói|đừng lấy|ví dụ cũ|trước đó có nhắc)\b",
    re.IGNORECASE,
)
_PROFESSION_SKIP_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "sai",
    "đúng",
    "thêm",
    "gì",
    "sao",
    "nơi",
    "memory",
    "cho",
    "theo",
    "như",
    "ở",
    "sống",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from character length."""
    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _sanitize_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    raw = user_id.strip()
    if any(token in raw for token in ("/", "\\", "..", ":", "\x00")):
        raise ValueError(f"Unsafe user_id: {user_id!r}")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not slug:
        raise ValueError(f"Unsafe user_id: {user_id!r}")
    if slug != raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
        slug = f"{slug}_{digest}"
    return slug


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe_id = _sanitize_user_id(user_id)
        root = self.root_dir.resolve()
        candidate = (root / safe_id / "User.md").resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Path escapes root_dir: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` lines from User.md."""
        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s*\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = normalize_text(match.group(2))
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge extracted updates into structured `User.md`."""
        if not updates:
            return self.path_for(user_id)
        facts = self.read_facts(user_id)
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if not cleaned:
                continue
            if key in {"interests", "response_style"} and key in facts:
                existing_items = [x.strip() for x in facts[key].split(";") if x.strip()]
                new_items = [x.strip() for x in cleaned.split(";") if x.strip()]
                merged = list(existing_items)
                existing_cf = {x.casefold() for x in existing_items}
                for item in new_items:
                    if item.casefold() not in existing_cf:
                        merged.append(item)
                        existing_cf.add(item.casefold())
                facts[key] = "; ".join(merged)
            else:
                facts[key] = cleaned

        lines = [f"# User Profile: {user_id}", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
            k for k in facts if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            lines.append(f"- **{key}**: {facts[key]}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _clean_captured_phrase(phrase: str) -> str:
    cleaned = normalize_text(phrase).strip(" .,:;!?\"'")
    cleaned = re.sub(r"\b(?:nhé|nha|ạ|nữa|đâu cả|hiện tại)\s*$", "", cleaned, flags=re.IGNORECASE).strip(" .,:;!?")
    return cleaned


def _extract_location_from_sentence(sentence: str) -> str | None:
    # Handle explicit "từ <old> sang <new>" corrections first.
    transition = re.search(r"\btừ\s+(.+?)\s+sang\s+(.+)", sentence, re.IGNORECASE)
    if transition:
        new_locs = find_known_locations(transition.group(2))
        if new_locs:
            return new_locs[-1][0]

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    for clause in reversed(clauses):
        if _NOISE_OR_NEGATION_RE.search(clause):
            continue
        locs = find_known_locations(clause)
        if not locs:
            continue
        if re.search(
            r"\b(?:ở|sống|đang ở|hiện ở|chuyển sang|làm việc ở|nơi ở)\b",
            clause,
            re.IGNORECASE,
        ):
            return locs[-1][0]
    return None


_PROFESSION_ROLE_RE = re.compile(
    r"\b(?:engineer|developer|dev|analyst|scientist|manager|designer|architect|researcher|"
    r"consultant|specialist|lead|director|intern|kỹ sư|lập trình viên|giáo viên|bác sĩ|"
    r"sinh viên|chuyên gia|nhân viên|quản lý|ceo|cto|pm)\b",
    re.IGNORECASE,
)


def _extract_profession_from_sentence(sentence: str) -> str | None:
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    patterns = (
        (r"\bchuyển sang\s+(?:làm\s+)?([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9 _-]{1,40})", False),
        (r"\bnghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9 _-]{1,40})", False),
        (r"\blàm\s+nghề\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9 _-]{1,40})", False),
        (r"\b(?:đang\s+)?làm\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9 _-]{1,40})", True),
    )
    for clause in clauses:
        if _NOISE_OR_NEGATION_RE.search(clause) or re.search(
            r"\b(?:không được làm|đừng làm)\b", clause, re.IGNORECASE
        ):
            continue
        for pat, require_role_word in patterns:
            match = re.search(pat, clause, re.IGNORECASE)
            if not match:
                continue
            candidate = match.group(1)
            candidate = re.split(
                r"\s+(?:cho|tại|ở|nên|vì|để|với|và)\s+",
                candidate,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            candidate = _clean_captured_phrase(candidate)
            if not candidate:
                continue
            first_word = candidate.split()[0].casefold()
            if first_word in _PROFESSION_SKIP_PREFIXES or find_known_locations(candidate):
                continue
            if require_role_word and not _PROFESSION_ROLE_RE.search(candidate):
                continue
            if len(candidate) >= 3:
                return candidate
    return None


def _extract_style_from_sentence(sentence: str) -> list[str]:
    low = sentence.casefold()
    if not any(
        kw in low
        for kw in ("trả lời", "style", "bullet", "ngắn gọn", "giải thích", "trade-off", "ví dụ")
    ):
        return []
    if re.search(r"\b(?:hỏi lại|nhắc lại|nếu có ai|lúc đó mình)\b", low):
        return []
    styles: list[str] = []
    if "3 bullet" in low:
        styles.append("3 bullet")
    elif "bullet" in low:
        styles.append("bullet ngắn")
    if "ngắn gọn" in low or "ngắn và có cấu trúc" in low or "giữ câu trả lời gọn" in low:
        styles.append("ngắn gọn")
    if "ví dụ thực chiến" in low:
        styles.append("ví dụ thực chiến")
    elif "ví dụ thực tế" in low:
        styles.append("ví dụ thực tế")
    if "trade-off" in low:
        styles.append("nhấn trade-off")
    return styles


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""
    updates: dict[str, str] = {}
    style_items: list[str] = []
    interest_items: list[str] = []

    for sentence in split_sentences(message):
        if not sentence or _QUESTION_HINT_RE.search(sentence):
            continue

        # 1. Name (exclude pet names like "corgi tên Bơ")
        if not re.search(r"\b(?:corgi|chó|mèo|bé|con)\s+tên\b", sentence, re.IGNORECASE):
            name_match = re.search(
                r"\b(?:tên\s+(?:của\s+)?mình\s+là|mình\s+tên\s+là|mình\s+tên|tên\s+mình\s+là|my\s+name\s+is)\s+([^,.;!?]+)",
                sentence,
                re.IGNORECASE,
            )
            if name_match:
                name_val = _clean_captured_phrase(name_match.group(1))
                name_val = re.split(r"\s+(?:hiện|đang|và|ở)\s+", name_val, maxsplit=1, flags=re.IGNORECASE)[0]
                if name_val:
                    updates["name"] = _clean_captured_phrase(name_val)

        # 2. Location (with correction & noise handling)
        loc = _extract_location_from_sentence(sentence)
        if loc:
            updates["location"] = loc

        # 3. Profession (with correction & joke/noise handling)
        prof = _extract_profession_from_sentence(sentence)
        if prof:
            updates["profession"] = prof

        # 4. Favorite drink
        drink_match = re.search(
            r"\bđồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là\s+([^,.;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if not drink_match:
            drink_match = re.search(
                r"\b(?:mình\s+)?(?:vẫn\s+)?(?:uống|thích)\s+(cà phê[^,.;!?]*|trà[^,.;!?]*)",
                sentence,
                re.IGNORECASE,
            )
        if drink_match:
            drink_val = re.split(
                r"\s+(?:nhưng|như cũ|để|rồi|vì)\b",
                drink_match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            drink_val = _clean_captured_phrase(drink_val)
            if drink_val and "quán cà phê" not in sentence.casefold():
                updates["favorite_drink"] = drink_val

        # 5. Favorite food
        food_match = re.search(
            r"\bmón\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là\s+([^,.;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if not food_match:
            food_match = re.search(
                r"\băn\s+(mì\s+[^,.;!?]+|phở\s+[^,.;!?]+|bún\s+[^,.;!?]+)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
                sentence,
                re.IGNORECASE,
            )
        if food_match:
            food_val = _clean_captured_phrase(food_match.group(1))
            if food_val:
                updates["favorite_food"] = food_val

        # 6. Pet
        pet_match = re.search(
            r"\b(?:mình\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^,.;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if not pet_match:
            pet_match = re.search(
                r"\b(?:con|bé)\s+(corgi\s+(?:tên\s+)?[A-Za-zÀ-ỹ0-9_]+|corgi|mèo\s+[^,.;!?]+|chó\s+[^,.;!?]+)",
                sentence,
                re.IGNORECASE,
            )
        if pet_match:
            pet_val = re.split(
                r"\s+(?:vì|dạo này|hôm nay)\b",
                pet_match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            pet_val = _clean_captured_phrase(pet_val)
            if pet_val:
                updates["pet"] = pet_val

        # 7. Response style
        style_items.extend(_extract_style_from_sentence(sentence))

        # 8. Technical interests
        int_match = re.search(
            r"\b(?:mình\s+)?(?:quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới)|thích|đang\s+học\s+thêm\s+về)\s+([^.;!?]+)",
            sentence,
            re.IGNORECASE,
        )
        if int_match and not _extract_style_from_sentence(sentence):
            raw_int = int_match.group(1)
            # Only keep technical/hobby interests, skip transient sentences about style/benchmark
            if any(
                kw in raw_int.casefold()
                for kw in ("python", "ai", "mlops", "rag", "evaluation", "memory", "chạy bộ", "lo-fi")
            ):
                for part in re.split(r",|\bvà\b", raw_int, flags=re.IGNORECASE):
                    cleaned_part = _clean_captured_phrase(part)
                    if cleaned_part and not any(
                        skip in cleaned_part.casefold()
                        for skip in ("cà phê", "trà", "trả lời", "câu trả lời", "giải thích")
                    ):
                        interest_items.append(cleaned_part)

    if style_items:
        dedup_style = list(dict.fromkeys(style_items))
        updates["response_style"] = "; ".join(dedup_style)
    if interest_items:
        dedup_int = list(dict.fromkeys(interest_items))
        updates["interests"] = "; ".join(dedup_int)

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, keeping key facts and concise snippets."""
    if not messages:
        return ""
    fact_notes: list[str] = []
    snippets: list[str] = []
    seen_snippets: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            facts = extract_profile_updates(content)
            for k, v in facts.items():
                note = f"{k}={v}"
                if note not in fact_notes:
                    fact_notes.append(note)
        short = content if len(content) <= 140 else content[:137].rstrip() + "..."
        key = f"{role}: {short}"
        if key not in seen_snippets:
            seen_snippets.add(key)
            snippets.append(key)

    kept_snippets = snippets[-max_items:] if max_items > 0 else []
    parts: list[str] = []
    if fact_notes:
        parts.append("Key facts: " + "; ".join(fact_notes))
    if kept_snippets:
        parts.append("History: " + " | ".join(kept_snippets))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "pinned_facts": {},
            }
        return self.state[thread_id]

    def _total_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return
        if self._total_tokens(thread_state) <= self.threshold_tokens:
            return

        split_idx = len(messages) - keep if keep > 0 else len(messages)
        older = messages[:split_idx]
        recent = messages[split_idx:]
        if not older:
            return

        pinned: dict[str, str] = thread_state["pinned_facts"]  # type: ignore[assignment]
        for msg in older:
            if msg.get("role") == "user":
                pinned.update(extract_profile_updates(msg.get("content", "")))

        older_summary = summarize_messages(older, max_items=4)
        prev_summary = str(thread_state["summary"]).strip()
        history_lines: list[str] = []
        if prev_summary:
            for line in prev_summary.splitlines():
                if not line.startswith("Pinned facts:"):
                    history_lines.append(line)
        if older_summary:
            for line in older_summary.splitlines():
                if not line.startswith("Key facts:"):
                    history_lines.append(line)

        # Cap rolling history lines so summary stays compact across many compactions.
        history_lines = history_lines[-4:]
        summary_parts: list[str] = []
        if pinned:
            summary_parts.append(
                "Pinned facts: " + "; ".join(f"{k}={v}" for k, v in pinned.items())
            )
        summary_parts.extend(history_lines)

        thread_state["summary"] = "\n".join(summary_parts).strip()
        thread_state["messages"] = recent
        thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
