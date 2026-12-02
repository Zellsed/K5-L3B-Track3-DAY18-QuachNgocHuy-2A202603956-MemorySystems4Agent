from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for student tests."""
    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited with user isolation."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# User Profile\n- location: Hà Nội\n")
    assert path.exists() and path.name == "User.md"
    assert "Hà Nội" in store.read_text("alice")

    assert store.edit_text("alice", "Hà Nội", "Đà Nẵng") is True
    assert "Đà Nẵng" in store.read_text("alice")
    assert "Hà Nội" not in store.read_text("alice")
    assert store.edit_text("alice", "không tồn tại", "Huế") is False

    store.write_text("bob", "Nha Trang")
    assert "Nha Trang" in store.read_text("bob")
    assert "Nha Trang" not in store.read_text("alice")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages."""
    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Tú.")
    for i in range(10):
        manager.append(
            "t1",
            "user",
            f"Tin nhắn dài số {i}: " + ("chi tiết kỹ thuật hệ thống memory " * 10),
        )

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert isinstance(ctx["summary"], str) and len(ctx["summary"].strip()) > 0
    assert len(ctx["messages"]) == 2
    assert "Tin nhắn dài số 9" in ctx["messages"][-1]["content"]
    assert "minh tú" in _norm(ctx["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions/restarts and baseline forgets."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("user_x", "s1", "Mình tên là Bảo Trâm. Mình đang ở Cần Thơ.")
    assert "bảo trâm" in _norm(baseline.reply("user_x", "s1", "Mình tên gì?")["response"])
    assert "bảo trâm" not in _norm(baseline.reply("user_x", "s2", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("user_x") == 0

    adv = AdvancedAgent(cfg, force_offline=True)
    adv.reply("user_x", "s1", "Mình tên là Bảo Trâm. Mình đang ở Cần Thơ.")
    assert adv.memory_file_size("user_x") > 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(restarted.reply("user_x", "s2", "Mình tên gì và đang ở đâu?")["response"])
    assert "bảo trâm" in ans and "cần thơ" in ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(25):
        msg = f"Lượt {idx}: " + ("nội dung thảo luận kiến trúc agent và compact memory " * 8)
        baseline.reply("reader", "long-thread", msg)
        advanced.reply("reader", "long-thread", msg)

    assert advanced.compaction_count("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_correction_noise_and_short_thread_overhead(tmp_path: Path) -> None:
    """Outside-dataset check: corrections overwrite old facts, noise is ignored, and short threads show profile overhead."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    advanced.reply("custom_u", "t1", "Mình đang ở Hải Phòng và làm data analyst.")
    advanced.reply("custom_u", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang ở Đà Lạt.")
    advanced.reply("custom_u", "t1", "Singapore chỉ là nơi đi họp, mình không sống ở đó.")
    advanced.reply("custom_u", "t1", "Mình đùa là làm CEO thôi, câu đùa đó bỏ qua nhé.")

    ans = _norm(advanced.reply("custom_u", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    assert "đà lạt" in ans and "data analyst" in ans
    assert "hải phòng" not in ans and "singapore" not in ans and "ceo" not in ans

    # On a 1-turn fresh thread with an existing profile, Advanced pays profile prompt cost while Baseline does not.
    baseline.reply("custom_u", "short", "Xin chào")
    advanced.reply("custom_u", "short", "Xin chào")
    assert advanced.prompt_token_usage("short") > baseline.prompt_token_usage("short")
