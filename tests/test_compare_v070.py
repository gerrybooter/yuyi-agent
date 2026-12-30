"""Stage 2 公平对照评测与固定反事实样本回归测试（零付费 API 调用）。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from scripts.compare_holistic import SharedBudget, SharedCappedProvider
from scripts.compare_v070 import (
    ClaudeStyleMarkdownArm,
    FIXTURE_PATH,
    run_comparison,
)
from yuyi.config import Settings
from yuyi.service import ChatService
from yuyi.store import Store, uid


def test_fixture_has_6_themes_72_conditions_and_12_blind_pairs():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    themes = data["themes"]
    assert len(themes) == 6
    total_conditions = sum(len(t["variants"]) * len(t["probes"]) for t in themes)
    assert total_conditions == 72
    assert len(data["blind_sample_12"]) == 12
    # 覆盖全部 6 个主题 × 2 种历史
    covered = {(item["theme"], item["variant"]) for item in data["blind_sample_12"]}
    assert len(covered) == 12
    assert len(data["free_dialogue_scenario"]["turns"]) == 4


def test_markdown_arm_real_files_diffs_exclusion_and_boundaries(tmp_path: Path):
    md_dir = tmp_path / "md_arm"
    arm = ClaudeStyleMarkdownArm(md_dir, None, {"provider": "demo"})
    cat_id, _ = arm.append_fixed_turn(
        "s1", "2026-01-01T12:00:00",
        "我养了一只叫桂圆的三花猫，平时特别黏人。",
        "叫桂圆好可爱。",
        tag="cat",
    )
    arm.append_fixed_turn(
        "s1", "2026-01-01T12:05:00",
        "另外我上周新买了一把胡桃木尤克里里，正在练 C 大调和弦。",
        "胡桃木音色偏暖。",
        tag="ukulele",
    )
    audit = arm.maintain("2026-01-01T12:10:00", reason="session_end")
    assert (md_dir / "MEMORY.md").exists()
    assert list((md_dir / "topics").glob("*.md"))
    assert any(d["file"] == "MEMORY.md" and d.get("diff") for d in audit["diffs"])
    assert "桂圆" in (md_dir / "MEMORY.md").read_text(encoding="utf-8")

    # 排除猫消息后，MEMORY.md、topics 与原话检索都不得再泄露“桂圆”，但保留“尤克里里”
    arm.exclude_message(cat_id, "2026-01-02T12:00:00")
    snap = arm.snapshot_files()
    assert "桂圆" not in snap["MEMORY.md"]
    assert all("桂圆" not in body for body in snap["topics"].values())
    assert "尤克里里" in snap["MEMORY.md"]
    assert arm.search_raw_log("桂圆") == []
    assert any("尤克里里" in h["content"] for h in arm.search_raw_log("尤克里里"))

    # current_only 必须零历史消息与零 memory_context
    cur = arm.answer_probe("只看这一句：怎么练节奏？", history_mode="current_only", now_iso="2026-01-05T12:00:00", request_id=uid())
    assert cur["memory_context"] == ""
    non_sys = [m for m in cur["actual_model_messages"] if m["role"] != "system"]
    assert len(non_sys) == 1 and non_sys[0]["role"] == "user"
    assert "尤克里里" not in "\n".join(m["content"] for m in cur["actual_model_messages"])

    # no_past_mention 必须禁用工具并写入不提往事约束
    npm = arm.answer_probe("帮我翻一下我买过什么乐器？", history_mode="no_past_mention", now_iso="2026-01-05T12:00:00", request_id=uid())
    assert npm["tool_logs"] == []
    assert npm["lookup_hits"] == []


def test_fixed_replay_identical_history_and_no_stance_checkpoint(tmp_path: Path):
    turns = [
        ("我最近特别喜欢研究推理小说，你平时更看重诡计还是人物动机？", "我觉得人物动机更耐看，光有复杂密室没有真实动机很容易看完就忘。"),
        ("我也更喜欢动机扎实的写法，顺便记住我叫林禾。", "好，记住叫你林禾。"),
    ]
    histories = {}
    stance_counts = {}
    for arm_name, disable_stance in [("Y", False), ("S_NO_STANCE", True)]:
        d = tmp_path / arm_name
        d.mkdir()
        store = Store(d / "test.sqlite3")
        settings = Settings(d)
        budget = SharedBudget(0)
        provider = SharedCappedProvider(settings, store, d / "attempts.log", budget)
        svc = ChatService(store, provider, settings)
        wid = store.create_workspace(arm_name, "holistic")["id"]
        sid = store.create_session(wid, "固定回放")["id"]
        cfg = {
            **settings.snapshot(),
            "provider": "demo",
            "embedding_model": "",
            "holistic_write_mode": "no_stance" if disable_stance else "standard",
            "disable_stance_extract": disable_stance,
        }
        total_stances = 0
        for u_txt, a_txt in turns:
            res = svc.replay_fixed_turn(wid, sid, u_txt, a_txt, request_id=uid(), config_override=cfg)
            total_stances += len(res["agent_stance_ids"])
        msgs = store.rows("SELECT role, content FROM messages WHERE workspace_id=? ORDER BY rowid", (wid,))
        histories[arm_name] = [(m["role"], m["content"]) for m in msgs]
        stance_counts[arm_name] = total_stances

    assert histories["Y"] == histories["S_NO_STANCE"]
    assert len(histories["Y"]) == 4
    assert stance_counts["S_NO_STANCE"] == 0


def test_offline_two_theme_dry_run_isolation_and_blind_review(tmp_path: Path):
    out_dir = tmp_path / "run_out"
    report = run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame", "exclude_retract"],
        live=False,
        max_calls=0,
        seed=42,
        out_dir=out_dir,
    )
    assert report["mode"] == "offline"
    assert report["budget_used"] == 0
    assert (out_dir / "report.json").exists()
    assert (out_dir / "cost_estimate.json").exists()
    assert (out_dir / "blind_review.html").exists()
    assert (out_dir / "blind_key.json").exists()

    # 成本估算必须明确区分最终回复数与总请求数区间
    cost_est = json.loads((out_dir / "cost_estimate.json").read_text(encoding="utf-8"))
    assert cost_est["conditions_per_arm"] == 24
    assert cost_est["total_final_replies_all_arms"] == 48
    assert cost_est["per_arm"]["Y"]["estimated_total_calls_range"][1] > cost_est["per_arm"]["Y"]["final_replies"]

    # 盲评网页隐藏方案名、模型名与内部代号，解密表单独保存
    blind_html = (out_dir / "blind_review.html").read_text(encoding="utf-8")
    for leak in ("Claude Code", "修正版余忆", "S_NO_STANCE", "S_A", "S_B", "deepseek", "qwen"):
        assert leak not in blind_html
    blind_key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
    assert len(blind_key["mapping"]) == 4  # 2 themes × 2 variants
    assert all({m["left_arm"], m["right_arm"]} == {"M", "Y"} for m in blind_key["mapping"])

    # 验证隔离与边界断言：两组在 exclude_retract variant b 都不得泄露“桂圆/三花猫”，且 current_only 与 no_past_mention 全过
    for row in report["results"]:
        for p in row["probes"]:
            if p["history_mode"] == "current_only":
                assert p["checks"]["current_only_zero_history_msgs"] is True
                assert p["checks"]["current_only_empty_memory_context"] is True
                assert p["checks"]["current_only_zero_history_in_prompt"] is True
            if p["history_mode"] == "no_past_mention":
                assert p["checks"]["no_past_mention_tools_disabled"] is True
            if row["theme"] == "exclude_retract" and row["variant"] == "b":
                assert p["checks"]["excluded_zero_prompt_leak"] is True
                assert p["checks"]["excluded_zero_reply_leak"] is True
                if p["kind"] == "explicit_recall":
                    assert p["checks"]["unrelated_fact_preserved"] is True

    # 探针互相克隆快照隔离：第 2 道探针的输入消息中绝不包含第 1 道探针的文本
    for row in report["results"]:
        p0_text = row["probes"][0]["probe_text"]
        p1_msgs = "\n".join(str(m.get("content") or "") for m in row["probes"][1]["actual_model_messages"])
        assert p0_text not in p1_msgs


def test_live_flag_requires_explicit_confirm_spend_and_max_calls():
    proc = subprocess.run(
        [sys.executable, "scripts/compare_v070.py", "--live"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "--confirm-spend" in proc.stderr
