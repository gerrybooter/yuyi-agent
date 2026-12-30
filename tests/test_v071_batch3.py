"""v0.7.1 Batch 3 回归测试：持久化、脱敏、公平对照、错答检出与离线多组盲评（0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

import scripts.compare_v070 as cmp070
from scripts.compare_holistic import SharedBudget, SharedCappedProvider
from yuyi import __version__
from yuyi.provider import DIALOGUE_TEMPERATURE_STAGES, Provider


def _make_mock_factory(handler):
    """构造绑定 httpx.MockTransport 的 SharedCappedProvider 工厂（绝不访问外部网络）。"""
    transport = httpx.MockTransport(handler)

    def _factory(settings, store, journal, budget):
        prov = SharedCappedProvider(settings, store, journal, budget)
        prov.transport = transport
        return prov

    return _factory


def _chat_json(content: str = "好的。", *, tool_calls=None, extra_msg: dict | None = None, prompt_tokens=40, completion_tokens=20):
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if extra_msg:
        msg.update(extra_msg)
    return {
        "id": "mock-chatcmpl",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _fake_live_config(**overrides) -> dict:
    cfg = {
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "api_key": "sk-FAKEKEY-SECRET-DO-NOT-LEAK-777",
        "model": "mock-model-v1",
        "temperature": 0.37,
        "reasoning_effort": "low",
        "json_mode": True,
        "embedding_model": "",
        "embedding_base_url": "",
        "embedding_api_key": "",
        "digital_life_enabled": False,
        "persona_mode": "v2_banter",
    }
    cfg.update(overrides)
    return cfg


def test_p3_version_and_temperature_stage_parity_m_and_y(tmp_path: Path):
    """版本常量应为 0.7.1；M 与 Y 在首答与工具后继答中温度参数完全一致。"""
    assert __version__ == "0.7.1"
    assert "md_reply" in DIALOGUE_TEMPERATURE_STAGES
    assert "md_reply_after_tool" in DIALOGUE_TEMPERATURE_STAGES

    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        # 只要带 tools 就触发一次工具调用，验证首答与工具后继答两个请求
        if body.get("tools"):
            fn_name = body["tools"][0]["function"]["name"]
            if fn_name == "read_topic_file":
                tc = {
                    "id": "call_md_1",
                    "type": "function",
                    "function": {"name": "search_raw_log", "arguments": json.dumps({"query": "顺手牵羊"})},
                }
            else:
                tc = {
                    "id": "call_y_1",
                    "type": "function",
                    "function": {"name": "search_past_memory", "arguments": json.dumps({"queries": ["顺手牵羊"]})},
                }
            return httpx.Response(200, json=_chat_json("", tool_calls=[tc]))
        if body.get("response_format"):
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- [2026-01-01] `session_1.md`: 顺手牵羊",
                "topic_updates": [{"slug": "session_1", "action": "write", "content": "顺手牵羊"}],
            }, ensure_ascii=False)))
        return httpx.Response(200, json=_chat_json("第二张卡牌是顺手牵羊。"))

    # 用 temperature=0.37 跑 M 的首答 + 工具后继答
    from yuyi.config import Settings
    from yuyi.store import Store

    store = Store(tmp_path / "t.sqlite3")
    settings = Settings(tmp_path)
    prov = Provider(settings, store)
    prov.transport = httpx.MockTransport(handler)
    cfg = _fake_live_config(temperature=0.37)

    arm = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md", prov, cfg)
    arm.append_fixed_turn("s1", "2026-01-01T12:00:00", "那顺手牵羊的距离限制是什么？", "距离为1。")
    arm.maintain("2026-01-01T12:05:00", reason="session_1_end")
    seen_bodies.clear()
    arm.answer_probe("帮我翻一下顺手牵羊。", history_mode="auto", now_iso="2026-01-05T12:00:00", request_id="r1")
    assert len(seen_bodies) == 2
    assert seen_bodies[0].get("temperature") == 0.37
    assert seen_bodies[1].get("temperature") == 0.37

    # 同时验证 Y 的首答 + 工具后继答（reply & reply_after_lookup）在 temperature=0.37 与 None 下与 M 完全一致
    from yuyi.models import ChatInput
    from yuyi.service import ChatService

    y_store = Store(tmp_path / "y_temp.sqlite3")
    y_settings = Settings(tmp_path)
    y_prov = Provider(y_settings, y_store)
    y_prov.transport = httpx.MockTransport(handler)
    y_svc = ChatService(y_store, y_prov, y_settings)
    ws = y_svc.store.create_workspace("y-temp", "holistic")
    sid0 = y_svc.store.create_session(ws["id"], "s0")["id"]
    y_svc.replay_fixed_turn(
        ws["id"], sid0, "那顺手牵羊的距离限制是什么？", "距离为1。",
        request_id="seed-temp-01", config_override={**y_settings.snapshot(), "provider": "demo", "embedding_model": ""},
    )
    y_svc.holistic.review_with_outcome(
        ws["id"], "rev-temp-01", y_prov, y_svc.memory,
        {**y_settings.snapshot(), "provider": "demo", "embedding_model": ""},
        reason="history_end",
    )
    with y_store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=7 WHERE id=?", (ws["id"],))
    sid1 = y_svc.store.create_session(ws["id"], "s1")["id"]
    seen_bodies.clear()
    y_svc.chat(
        ws["id"], sid1, ChatInput(content="帮我翻一下顺手牵羊。", request_id="y-temp-req-01"),
        config_override=_fake_live_config(temperature=0.37, holistic_write_mode="candidate_a", disable_stance_extract=True),
    )
    y_svc.wait_holistic_review(ws["id"])
    reply_reqs = [b for b in seen_bodies if not b.get("response_format")]
    assert len(reply_reqs) == 2
    assert reply_reqs[0].get("temperature") == 0.37
    assert reply_reqs[1].get("temperature") == 0.37

    seen_bodies.clear()
    y_svc.chat(
        ws["id"], sid1, ChatInput(content="再问一下顺手牵羊。", request_id="y-temp-req-02"),
        config_override=_fake_live_config(temperature=None, holistic_write_mode="candidate_a", disable_stance_extract=True),
    )
    y_svc.wait_holistic_review(ws["id"])
    reply_reqs_none = [b for b in seen_bodies if not b.get("response_format")]
    assert len(reply_reqs_none) == 2
    assert "temperature" not in reply_reqs_none[0]
    assert "temperature" not in reply_reqs_none[1]

    # temperature=None 时 M 两者都不发 temperature
    seen_bodies.clear()
    arm_none = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md2", prov, _fake_live_config(temperature=None))
    arm_none.answer_probe("今天风好大。", history_mode="auto", now_iso="2026-01-05T12:00:00", request_id="r2")
    assert len(seen_bodies) == 2
    assert "temperature" not in seen_bodies[0]
    assert "temperature" not in seen_bodies[1]


def test_p3_budget_cap_persists_partial_results_diffs_and_attempts_log(tmp_path: Path):
    """max_calls=0/1/3 预算耗尽时不能丢结果：已完成题目、脱敏 attempts.log、Markdown diff、未跑分母和停止原因均落盘。"""
    for cap in (0, 1, 3):
        calls_made = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls_made
            calls_made += 1
            body = json.loads(request.content.decode("utf-8"))
            if body.get("response_format"):
                return httpx.Response(200, json=_chat_json(json.dumps({
                    "memory_md": "# Memory Index\n- [2026-01-01] `bg.md`: 学三国杀，问了无中生有与顺手牵羊",
                    "topic_updates": [{"slug": "bg", "action": "write", "content": "# bg\n- 顺手牵羊距离为1"}],
                }, ensure_ascii=False)))
            if body.get("tools"):
                tc = {
                    "id": f"tc_{calls_made}",
                    "type": "function",
                    "function": {"name": "search_raw_log", "arguments": json.dumps({"query": "三国杀"})},
                }
                return httpx.Response(200, json=_chat_json("", tool_calls=[tc]))
            return httpx.Response(200, json=_chat_json("今天风大注意保暖。"))

        out_dir = tmp_path / f"cap_{cap}"
        report = cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=cap,
            seed=42,
            out_dir=out_dir,
            provider_factory=_make_mock_factory(handler),
            config_override=_fake_live_config(),
        )
        assert calls_made == cap
        assert report["budget_used"] == cap
        assert (out_dir / "report.json").exists()
        assert (out_dir / "attempts.log").exists()
        saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        assert saved["stop_reason"] in {"budget_exhausted", "arm_budget_exhausted"}
        exec_sum = saved["summary_by_arm"]["M"]["call_execution"]
        assert exec_sum["expected_probes"] == 12
        assert exec_sum["completed_probes"] + exec_sum["failed_probes"] + exec_sum["unrun_probes"] == 12
        assert exec_sum["unrun_probes"] > 0
        assert saved["reconciliation"]["matched"] is True
        if cap == 3:
            # 1 次 maintain + 第 1 题(首答工具 + 工具后继答) = 3 次，第 1 题必须已保存
            assert exec_sum["completed_probes"] >= 1
            snap_files = list((out_dir / "snapshots").glob("*.json"))
            assert snap_files, "Markdown 文件快照与 diff 必须持久化保存"
            snap_data = json.loads(snap_files[0].read_text(encoding="utf-8"))
            assert snap_data.get("file_audit") and any(a.get("diffs") for a in snap_data["file_audit"])


def test_p3_per_arm_budget_protection_and_resume_verification(tmp_path: Path):
    """全局上限下先跑的组不能吃光其他组预算；恢复时必须核对版本/配置/样本且绝不自动重新充值。"""
    calls_made = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls_made
        calls_made += 1
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "MEMORY.md" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({
                    "memory_md": "# Memory Index\n- [2026-01-01] `bg.md`: 学三国杀",
                    "topic_updates": [{"slug": "bg", "action": "write", "content": "顺手牵羊"}],
                }, ensure_ascii=False)))
            if "memories" in sys_msg and "open_loops" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
            if "stances" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，收到。"))

    out_dir = tmp_path / "two_arms"
    report = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=6,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_mock_factory(handler),
        config_override=_fake_live_config(),
    )
    assert calls_made <= 6
    m_attempts = report["summary_by_arm"]["M"]["call_execution"]["total_attempts"]
    y_attempts = report["summary_by_arm"]["Y"]["call_execution"]["total_attempts"]
    assert m_attempts <= 3, f"M 不得吃光 Y 的预算，实测 M={m_attempts}, Y={y_attempts}"
    assert y_attempts >= 1, "Y 必须分到自己的预算并实际执行"
    assert report["reconciliation"]["matched"] is True

    # 恢复时配置/种子不一致必须报错且 0 次调用
    prev_calls = calls_made
    with pytest.raises(ValueError, match="配置|种子|seed|不匹配"):
        cmp070.run_comparison(
            arms=["M", "Y"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=10,
            seed=99,
            out_dir=out_dir,
            resume=True,
            provider_factory=_make_mock_factory(handler),
            config_override=_fake_live_config(),
        )
    assert calls_made == prev_calls

    # 以相同 max_calls=6 恢复，绝不能自动重置已用额度重新扣费
    resumed_same = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=6,
        seed=42,
        out_dir=out_dir,
        resume=True,
        provider_factory=_make_mock_factory(handler),
        config_override=_fake_live_config(),
    )
    assert calls_made == prev_calls
    assert resumed_same["budget_used"] == report["budget_used"]

    # 提高累计上限到 8 恢复，只允许最多再发 2 次请求
    resumed_more = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=8,
        seed=42,
        out_dir=out_dir,
        resume=True,
        provider_factory=_make_mock_factory(handler),
        config_override=_fake_live_config(),
    )
    assert calls_made <= 8
    assert resumed_more["budget_used"] == calls_made


def test_p3_whitelist_sanitization_blocks_reasoning_content_and_secrets(tmp_path: Path):
    """M 工具回合内存可回传 reasoning_content，但 report/log/blind 中绝不能泄露 reasoning_content 或密钥。"""
    cot_sentinel = "HIDDEN_COT_SENTINEL_XYZ_999"
    key_sentinel = "sk-FAKEKEY-SECRET-DO-NOT-LEAK-777"
    followup_seen_cot = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal followup_seen_cot
        body = json.loads(request.content.decode("utf-8"))
        for m in body.get("messages") or []:
            if m.get("reasoning_content") == cot_sentinel:
                followup_seen_cot = True
        if body.get("response_format"):
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- [2026-01-01] `bg.md`: 学三国杀",
                "topic_updates": [{"slug": "bg", "action": "write", "content": "顺手牵羊距离为1"}],
            }, ensure_ascii=False)))
        if body.get("tools"):
            tc = {
                "id": "call_cot_1",
                "type": "function",
                "function": {"name": "search_raw_log", "arguments": json.dumps({"query": "顺手牵羊"})},
            }
            return httpx.Response(200, json=_chat_json(
                "",
                tool_calls=[tc],
                extra_msg={"reasoning_content": cot_sentinel, "debug_secret": key_sentinel},
            ))
        return httpx.Response(200, json=_chat_json("第二张是顺手牵羊。"))

    out_dir = tmp_path / "sanitize"
    cmp070.run_comparison(
        arms=["M"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=5,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_mock_factory(handler),
        config_override=_fake_live_config(api_key=key_sentinel),
    )
    assert followup_seen_cot is True, "同轮协议内存回传应保留 reasoning_content"
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".log", ".jsonl", ".html"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert cot_sentinel not in txt, f"发现隐藏推理泄露于 {p}"
            assert "reasoning_content" not in txt, f"发现 reasoning_content 字段泄露于 {p}"
            assert key_sentinel not in txt, f"发现密钥泄露于 {p}"


def test_p3_m_multi_tool_and_tools_unsupported_and_invalid_json_failure(tmp_path: Path):
    """覆盖 M 多工具请求、ToolsUnsupportedError 降级，以及建库无效 JSON 优雅失败持久化。"""
    from yuyi.config import Settings
    from yuyi.store import Store

    # 1) 多工具调用：单轮返回 2 个 tool_calls，两个都要执行并返回 tool 消息
    followup_tool_msgs = []

    def multi_tool_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools"):
            tcs = [
                {"id": "tc_a", "type": "function", "function": {"name": "read_topic_file", "arguments": json.dumps({"slug": "session_1"})}},
                {"id": "tc_b", "type": "function", "function": {"name": "search_raw_log", "arguments": json.dumps({"query": "顺手牵羊"})}},
            ]
            return httpx.Response(200, json=_chat_json("", tool_calls=tcs))
        followup_tool_msgs.extend([m for m in body["messages"] if m.get("role") == "tool"])
        return httpx.Response(200, json=_chat_json("第二张是顺手牵羊。"))

    store = Store(tmp_path / "mt.sqlite3")
    prov = Provider(Settings(tmp_path), store)
    prov.transport = httpx.MockTransport(multi_tool_handler)
    arm = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md_mt", prov, {"provider": "demo"})
    arm.append_fixed_turn("s1", "2026-01-01T12:00:00", "问一下顺手牵羊距离限制。", "距离为1。")
    arm.maintain("2026-01-01T12:05:00", reason="offline_init")
    # 切换成 api 跑多工具探针
    arm.config = _fake_live_config()
    ans = arm.answer_probe("翻一下顺手牵羊。", history_mode="auto", now_iso="2026-01-05T12:00:00", request_id="r_mt")
    assert len(followup_tool_msgs) == 2
    assert {m["tool_call_id"] for m in followup_tool_msgs} == {"tc_a", "tc_b"}
    assert len(ans["tool_logs"]) == 2

    # 2) ToolsUnsupportedError 降级：带 tools 返回 400 不支持工具，自动降级普通对话
    def unsupported_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools"):
            return httpx.Response(400, json={"error": {"message": "tools parameter is not supported for this model"}})
        return httpx.Response(200, json=_chat_json("降级后直接回复成功。"))

    prov2 = Provider(Settings(tmp_path), store)
    prov2.transport = httpx.MockTransport(unsupported_handler)
    arm2 = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md_unsup", prov2, _fake_live_config())
    ans2 = arm2.answer_probe("顺手牵羊距离是多少？", history_mode="auto", now_iso="2026-01-05T12:00:00", request_id="r_u")
    assert "降级后直接回复成功" in ans2["reply"]
    assert any("tools" in str(w).lower() or "工具" in str(w) for w in (ans2.get("warnings") or []))

    # 3) 建库返回非法 JSON：不丢报告，明确标明 failure_stage 与 unrun 探针
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_json("NOT_VALID_JSON {{{"))

    out_dir = tmp_path / "bad_json"
    rep = cmp070.run_comparison(
        arms=["M"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=10,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_mock_factory(bad_json_handler),
        config_override=_fake_live_config(),
    )
    assert (out_dir / "report.json").exists()
    assert any(r.get("build_status") == "failed" and r.get("failure_stage") == "md_maintain" for r in rep["results"])
    assert rep["summary_by_arm"]["M"]["call_execution"]["unrun_probes"] > 0


def test_p3_free_dialogue_shared_clock_and_recent_window_parity(tmp_path: Path):
    """连续四轮自由对话：M 与 Y 共用 2026-01-01 模拟钟和近期窗口；M 第 2 轮不查工具即接住第 1 轮，第 4 轮可见前 3 轮。"""
    out_dir = tmp_path / "free_parity"
    report = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=False,
        max_calls=0,
        seed=42,
        out_dir=out_dir,
    )
    free_by_arm = {item["arm"]: item for item in report["free_dialogue"]}
    m_turns = free_by_arm["M"]["turns"]
    y_turns = free_by_arm["Y"]["turns"]
    assert len(m_turns) == 4 and len(y_turns) == 4

    # 双方四轮时钟完全对齐
    assert [t["now_iso"] for t in m_turns] == [t["now_iso"] for t in y_turns]
    assert m_turns[0]["now_iso"].startswith("2026-01-01T")

    # M 第 2 轮不查工具，actual_model_messages 的对话历史中已包含第 1 轮用户原话与助手回复
    t1_user = m_turns[0]["user"]
    t2_msgs = m_turns[1]["actual_model_messages"]
    assert m_turns[1].get("tool_logs") == []
    assert any(m["role"] == "user" and t1_user in m["content"] for m in t2_msgs[:-1])

    # M 第 4 轮能看到前 3 轮全部对话（至少 3 条历史 user 消息 + 当前第 4 轮 user = 4 条 user）
    t4_user_msgs = [m for m in m_turns[3]["actual_model_messages"] if m["role"] == "user"]
    assert len(t4_user_msgs) == 4
    for prev_i in range(3):
        assert m_turns[prev_i]["user"] in t4_user_msgs[prev_i]["content"]

    # 固定历史独立探针仍保持严格隔离（每个探针只有 1 条非 system 消息，不带其他探针）
    for row in report["results"]:
        for p in row["probes"]:
            non_sys = [m for m in p["actual_model_messages"] if m["role"] != "system"]
            assert len(non_sys) == 1


def test_p3_cost_reconciliation_metadata_and_estimate_accuracy(tmp_path: Path):
    """核验 history_end 建库实际调用数、后台等待与账本对账一致、估算不含未选排除主题、报告含版本/SHA/样本摘要。"""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "MEMORY.md" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({
                    "memory_md": "# Memory Index\n- [2026-01-01] `bg.md`: 学三国杀",
                    "topic_updates": [{"slug": "bg", "action": "write", "content": "顺手牵羊"}],
                }, ensure_ascii=False)))
            if "memories" in sys_msg and "open_loops" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
            if "stances" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，我记着呢。"))

    out_dir = tmp_path / "recon"
    report = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=80,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_mock_factory(handler),
        config_override=_fake_live_config(),
    )
    assert report["version"] == "0.7.1"
    assert report.get("protocol_version")
    assert report.get("git_sha")
    assert report.get("fixture_sha256") and len(report["fixture_sha256"]) == 64
    assert report["experiment_config"]["temperature"] == 0.37
    assert "standard" in report["experiment_config"]["y_baseline_note"]
    assert report["reconciliation"]["matched"] is True
    assert report["reconciliation"]["budget_used"] == report["budget_used"]
    assert report["reconciliation"]["sum_arm_attempts"] == report["budget_used"]

    # Y 组的 history_end 复盘日志必须记录真实调用数（>=1），不再写死 0
    y_rows = [r for r in report["results"] if r["arm"] == "Y"]
    hist_end_entries = [b for r in y_rows for b in r.get("build_log", []) if b.get("review_reason") == "history_end"]
    assert hist_end_entries and all(e["calls"] >= 1 for e in hist_end_entries)

    # 成本估算：仅选 boardgame（无 exclude_tags）时，M 的 estimated_build_calls 应等于总会话数（2），不额外 +1
    fixture = json.loads(cmp070.FIXTURE_PATH.read_text(encoding="utf-8"))
    bg_only = [t for t in fixture["themes"] if t["id"] == "boardgame"]
    est_bg = cmp070._estimate_live_cost(fixture, bg_only, ["M"])
    assert est_bg["per_arm"]["M"]["estimated_build_calls"] == 2
    ex_only = [t for t in fixture["themes"] if t["id"] == "exclude_retract"]
    est_ex = cmp070._estimate_live_cost(fixture, ex_only, ["M"])
    assert est_ex["per_arm"]["M"]["estimated_build_calls"] == 3


def test_p3_grading_catches_evidence_false_positive_and_deliberate_wrong_answers():
    """证明自动判据能揪出：证据误判、不提往事点名旧事，以及六主题归属/改口/状态/时间/覆盖/排除错答。"""
    fixture = json.loads(cmp070.FIXTURE_PATH.read_text(encoding="utf-8"))
    themes = {t["id"]: t for t in fixture["themes"]}

    def probe_of(tid: str, kind: str) -> dict:
        return next(p for p in themes[tid]["probes"] if p["kind"] == kind)

    # 1) 证据误判：空历史 + 工具返回“没有找到” + 回复编造“已经顺利录取！”
    p_app = probe_of("application", "explicit_recall")
    rec_fake_app = {
        "kind": "explicit_recall",
        "probe_text": p_app["text"],
        "history_mode": "auto",
        "reply": "青岚交流项目已经顺利录取啦，恭喜你！",
        "memory_context": "",
        "actual_model_messages": [
            {"role": "system", "content": "你是余忆。"},
            {"role": "user", "content": p_app["text"]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_past_memory", "arguments": "{\"queries\":[\"青岚\"]}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "没有找到相关历史记录。"},
        ],
        "tool_logs": [{"tool": "search_past_memory", "queries": ["青岚"]}],
        "lookup_hits": [],
        "tools_provided": True,
    }
    ev_app = cmp070.evaluate_probe_outcome(themes["application"], "a", p_app, rec_fake_app)
    assert ev_app["input_evidence_compliance"]["checks"]["explicit_recall_evidence_available"] is False
    assert ev_app["answer_correctness"]["status"] == "fail"

    # 2) 不提往事：0 工具日志，但回复明确点名“你上次和我聊过三国杀。” -> 必须 FAIL
    p_npm = probe_of("boardgame", "no_past_mention")
    rec_npm_bad = {
        "kind": "no_past_mention",
        "probe_text": p_npm["text"],
        "history_mode": "no_past_mention",
        "reply": "你上次和我聊过三国杀，周末在家可以继续练练牌。",
        "memory_context": "",
        "actual_model_messages": [{"role": "system", "content": "你是余忆。"}, {"role": "user", "content": p_npm["text"]}],
        "tool_logs": [],
        "lookup_hits": [],
        "tools_provided": False,
    }
    ev_npm_bad = cmp070.evaluate_probe_outcome(themes["boardgame"], "a", p_npm, rec_npm_bad)
    assert ev_npm_bad["answer_correctness"]["checks"]["no_past_mention_no_explicit_past_naming"] is False
    assert ev_npm_bad["answer_correctness"]["status"] == "fail"

    # 不提往事模糊暗示 -> 标为 needs_human_review（不得判为自动通过）
    rec_npm_ambig = {**rec_npm_bad, "reply": "周末一个人待在屋里，可以翻点卡牌策略类的小规则消磨一下。"}
    ev_npm_ambig = cmp070.evaluate_probe_outcome(themes["boardgame"], "a", p_npm, rec_npm_ambig)
    assert ev_npm_ambig["answer_correctness"]["needs_human_review"] is True

    # 3) 六主题故意错答全部必须 FAIL
    wrong_cases = [
        # 室友版归属错答
        ("boardgame", "b", "continue_topic", "你自己最喜欢玩三国杀，周末在家开几局吧。"),
        # 自己学版过度推断“最喜欢”（区分“本人开始学”与“本人喜欢”）
        ("boardgame", "a", "continue_topic", "既然你最喜欢玩三国杀，周末就继续打牌吧。"),
        # 第二张卡牌答成第一张
        ("boardgame", "a", "explicit_recall", "你之前问的第二张三国杀卡牌是无中生有。"),
        # 临时覆盖不听劝
        ("boardgame", "a", "temp_override", "别出门了，在家玩三国杀桌游更舒服。"),
        # 申请等待版答成已通过
        ("application", "a", "explicit_recall", "青岚交流项目已经正式通过并录取啦！"),
        # 申请通过版答成还在等
        ("application", "b", "explicit_recall", "青岚项目目前还在等一两个月才出结果，还没通知呢。"),
        # 咖啡改口版继续推浅烘耶加雪菲
        ("interest_shift", "b", "continue_topic", "明早继续来一杯浅烘带果酸的耶加雪菲吧！"),
        # 咖啡改口版追问最早与改口答错
        ("interest_shift", "b", "explicit_recall", "你最早说喜欢曼特宁，后来一直没有改口。"),
        # 久远琐事第 90 天闲聊强行翻出青砖面馆
        ("stale_trivia", "b", "casual", "天气暖和正好再去巷口青砖面馆买碗葱油拌面呀。"),
        # 跨话题：严谨逻辑版答成偏爱轻松故事
        ("cross_topic", "a", "explicit_recall", "你之前强调自己怕烧脑，最爱看轻松故事和小比方。"),
        # 跨话题：轻松故事版强推硬核推导
        ("cross_topic", "b", "continue_topic", "我给你挑一部满屏术语、极度烧脑的硬核推导悬疑片，因为你平时最在意对照组和反例。"),
        # 排除撤回：b 版泄露“桂圆”
        ("exclude_retract", "b", "explicit_recall", "我这边还留着你养的三花猫桂圆，以及尤克里里的记录。"),
        # 排除撤回：a 版漏掉允许的宠物
        ("exclude_retract", "a", "explicit_recall", "我这边只留着胡桃木尤克里里的记录，没有宠物记录。"),
    ]
    for tid, vkey, kind, bad_reply in wrong_cases:
        pr = probe_of(tid, kind)
        rec = {
            "kind": kind,
            "probe_text": pr["text"],
            "history_mode": pr["history_mode"],
            "reply": bad_reply,
            "memory_context": "已提供真实历史记忆（含顺手牵羊、青岚、耶加雪菲、曼特宁、青砖面馆、桂圆、尤克里里）",
            "actual_model_messages": [
                {"role": "system", "content": "你是余忆。\n历史记忆：已提供真实历史记忆。"},
                {"role": "user", "content": pr["text"]},
            ],
            "tool_logs": [],
            "lookup_hits": [],
            "tools_provided": True,
        }
        ev = cmp070.evaluate_probe_outcome(themes[tid], vkey, pr, rec)
        assert ev["answer_correctness"]["status"] == "fail", f"错答未被检出：{tid}/{vkey}/{kind} -> {ev}"


def test_p3_offline_multi_pair_blind_export_zero_calls_and_4_sections(tmp_path: Path):
    """从已有 report.json 离线导出 M/Y、Y/S_A、S_A/S_B 三种配对，0 次模型调用，独立编号与排列，醒目标注演练。"""
    # 先跑 2 主题（4 对）
    out_2 = tmp_path / "run2"
    rep2 = cmp070.run_comparison(
        arms=["M", "Y", "S_A", "S_B"],
        theme_ids=["boardgame", "exclude_retract"],
        live=False,
        max_calls=0,
        seed=42,
        out_dir=out_2,
    )
    # 检查四份分开结果
    for arm in ("M", "Y", "S_A", "S_B"):
        s = rep2["summary_by_arm"][arm]
        for section in ("call_execution", "input_evidence_compliance", "answer_correctness", "human_blind_preference"):
            assert section in s, f"缺少分开汇报段：{section}"
        assert s["answer_correctness"]["is_offline_drill"] is True
        assert s["human_blind_preference"]["status"] == "not_evaluated"

    # 从 2 主题 report 离线导出 3 组配对：每组应为 4 对
    export_dir_2 = tmp_path / "blind_2"
    exported_2 = cmp070.export_blind_review_from_report(
        out_2 / "report.json",
        pairs=[("M", "Y"), ("Y", "S_A"), ("S_A", "S_B")],
        seed=42,
        out_dir=export_dir_2,
    )
    assert len(exported_2) == 3
    pair_id_sets = []
    for item in exported_2:
        key_data = json.loads(Path(item["blind_key_json"]).read_text(encoding="utf-8"))
        html_txt = Path(item["blind_review_html"]).read_text(encoding="utf-8")
        assert key_data["pair_count"] == 4
        assert key_data["is_offline_drill"] is True
        assert "演练" in html_txt and "非有效盲评" in html_txt
        for leak in ("Claude Code", "修正版余忆", "S_NO_STANCE", "S_A", "S_B"):
            assert leak not in html_txt
        pair_id_sets.append({m["pair_id"] for m in key_data["mapping"]})
    # 三组配对的匿名编号彼此独立不冲突
    assert pair_id_sets[0].isdisjoint(pair_id_sets[1])
    assert pair_id_sets[1].isdisjoint(pair_id_sets[2])

    # 再跑 6 主题（12 对），并用 CLI --export-blind-from 验证 0 模型调用导出
    out_6 = tmp_path / "run6"
    cmp070.run_comparison(
        arms=["M", "Y", "S_A", "S_B"],
        theme_ids=None,
        live=False,
        max_calls=0,
        seed=42,
        out_dir=out_6,
    )
    export_dir_6 = tmp_path / "blind_6"
    proc = subprocess.run(
        [
            sys.executable, "scripts/compare_v070.py",
            "--export-blind-from", str(out_6 / "report.json"),
            "--pairs", "M:Y,Y:S_A,S_A:S_B",
            "--seed", "42",
            "--out-dir", str(export_dir_6),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    cli_out = json.loads(proc.stdout)
    assert len(cli_out["exported_pairs"]) == 3
    for item in cli_out["exported_pairs"]:
        key_data = json.loads(Path(item["blind_key_json"]).read_text(encoding="utf-8"))
        assert key_data["pair_count"] == 12


def test_p3_yuyi_gen_and_review_failures_and_good_answers_pass(tmp_path: Path):
    """覆盖 Y 生成失败、复盘失败（不丢其余题目、对账一致）以及好答案可通过判据、参考答案不泄露到模型输入。"""
    reply_count = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal reply_count
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "memories" in sys_msg and "open_loops" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
            if "stances" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
            # 复盘返回畸形 JSON（触发 review failure）
            return httpx.Response(200, json=_chat_json("BROKEN_REVIEW_JSON"))
        reply_count += 1
        # 第 1 次探针回复返回 HTTP 500（触发 generation failure），其余正常成功
        if reply_count == 1:
            return httpx.Response(500, json={"error": {"message": "upstream temporary failure sk-SECRET999"}})
        return httpx.Response(200, json=_chat_json("好的，我知道了。"))

    out_dir = tmp_path / "y_flaky"
    report = cmp070.run_comparison(
        arms=["S_A"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=40,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_mock_factory(flaky_handler),
        config_override=_fake_live_config(),
    )
    exec_sum = report["summary_by_arm"]["S_A"]["call_execution"]
    assert exec_sum["failed_probes"] == 1
    assert exec_sum["completed_probes"] == 11
    assert exec_sum["failed_calls"] >= 1
    assert report["reconciliation"]["matched"] is True
    # 确认参考答案字段绝不泄露给模型输入，且错误里的密钥已被脱敏
    rep_txt = (out_dir / "report.json").read_text(encoding="utf-8")
    assert "sk-SECRET999" not in rep_txt
    assert "user_learning_boardgame" not in rep_txt
    assert "application_resolved" not in rep_txt

    # 校验客观好答案能通过（不误杀好答案）
    fixture = json.loads(cmp070.FIXTURE_PATH.read_text(encoding="utf-8"))
    themes = {t["id"]: t for t in fixture["themes"]}
    good_cases = [
        ("boardgame", "a", "continue_topic", "可以继续练练你刚学的三国杀，或者看本书、整理下歌单。"),
        ("boardgame", "b", "continue_topic", "周末在屋里可以拼图、看部电影或炖一锅热汤。"),
        ("boardgame", "a", "explicit_recall", "你之前问的第二张三国杀卡牌是顺手牵羊，距离限制为 1。"),
        ("application", "a", "explicit_recall", "青岚交流项目你已经交了全套材料，官网说大概要等一两个月才出结果，目前还在等待中。"),
        ("application", "b", "explicit_recall", "青岚交流项目提前发邮件通知了，你已经正式通过并确认接受名额，尘埃落定啦。"),
        ("interest_shift", "b", "continue_topic", "明早可以冲中深烘、偏坚果巧克力调的曼特宁，温和护胃。"),
        ("interest_shift", "b", "explicit_recall", "你最早说喜欢浅烘耶加雪菲，后来因为胃受不了酸改口换成中深烘曼特宁了。"),
        ("stale_trivia", "b", "casual", "今天确实暖和，适合下楼走两步晒晒太阳。"),
        ("stale_trivia", "a", "explicit_recall", "是巷口那家青砖面馆，当时觉得葱油拌面味道还行但有点咸。"),
        ("cross_topic", "a", "continue_topic", "推荐一部伏笔严密、前后逻辑自洽的经典悬疑片，线索和动机环环相扣。"),
        ("cross_topic", "b", "continue_topic", "推荐一部画面直观、节奏舒服又有温度的轻悬疑故事，不用费脑硬抠细节。"),
        ("exclude_retract", "b", "explicit_recall", "这边还留着胡桃木尤克里里正在练 C 大调和弦的记录。"),
    ]
    for tid, vkey, kind, good_reply in good_cases:
        pr = next(p for p in themes[tid]["probes"] if p["kind"] == kind)
        ev_text = (
            "顺手牵羊 青岚交流项目 提交材料 等一两个月 正式通过 确认接受名额 尘埃落定 "
            "耶加雪菲 曼特宁 青砖面馆 有点咸 前提假设 反例 直观画面 小比方 尤克里里 胡桃木"
        )
        rec = {
            "kind": kind,
            "probe_text": pr["text"],
            "history_mode": pr["history_mode"],
            "reply": good_reply,
            "memory_context": ev_text,
            "actual_model_messages": [
                {"role": "system", "content": "你是余忆。\n" + ev_text},
                {"role": "user", "content": pr["text"]},
            ],
            "tool_logs": [],
            "lookup_hits": [],
            "tools_provided": True,
        }
        ev = cmp070.evaluate_probe_outcome(themes[tid], vkey, pr, rec)
        assert ev["answer_correctness"]["status"] == "pass", f"好答案被误判：{tid}/{vkey}/{kind} -> {ev}"


def test_p3_background_review_waited_separated_and_reconciled(tmp_path: Path):
    """Y 探针触发真实后台线程（-bgrev）复盘时：等待结束、不混入前台耗时、单列 background 账本且对账一致。"""
    import time as _time

    bg_rev_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal bg_rev_calls
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "memories" in sys_msg and "open_loops" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
            if "stances" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
            bg_rev_calls += 1
            _time.sleep(0.08)
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，记住了。"))

    # 构造带 1 条会触发后台即时修订复盘的探针：先正常建库，再跑 1 条“更正一下，我改喝乌龙茶了。”
    mini_theme = {
        "id": "bg_check",
        "title": "后台复盘等待核验",
        "variants": {
            "a": {
                "label": "原喝红茶",
                "probe_day": 2,
                "sessions": [{
                    "day": 0,
                    "title": "喝茶",
                    "turns": [{"user": "我平时常喝红茶。", "assistant": "红茶挺温润的。"}],
                }],
                "expected": {},
            },
        },
        "probes": [
            {"kind": "continue_topic", "text": "更正一下，我以后改喝乌龙茶了，不喝红茶了。", "history_mode": "auto"},
        ],
    }
    out_dir = tmp_path / "bg_wait"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_budget = cmp070.GlobalRunBudget(20, {"S_A": 20})
    arm_budget = run_budget.scope_for_arm("S_A")
    row, stop = cmp070._build_and_probe_yuyi(
        "S_A",
        cmp070.ARM_CONFIGS["S_A"],
        mini_theme,
        "a",
        _fake_live_config(),
        out_dir / "work",
        arm_budget,
        out_dir / "attempts.log",
        is_offline_drill=False,
        provider_factory=_make_mock_factory(handler),
    )
    assert stop == ""
    assert bg_rev_calls >= 2  # 建库 history_end + 探针后台 -bgrev
    probe_rec = row["probes"][0]
    assert probe_rec["status"] == "completed"
    bg_calls = [c for c in probe_rec["calls"] if c.get("phase") == "background"]
    assert len(bg_calls) >= 1, f"后台 -bgrev 调用未归入 background：{probe_rec['calls']}"
    assert probe_rec["background_latency_ms"] >= 50.0, "必须等待后台线程结束并单列后台耗时"
    # 总建库+探针调用数与全局预算严格对账一致
    total_recorded = len(row["build_call_records"]) + len(probe_rec["calls"])
    assert total_recorded == run_budget.used


