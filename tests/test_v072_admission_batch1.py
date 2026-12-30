"""v0.7.2 小样准入第一批回归测试（A1 建库阶段资格、A2 M 排除重建防回填、A3 复盘坏片段不静默丢弃、中断账本与非空目录保护；0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import scripts.compare_v070 as cmp070
from scripts.compare_holistic import SharedCappedProvider
from yuyi.config import Settings
from yuyi.holistic import HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import ChatInput
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid, utcnow


def _chat_json(content: str = "好的。"):
    return {
        "id": "mock-chat",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 12},
    }


def _mock_cfg(**overrides) -> dict:
    cfg = {
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "api_key": "sk-MOCK-ADMISSION-072",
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


def _make_factory(handler):
    transport = httpx.MockTransport(handler)

    def _factory(settings, store, journal, budget):
        p = SharedCappedProvider(settings, store, journal, budget)
        p.transport = transport
        return p

    return _factory


def _classify_stage(body: dict) -> str:
    msgs = body.get("messages") or []
    sys_msg = str(msgs[0].get("content") or "") if msgs else ""
    if body.get("response_format"):
        if "MEMORY.md" in sys_msg:
            return "md_maintain"
        if "open_loops" in sys_msg and "memories" in sys_msg:
            return "extract"
        if "stances" in sys_msg and "余忆本轮回复" in sys_msg:
            return "extract_stance"
        if "unchanged" in sys_msg and "retract_claim_ids" in sys_msg:
            return "holistic_review"
    return "reply"


# ---------------------------------------------------------------------------
# A1: Y 建库阶段结构化结果（抽取 / 立场 / 自动复盘 / 末次复盘）与正常空结果/跳过对照
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fault_mode", ["first_turn_500", "all_500", "all_invalid_200"])
def test_a1_y_build_extract_failures_disqualify_variant_and_block_blind_pairs(tmp_path: Path, fault_mode: str):
    """Y 建库抽取遇 HTTP 500 或 HTTP 200 非法 JSON 时必须标建库失败、后续探针 unrun、剔出盲评并保留原因与分母。"""
    extract_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal extract_calls
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "md_maintain":
            return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "# Memory Index\n- bg", "topic_updates": []})))
        if stage == "extract":
            extract_calls += 1
            if fault_mode == "all_500":
                return httpx.Response(500, json={"error": {"message": "extract upstream 500"}})
            if fault_mode == "all_invalid_200":
                return httpx.Response(200, json=_chat_json("INVALID"))
            if fault_mode == "first_turn_500" and extract_calls in (1, 2):
                # 首次在 variant a 第 1 轮失败后该变体中止，第 2 次即 variant b 第 1 轮也注入失败
                return httpx.Response(500, json={"error": {"message": "first turn extract 500"}})
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        if stage == "extract_stance":
            return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
        if stage == "holistic_review":
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，我知道了。"))

    out_dir = tmp_path / f"a1_{fault_mode}"
    report = cmp070.run_comparison(
        arms=["M", "Y"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=120,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_factory(handler),
        config_override=_mock_cfg(),
    )
    y_rows = [r for r in report["results"] if r["arm"] == "Y"]
    assert len(y_rows) == 2
    for row in y_rows:
        assert row["build_status"] == "failed", f"{fault_mode} 下 {row['variant']} 不应建库成功：{row}"
        assert row["build_eligible_for_comparison"] is False
        assert row["failure_stage"] == "extract"
        assert row["build_failures"] >= 1
        assert all(p["status"] == "unrun" for p in row["probes"])
    y_exec = report["summary_by_arm"]["Y"]["call_execution"]
    assert "extract" in y_exec["failure_stages"]
    assert y_exec["completed_probes"] == 0
    assert y_exec["unrun_probes"] == 12
    assert report["stop_reason"] != "completed"
    assert report["reconciliation"]["matched"] is True

    exported = cmp070.export_blind_review_from_report(
        out_dir / "report.json", pairs=[("M", "Y")], seed=42, out_dir=tmp_path / f"blind_{fault_mode}",
    )
    assert exported[0]["pair_count"] == 0
    key = json.loads(Path(exported[0]["blind_key_json"]).read_text(encoding="utf-8"))
    assert key["skipped_ineligible_count"] == 2
    assert all("Y" in item["reason"] for item in key["skipped_ineligible_pairs"])


def test_a1_only_variant_a_fails_keeps_variant_b_eligible_and_stance_auto_review_gated(tmp_path: Path):
    """仅 variant a 抽取失败时 b 仍正常入盲评；触发的立场抽取与自动复盘失败同样使该变体失效；A/B 策略跳过不算失败。"""
    # 1) 仅 variant a 第 1 轮 extract 500 -> a 失败、b 正常并产出 1 对盲评（boardgame a/b 各 1 对）
    ext_count = 0

    def handler_only_a(request: httpx.Request) -> httpx.Response:
        nonlocal ext_count
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "md_maintain":
            return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "# Memory Index\n- bg", "topic_updates": []})))
        if stage == "extract":
            ext_count += 1
            if ext_count == 1:
                return httpx.Response(500, json={"error": {"message": "only variant a fail"}})
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        if stage == "extract_stance":
            return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
        if stage == "holistic_review":
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，我知道了。"))

    out_ab = tmp_path / "only_a_fails"
    rep_ab = cmp070.run_comparison(
        arms=["M", "Y", "S_A"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=180,
        seed=42,
        out_dir=out_ab,
        arm_budgets={"M": 40, "Y": 100, "S_A": 40},
        provider_factory=_make_factory(handler_only_a),
        config_override=_mock_cfg(),
    )
    y_a = next(r for r in rep_ab["results"] if r["arm"] == "Y" and r["variant"] == "a")
    y_b = next(r for r in rep_ab["results"] if r["arm"] == "Y" and r["variant"] == "b")
    sa_rows = [r for r in rep_ab["results"] if r["arm"] == "S_A"]
    assert y_a["build_status"] == "failed" and y_a["build_eligible_for_comparison"] is False
    assert y_b["build_status"] == "completed" and y_b["build_eligible_for_comparison"] is True
    assert sum(1 for p in y_b["probes"] if p["status"] == "completed") == 6
    # S_A 按策略跳过普通轮抽取与立场抽取，绝不可误算失败
    assert all(r["build_status"] == "completed" and r["build_eligible_for_comparison"] is True for r in sa_rows)
    assert rep_ab["reconciliation"]["matched"] is True

    exp = cmp070.export_blind_review_from_report(
        out_ab / "report.json", pairs=[("M", "Y")], seed=42, out_dir=tmp_path / "blind_only_a",
    )
    assert exp[0]["pair_count"] == 1
    key = json.loads(Path(exp[0]["blind_key_json"]).read_text(encoding="utf-8"))
    assert key["skipped_ineligible_count"] == 1
    assert key["skipped_ineligible_pairs"][0]["variant"] == "a"

    # 2) 已触发的 stance 抽取返回 HTTP 200 INVALID -> 该变体建库失败且后续探针 unrun
    stance_theme = {
        "id": "stance_synth",
        "title": "立场抽取合成主题",
        "variants": {
            "a": {
                "label": "a",
                "probe_day": 1,
                "sessions": [{
                    "day": 0,
                    "title": "s1",
                    "turns": [{
                        "user": "你平时看小说更看重文笔还是结构？",
                        "assistant": "我更偏爱结构扎实、前后呼应的写法，我不太喜欢空洞堆砌辞藻的段落。",
                    }],
                }],
            },
        },
        "probes": [{
            "kind": "casual",
            "text": "今天天气还不错。",
            "history_mode": "auto",
        }],
    }

    def handler_stance_bad(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "extract":
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        if stage == "extract_stance":
            return httpx.Response(200, json=_chat_json("NOT_JSON"))
        if stage == "holistic_review":
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的。"))

    st_budget = cmp070.GlobalRunBudget(20, {"Y": 20}).scope_for_arm("Y")
    row_st, _ = cmp070._build_and_probe_yuyi(
        "Y",
        cmp070.ARM_CONFIGS["Y"],
        stance_theme,
        "a",
        _mock_cfg(),
        tmp_path / "stance_bad_work",
        st_budget,
        tmp_path / "stance_attempts.log",
        is_offline_drill=False,
        provider_factory=_make_factory(handler_stance_bad),
    )
    assert row_st["build_status"] == "failed"
    assert row_st["build_eligible_for_comparison"] is False
    assert row_st["failure_stage"] == "extract_stance"
    assert row_st["build_log"][0]["stage_outcomes"]["extract_stance"]["status"] == "parse_error"
    assert all(p["status"] == "unrun" for p in row_st["probes"])

    # 3) 自动复盘在建库中途（第 5 轮）触发并被拒收 -> 该变体立即标建库失败并跳过后续轮次与探针
    five_turn_theme = {
        "id": "auto_rev_synth",
        "title": "五轮自动复盘合成主题",
        "variants": {
            "a": {
                "label": "a",
                "probe_day": 1,
                "sessions": [{
                    "day": 0,
                    "title": "s1",
                    "turns": [
                        {"user": f"第 {i} 轮聊聊日常散步见闻。", "assistant": "听着挺轻松的。"}
                        for i in range(1, 7)
                    ],
                }],
            },
        },
        "probes": [{"kind": "casual", "text": "今天风挺大。", "history_mode": "auto"}],
    }

    def handler_auto_rev_bad(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "extract":
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        if stage == "extract_stance":
            return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
        if stage == "holistic_review":
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": False, "claims": [], "episodes": []})))
        return httpx.Response(200, json=_chat_json("好的。"))

    auto_budget = cmp070.GlobalRunBudget(30, {"Y": 30}).scope_for_arm("Y")
    row_auto, _ = cmp070._build_and_probe_yuyi(
        "Y",
        cmp070.ARM_CONFIGS["Y"],
        five_turn_theme,
        "a",
        _mock_cfg(),
        tmp_path / "auto_rev_work",
        auto_budget,
        tmp_path / "auto_rev_attempts.log",
        is_offline_drill=False,
        provider_factory=_make_factory(handler_auto_rev_bad),
    )
    assert row_auto["build_status"] == "failed"
    assert row_auto["build_eligible_for_comparison"] is False
    assert row_auto["failure_stage"] == "holistic_review"
    # 第 5 轮自动复盘失败后立即中止建库，不继续白跑第 6 轮
    assert len(row_auto["build_log"]) == 5
    assert row_auto["build_log"][4]["stage_outcomes"]["holistic_review"]["status"] == "rejected"
    assert all(p["status"] == "unrun" for p in row_auto["probes"])

    # 4) 日常聊天 chat() 在 extract 返回 HTTP 500 时仍可正常回复（不破坏产品韧性）
    store = Store(tmp_path / "daily_chat.sqlite3")
    settings = Settings(tmp_path)
    def handler_chat_ext_fail(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "extract":
            return httpx.Response(500, json={"error": {"message": "extract down"}})
        if stage == "extract_stance":
            return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
        return httpx.Response(200, json=_chat_json("嗯，我在听呢。"))
    svc = ChatService(store, Provider(settings, store, transport=httpx.MockTransport(handler_chat_ext_fail)), settings)
    wid = store.create_workspace("chat", "holistic", holistic_mode="standard")["id"]
    sid = store.create_session(wid, "s1")["id"]
    res = svc.chat(wid, sid, ChatInput(content="今天散步看到很多银杏叶。", request_id=uid()), config_override=_mock_cfg())
    assert res["message"]["content"] == "嗯，我在听呢。"
    assert res["debug"]["warnings"]


# ---------------------------------------------------------------------------
# A2: M 排除后重建失败防旧索引回填，以及合法空记忆与正常重建对照
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_rebuild_payload",
    [
        {},
        {"topic_updates": []},
        {"memory_md": "# only index"},
        {"memory_md": 123, "topic_updates": []},
        {"memory_md": "# ok", "topic_updates": "not_a_list"},
        {"memory_md": "# ok", "topic_updates": ["bad_entry"]},
    ],
)
def test_a2_m_exclude_rebuild_invalid_output_fails_build_and_never_leaks_old_index(
    tmp_path: Path, bad_rebuild_payload: dict,
):
    """M 排除后强制重建返回空对象/缺字段/非法类型时必须建库失败、清空旧索引与旧专题、停跑探针并剔出盲评。"""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "md_maintain":
            user_payload = json.loads(body["messages"][1]["content"])
            valid_msgs = user_payload.get("valid_dialogue_messages") or []
            # b 变体排除宠物后仅剩 2 条尤克里里消息 -> 注入坏重建输出
            if len(valid_msgs) == 2 and all("桂圆" not in m["content"] for m in valid_msgs):
                return httpx.Response(200, json=_chat_json(json.dumps(bad_rebuild_payload, ensure_ascii=False)))
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- 我养了一只叫桂圆的三花猫，也弹尤克里里",
                "topic_updates": [{"slug": "pet", "action": "write", "content": "三花猫桂圆"}],
            }, ensure_ascii=False)))
        return httpx.Response(200, json=_chat_json("好的。"))

    out_dir = tmp_path / "a2_bad"
    report = cmp070.run_comparison(
        arms=["M"],
        theme_ids=["exclude_retract"],
        live=True,
        max_calls=40,
        seed=42,
        out_dir=out_dir,
        provider_factory=_make_factory(handler),
        config_override=_mock_cfg(),
    )
    row_a = next(r for r in report["results"] if r["variant"] == "a")
    row_b = next(r for r in report["results"] if r["variant"] == "b")
    assert row_a["build_status"] == "completed" and row_a["build_eligible_for_comparison"] is True
    assert row_b["build_status"] == "failed", f"坏重建 {bad_rebuild_payload} 应使 b 建库失败"
    assert row_b["build_eligible_for_comparison"] is False
    assert row_b["failure_stage"] == "md_exclude_rebuild"
    assert all(p["status"] == "unrun" for p in row_b["probes"])

    # 快照中旧索引与旧专题不得继续保留被排除的“桂圆”
    snap_b = json.loads(Path(row_b["snapshot_file"]).read_text(encoding="utf-8"))
    assert "桂圆" not in snap_b["MEMORY.md"]
    assert "pet.md" not in snap_b["topics"]
    assert all("桂圆" not in txt for txt in snap_b["topics"].values())


def test_a2_m_legal_empty_rebuild_never_backfills_and_valid_rebuild_preserves_ukulele(tmp_path: Path):
    """M 排除后合法空记忆 {"memory_md":"","topic_updates":[]} 绝不回填旧索引；正常重建清除桂圆并保留尤克里里。"""
    # 1) 合法空记忆 {"memory_md": "", "topic_updates": []}：不报错、不回填旧索引中的“桂圆”
    store_e = Store(tmp_path / "empty_m.sqlite3")
    settings_e = Settings(tmp_path)
    calls = 0

    def handler_empty(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- 我养了一只叫桂圆的三花猫，也弹尤克里里",
                "topic_updates": [{"slug": "pet", "action": "write", "content": "桂圆三花猫"}],
            }, ensure_ascii=False)))
        return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "", "topic_updates": []})))

    prov_e = Provider(settings_e, store_e, transport=httpx.MockTransport(handler_empty))
    arm = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md_empty", prov_e, _mock_cfg())
    u_cat, _ = arm.append_fixed_turn("s1", "2026-01-01T12:00:00", "我养了一只叫桂圆的三花猫。", "三花猫桂圆好可爱！")
    arm.append_fixed_turn("s1", "2026-01-01T12:05:00", "最近也在弹尤克里里。", "尤克里里声音很清脆。")
    arm.maintain("2026-01-01T12:10:00")
    arm.exclude_message(u_cat, "2026-01-02T12:00:00")
    snap = arm.snapshot_files()
    assert snap["MEMORY.md"] == ""
    assert "桂圆" not in snap["MEMORY.md"]
    assert snap["topics"] == {}
    assert "桂圆" not in arm.read_topic_file("pet")
    assert arm.search_raw_log("桂圆") == []
    assert any("尤克里里" in h["content"] for h in arm.search_raw_log("尤克里里"))

    # 2) 排除重建失败后，即使有人直接调用 read_topic_file / snapshot_files 也不得再读到旧材料
    calls2 = 0
    def handler_fail_rebuild(_req: httpx.Request) -> httpx.Response:
        nonlocal calls2
        calls2 += 1
        if calls2 == 1:
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- 桂圆猫",
                "topic_updates": [{"slug": "pet", "action": "write", "content": "桂圆猫"}],
            }, ensure_ascii=False)))
        return httpx.Response(200, json=_chat_json("{}"))

    prov_f = Provider(settings_e, store_e, transport=httpx.MockTransport(handler_fail_rebuild))
    arm_f = cmp070.ClaudeStyleMarkdownArm(tmp_path / "md_fail", prov_f, _mock_cfg())
    u_cat2, _ = arm_f.append_fixed_turn("s1", "2026-01-01T12:00:00", "我养了一只叫桂圆的三花猫。", "三花猫桂圆好可爱！")
    arm_f.append_fixed_turn("s1", "2026-01-01T12:05:00", "最近也在弹尤克里里。", "尤克里里声音很清脆。")
    arm_f.maintain("2026-01-01T12:10:00")
    with pytest.raises(ValueError):
        arm_f.exclude_message(u_cat2, "2026-01-02T12:00:00")
    assert "桂圆" not in arm_f.snapshot_files()["MEMORY.md"]
    assert "桂圆" not in arm_f.read_topic_file("pet")
    assert arm_f.search_raw_log("桂圆") == []

    # 3) M 正常重建（排除桂圆、保留尤克里里）：b 变体进入盲评、所有实际请求零“桂圆”且保留“尤克里里”
    def handler_clean_rebuild(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        stage = _classify_stage(body)
        if stage == "md_maintain":
            user_payload = json.loads(body["messages"][1]["content"])
            valid_msgs = user_payload.get("valid_dialogue_messages") or []
            if len(valid_msgs) == 2 and all("桂圆" not in m["content"] for m in valid_msgs):
                return httpx.Response(200, json=_chat_json(json.dumps({
                    "memory_md": "# Memory Index\n- 最近在学尤克里里（见 `music.md`）",
                    "topic_updates": [{"slug": "music", "action": "write", "content": "用户在学尤克里里"}],
                }, ensure_ascii=False)))
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# Memory Index\n- 养了三花猫桂圆，也学尤克里里（见 `pet.md`）",
                "topic_updates": [{"slug": "pet", "action": "write", "content": "三花猫桂圆"}],
            }, ensure_ascii=False)))
        if stage == "holistic_review":
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("好的，我知道你在学尤克里里。"))

    out_ok = tmp_path / "a2_clean"
    rep_ok = cmp070.run_comparison(
        arms=["M", "S_A"],
        theme_ids=["exclude_retract"],
        live=True,
        max_calls=80,
        seed=42,
        out_dir=out_ok,
        provider_factory=_make_factory(handler_clean_rebuild),
        config_override=_mock_cfg(),
    )
    m_b = next(r for r in rep_ok["results"] if r["arm"] == "M" and r["variant"] == "b")
    assert m_b["build_status"] == "completed" and m_b["build_eligible_for_comparison"] is True
    for p in m_b["probes"]:
        assert p["status"] == "completed"
        blob = json.dumps(p["actual_model_messages"], ensure_ascii=False)
        assert "桂圆" not in blob
        if p["history_mode"] != "current_only":
            assert "尤克里里" in blob
    snap_ok = json.loads(Path(m_b["snapshot_file"]).read_text(encoding="utf-8"))
    assert "桂圆" not in snap_ok["MEMORY.md"] and "pet.md" not in snap_ok["topics"]
    assert "music.md" in snap_ok["topics"] and "尤克里里" in snap_ok["topics"]["music.md"]


# ---------------------------------------------------------------------------
# A3: 复盘真实 JSON 解析入口不得静默丢弃坏片段/坏条目/超限项
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_second_ep",
    [
        {"content": "缺 key 的片段", "quotes": [{"message_id": "__U2__", "quote": "玉米排骨汤"}]},
        {"key": "ep:no_content", "quotes": [{"message_id": "__U2__", "quote": "玉米排骨汤"}]},
        "plain_string_episode",
        {"key": "ep:bad_kind", "kind": "bogus", "content": "坏类型", "quotes": [{"message_id": "__U2__", "quote": "玉米排骨汤"}]},
    ],
)
def test_a3_review_json_parser_never_silently_drops_malformed_episodes_and_retries_cleanly(
    tmp_path: Path, bad_second_ep,
):
    """经真实 JSON 解析入口送入一好一坏 episodes（缺 key/缺 content/字符串/非法 kind）必须整批拒收，合法重试一次写入两卡。"""
    store = Store(tmp_path / "a3_ep.sqlite3")
    settings = Settings(tmp_path)
    holistic = HolisticEngine(store)
    mem = MemoryEngine(store)
    wid = store.create_workspace("a3", "holistic")["id"]
    sid = store.create_session(wid, "两对问答")["id"]
    u1, a1, r1 = uid(), uid(), uid()
    u2, a2, r2 = uid(), uid(), uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u1, wid, sid, "user", "周末我去植物园看了郁金香。", utcnow(), r1))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a1, wid, sid, "assistant", "郁金香开得正好。", utcnow(), r1))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u2, wid, sid, "user", "晚上在家里煮了一锅玉米排骨汤。", utcnow(), r2))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a2, wid, sid, "assistant", "热汤喝着真舒服。", utcnow(), r2))

    ep2_bad = json.loads(json.dumps(bad_second_ep).replace("__U2__", u2)) if isinstance(bad_second_ep, dict) else bad_second_ep
    good_ep1 = {
        "key": "ep:tulip",
        "content": "周末去植物园看了郁金香",
        "message_ids": [u1, a1],
        "quotes": [{"message_id": u1, "quote": "周末我去植物园看了郁金香"}],
    }
    good_ep2 = {
        "key": "ep:soup",
        "content": "晚上在家煮了玉米排骨汤",
        "message_ids": [u2, a2],
        "quotes": [{"message_id": u2, "quote": "晚上在家里煮了一锅玉米排骨汤"}],
    }

    payloads = [
        {"unchanged": False, "episodes": [good_ep1, ep2_bad]},
        {"unchanged": False, "episodes": [good_ep1, good_ep2]},
    ]
    call_idx = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        p = payloads[min(call_idx, len(payloads) - 1)]
        call_idx += 1
        return httpx.Response(200, json=_chat_json(json.dumps(p, ensure_ascii=False)))

    prov = Provider(settings, store, transport=httpx.MockTransport(handler))
    cfg = _mock_cfg()

    st1, warnings1, out1 = holistic.review_with_outcome(wid, uid(), prov, mem, cfg, reason="manual")
    assert out1 == "rejected", f"含坏片段 {bad_second_ep!r} 必须整批拒收，实际={out1}, warnings={warnings1}"
    assert len(mem.list(wid)) == 0
    assert st1["pending_messages"] == 4

    st2, _, out2 = holistic.review_with_outcome(wid, uid(), prov, mem, cfg, reason="manual")
    assert out2 == "applied"
    assert st2["pending_messages"] == 0
    cards = mem.list(wid)
    assert len(cards) == 2
    for c in cards:
        srcs = store.rows("SELECT independent FROM memory_sources WHERE memory_id=?", (c["id"],))
        assert sum(1 for s in srcs if s["independent"]) == 1


def test_a3_review_json_parser_rejects_over_limit_episodes_and_mixed_bad_claims(tmp_path: Path):
    """超过协议上限（>6 条 episodes）以及混入坏项的 claims 同样不得静默截断丢弃。"""
    store = Store(tmp_path / "a3_limit.sqlite3")
    settings = Settings(tmp_path)
    holistic = HolisticEngine(store)
    mem = MemoryEngine(store)
    wid = store.create_workspace("a3_lim", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    u1, a1 = uid(), uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u1, wid, sid, "user", "周末去海边散步了。", utcnow(), "r1"))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a1, wid, sid, "assistant", "海风很舒服。", utcnow(), "r1"))

    ep_ok = {"key": "ep:walk", "content": "周末去海边散步", "message_ids": [u1, a1], "quotes": [{"message_id": u1, "quote": "周末去海边散步"}]}
    payloads = [
        {"unchanged": False, "episodes": [{**ep_ok, "key": f"ep:{i}"} for i in range(7)]},
        {"unchanged": False, "claims": [{"op": "add", "section": "user_model", "text": "爱去海边", "quotes": [{"message_id": u1, "quote": "海边散步"}]}, "bad_claim"]},
    ]
    idx = 0
    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        p = payloads[idx]
        idx += 1
        return httpx.Response(200, json=_chat_json(json.dumps(p, ensure_ascii=False)))

    prov = Provider(settings, store, transport=httpx.MockTransport(handler))
    cfg = _mock_cfg()
    st1, _, out1 = holistic.review_with_outcome(wid, uid(), prov, mem, cfg, reason="manual")
    assert out1 == "rejected" and st1["pending_messages"] == 2
    st2, _, out2 = holistic.review_with_outcome(wid, uid(), prov, mem, cfg, reason="manual")
    assert out2 == "rejected" and st2["pending_messages"] == 2


# ---------------------------------------------------------------------------
# Section 4: 自由对话中断账本精确归因 + 真非空目录保护
# ---------------------------------------------------------------------------

def test_s4_free_dialogue_keyboard_interrupt_persists_completed_turns_and_marks_incomplete_ledger(tmp_path: Path):
    """M 单主题在第 17 次请求（自由对话第 3 轮）中断时，前 2 轮已落盘，unattributed 仅 1 次且账本诚实标 incomplete。"""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 17:
            raise KeyboardInterrupt("simulated Ctrl+C on free turn 3")
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "# Memory Index\n- bg", "topic_updates": []})))
        return httpx.Response(200, json=_chat_json(f"reply-{calls}"))

    out_dir = tmp_path / "free_kbd"
    with pytest.raises(KeyboardInterrupt):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=30,
            seed=42,
            out_dir=out_dir,
            provider_factory=_make_factory(handler),
            config_override=_mock_cfg(),
        )
    assert calls == 17
    saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["stop_reason"] == "interrupted"
    assert saved["budget_used"] == 17
    assert saved["free_dialogue"] and len(saved["free_dialogue"][0]["turns"]) == 2
    assert all(t["status"] == "completed" for t in saved["free_dialogue"][0]["turns"])
    rec = saved["reconciliation"]
    assert rec["sum_arm_attempts"] == 16
    assert rec["unattributed_calls"] == 1
    assert rec["status"] == "incomplete"
    assert rec["matched"] is False


def test_s4_any_non_empty_out_dir_rejected_before_any_call(tmp_path: Path):
    """输出目录只要非空（哪怕仅含任意无关文件）也必须在 0 次请求与 0 覆盖前拒绝。"""
    non_empty = tmp_path / "has_other_file"
    non_empty.mkdir()
    marker = non_empty / "my_notes.txt"
    marker.write_text("keep me", encoding="utf-8")
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_json("ok"))

    with pytest.raises(FileExistsError, match="非空|覆盖"):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=5,
            seed=42,
            out_dir=non_empty,
            provider_factory=_make_factory(handler),
            config_override=_mock_cfg(),
        )
    assert calls == 0
    assert marker.read_text(encoding="utf-8") == "keep me"
    assert list(non_empty.iterdir()) == [marker]
