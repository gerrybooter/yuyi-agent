"""Comprehensive offline regression tests for Yuyi v0.6.0.

Covers:
1. Default strategy switch to `holistic` for fresh workspaces & API defaults, while preserving existing legacy workspaces.
2. Multi-turn episode synthesis (multiple quotes sharing one `event_id` without double-counting reinforcement, manual edit protection, rejection backflow protection).
3. Explicit `unchanged: true` review keeping prior verified state intact without unnecessary version bumps.
4. >40-message chronological batching with partial cursor advancement (never marking unseen messages as read).
5. Explicit UI turn-level `history_mode` ("no_past_mention" / "current_only") working reliably WITHOUT any natural-language refusal wording.
6. Single-pass native read-only tool calling (`search_past_memory`) with 1-call fast path, 2-call lookup path, excluded-source filtering, and automatic JSON fallback on HTTP 400 `ToolsUnsupportedError`.
7. Frozen experimental mention-policy control (`free` vs `restrained`) + `compare_holistic.py` offline ablations (`product`, `notes`, `mention`).
8. Production prompt hygiene (no test-scenario word leaks, gender-neutrality rule present).
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts.compare_holistic import SharedBudget, run_ablation
from yuyi.app import create_app
from yuyi.holistic import HOLISTIC_LOOKUP_PROMPT, HOLISTIC_REVIEW_PROMPT, REVIEW_BATCH_LIMIT, HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import ChatInput, HolisticEpisodeProposal, HolisticQuoteRef, HolisticReviewOutput, MemoryEdit
from yuyi.persona import HOLISTIC_MENTION_POLICY
from yuyi.service import ChatService
from yuyi.store import Store, uid


def _send(client, root, sid, text, **extra):
    return client.post(
        f"{root}/sessions/{sid}/chat",
        json={"content": text, "request_id": uid(), **extra},
    ).raise_for_status().json()


def test_default_workspace_and_api_default_are_holistic_while_legacy_preserved(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        initial = c.get("/api/workspaces").raise_for_status().json()
        assert len(initial) == 1
        assert initial[0]["strategy"] == "holistic"

        created_default = c.post("/api/workspaces", json={"name": "新空间默认"}).raise_for_status().json()
        assert created_default["strategy"] == "holistic"

        created_legacy = c.post("/api/workspaces", json={"name": "对照组旧版", "strategy": "lifecycle"}).raise_for_status().json()
        assert created_legacy["strategy"] == "lifecycle"

    # Re-opening existing DB preserves legacy workspace strategy without silent migration
    with TestClient(create_app(tmp_path)) as c2:
        by_name = {w["name"]: w["strategy"] for w in c2.get("/api/workspaces").json()}
        assert by_name["我的余忆"] == "holistic"
        assert by_name["新空间默认"] == "holistic"
        assert by_name["对照组旧版"] == "lifecycle"


def test_multi_turn_episode_grouping_no_double_reinforcement_and_respects_edits_and_exclusions(tmp_path):
    store = Store(tmp_path / "episodes.sqlite3")
    base = datetime(2026, 2, 1, 10, 0, 0)
    store.now = lambda wid: (base + timedelta(days=store.workspace(wid)["clock_days"])).isoformat()
    wid = store.create_workspace("连续经历归并", "holistic")["id"]
    sid1 = store.create_session(wid, "第一天")["id"]
    sid2 = store.create_session(wid, "第三天")["id"]
    h, m = HolisticEngine(store), MemoryEngine(store)

    def add_user(sid, day, text):
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (day, wid))
            mid = uid()
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (mid, wid, sid, "user", text, store.now(wid), uid()),
            )
        return mid

    m1 = add_user(sid1, 0, "最近整理社区画册快被排版进度逼疯了。")
    m2 = add_user(sid1, 0, "选图和配文我其实挺享受的，主要是印厂反复改截稿时间。")
    m3 = add_user(sid2, 2, "今天终于和同伴把样书色校调顺了，拿到手里翻了好几遍。")

    prepared = h.prepare_review_inputs(wid, m)
    out = HolisticReviewOutput(
        claims=[{
            "section": "user_model",
            "text": "在意内容整理与呈现本身，反复变动的外部排期会带来明显消耗；是否适用于其他事务尚不确定。",
            "scope": "内容协作",
            "quotes": [
                {"message_id": m2, "quote": "选图和配文我其实挺享受的，主要是印厂反复改截稿时间"},
                {"message_id": m3, "quote": "拿到手里翻了好几遍"},
            ],
        }],
        episodes=[
            HolisticEpisodeProposal(
                key="album_print_arc",
                event_id="ev_album_print_01",
                kind="episode",
                content="准备社区画册期间享受选图与配文，但被印厂反复改期消耗；两天后与同伴完成色校并反复翻看样书。",
                scope="内容协作",
                importance=0.72,
                topics=["画册", "协作"],
                quotes=[
                    HolisticQuoteRef(message_id=m1, quote="整理社区画册快被排版进度逼疯了"),
                    HolisticQuoteRef(message_id=m2, quote="选图和配文我其实挺享受的"),
                    HolisticQuoteRef(message_id=m3, quote="和同伴把样书色校调顺了"),
                ],
            ),
            # Tainted episode with 1 fabricated quote MUST be rejected as a whole
            HolisticEpisodeProposal(
                key="fake_ep",
                event_id="ev_fake",
                kind="episode",
                content="用户决定以后再也不做画册了。",
                quotes=[
                    HolisticQuoteRef(message_id=m1, quote="社区画册"),
                    HolisticQuoteRef(message_id=m2, quote="以后绝不再做"),
                ],
            ),
        ],
    )
    state, warnings, outcome = h.apply_review_output(wid, prepared, out, memory_engine=m)
    # v0.7.2: 含非法经历提案的混合批次整批拒收，不部分推进游标，也不写入半成品卡片
    assert outcome == "rejected"
    assert any("fake_ep" in w or "原话核验" in w for w in warnings)
    assert len(m.list(wid)) == 0

    # 重试仅提交合法片段后整批通过，且继续验证归并、无重复强化、手改保护与排除语义
    prepared_retry = h.prepare_review_inputs(wid, m)
    clean_out = HolisticReviewOutput(claims=out.claims, episodes=[out.episodes[0]])
    state, warnings, outcome = h.apply_review_output(wid, prepared_retry, clean_out, memory_engine=m)
    assert outcome == "applied"

    cards = m.list(wid)
    assert len(cards) == 1
    card = cards[0]
    assert card["memory_key"] == "album_print_arc"
    sources = store.rows("SELECT * FROM memory_sources WHERE memory_id=?", (card["id"],))
    assert len(sources) == 3
    # Same event_id -> ONLY 1 source marked independent=1 (zero double-counting reinforcement!)
    assert sum(1 for s in sources if s["independent"]) == 1
    assert len({s["event_id"] for s in sources}) == 1
    base_str_before = card["base_strength"]
    hl_before = card["half_life_days"]

    # Re-applying the exact same episode (e.g. retry/replay) MUST NOT reinforce strength or half-life!
    m.upsert_holistic_episode(
        wid,
        key="album_print_arc",
        event_id="ev_album_print_01",
        kind="episode",
        content=card["content"],
        scope="内容协作",
        importance=0.72,
        topics=["画册", "协作"],
        verified_quotes=[
            {"message_id": m1, "quote": "整理社区画册快被排版进度逼疯了", "created_at": store.now(wid)},
            {"message_id": m3, "quote": "和同伴把样书色校调顺了", "created_at": store.now(wid)},
        ],
    )
    card_after = m.list(wid)[0]
    assert card_after["base_strength"] == pytest.approx(base_str_before)
    assert card_after["half_life_days"] == pytest.approx(hl_before)

    # User manual rewrite MUST NOT be overwritten by a subsequent holistic review
    m.edit(wid, card["id"], MemoryEdit(content="用户手动修订：主要是印厂改期让人烦，画册本身挺开心。"))
    m.upsert_holistic_episode(
        wid,
        key="album_print_arc",
        event_id="ev_album_print_01",
        kind="episode",
        content="后台试图覆盖手动文案",
        scope="内容协作",
        importance=0.72,
        topics=["画册"],
        verified_quotes=[{"message_id": m3, "quote": "和同伴把样书色校调顺了", "created_at": store.now(wid)}],
    )
    assert "用户手动修订" in m.list(wid)[0]["content"]

    # Deleting the card registers rejection backflow -> holistic episode MUST NOT recreate it
    m.delete(wid, card["id"])
    recreated = m.upsert_holistic_episode(
        wid,
        key="album_print_arc",
        event_id="ev_album_print_02",
        kind="episode",
        content="准备社区画册期间享受选图与配文，但被印厂反复改期消耗；两天后与同伴完成色校并反复翻看样书。",
        scope="内容协作",
        importance=0.72,
        topics=["画册"],
        verified_quotes=[{"message_id": m3, "quote": "和同伴把样书色校调顺了", "created_at": store.now(wid)}],
    )
    assert recreated is None
    assert m.list(wid) == []


def test_review_unchanged_preserves_verified_state_without_bumping_version(tmp_path):
    store = Store(tmp_path / "unchanged.sqlite3")
    wid = store.create_workspace("允许维持不变", "holistic")["id"]
    sid = store.create_session(wid)["id"]
    h, m = HolisticEngine(store), MemoryEngine(store)

    def add_msg(text):
        mid = uid()
        with store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, wid, sid, "user", text, store.now(wid), uid()))
        return mid

    first = add_msg("我平时习惯把步骤拆细再动手。")
    st1, _, out1 = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(claims=[{
            "section": "user_model",
            "text": "做事倾向先把步骤拆细再开始执行。",
            "quotes": [{"message_id": first, "quote": "把步骤拆细再动手"}],
        }]),
        memory_engine=m,
    )
    assert out1 == "applied" and st1["version"] == 1

    # Casual follow-up messages -> review explicitly returns unchanged=True
    add_msg("今天风有点大。")
    last_mid = add_msg("刚泡了杯热水。")
    last_rowid = store.one("SELECT rowid FROM messages WHERE id=?", (last_mid,))["rowid"]
    st2, warnings2, out2 = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(unchanged=True, claims=[], episodes=[]),
        memory_engine=m,
    )
    assert out2 == "applied"
    assert not warnings2
    assert st2["version"] == 1
    assert st2["user_model"] == st1["user_model"]
    assert st2["evidence"] == st1["evidence"]
    assert st2["last_reviewed_msg_rowid"] == last_rowid
    assert st2["turns_since_review"] == 0
    assert st2["pending_messages"] == 0


def test_over_40_messages_chronological_batching_advances_cursor_only_for_reviewed_slice(tmp_path):
    store = Store(tmp_path / "batch40.sqlite3")
    wid = store.create_workspace("分批推进游标", "holistic", holistic_mode="standard")["id"]
    sid = store.create_session(wid)["id"]
    h, m = HolisticEngine(store), MemoryEngine(store)

    mids = []
    for i in range(55):
        mid = uid()
        mids.append(mid)
        with store.connect() as db:
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (mid, wid, sid, "user", f"第{i + 1:02d}条按时间顺序记录的日常片段。", store.now(wid), uid()),
            )

    prep1 = h.prepare_review_inputs(wid, m)
    assert len(prep1["target_msgs"]) == REVIEW_BATCH_LIMIT
    assert prep1["has_more_batches"] is True
    assert prep1["target_msgs"][0]["id"] == mids[0]
    assert prep1["target_msgs"][-1]["id"] == mids[REVIEW_BATCH_LIMIT - 1]

    st1, _, out1 = h.apply_review_output(
        wid,
        prep1,
        HolisticReviewOutput(claims=[{
            "section": "recent_digest",
            "text": "第一批记录了前四十条日常片段。",
            "quotes": [{"message_id": mids[0], "quote": "第01条按时间顺序记录的日常片段"}],
        }]),
        memory_engine=m,
    )
    assert out1 == "applied"
    row_40 = store.one("SELECT rowid FROM messages WHERE id=?", (mids[REVIEW_BATCH_LIMIT - 1],))["rowid"]
    assert st1["last_reviewed_msg_rowid"] == row_40
    assert st1["pending_messages"] == 55 - REVIEW_BATCH_LIMIT

    # Second batch picks up ONLY messages 41..55 in chronological order!
    prep2 = h.prepare_review_inputs(wid, m)
    assert len(prep2["target_msgs"]) == 55 - REVIEW_BATCH_LIMIT
    assert prep2["has_more_batches"] is False
    assert prep2["target_msgs"][0]["id"] == mids[REVIEW_BATCH_LIMIT]
    assert prep2["target_msgs"][-1]["id"] == mids[-1]

    st2, _, out2 = h.apply_review_output(
        wid,
        prep2,
        HolisticReviewOutput(unchanged=True, claims=[]),
        memory_engine=m,
    )
    assert out2 == "applied"
    assert st2["pending_messages"] == 0


def test_explicit_ui_history_mode_enforces_boundaries_without_nl_keywords(tmp_path):
    """Explicit UI buttons (`no_past_mention` / `current_only`) MUST work even when user text has ZERO refusal words."""
    prompts = []

    def mock(req):
        body = json.loads(req.content)
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories": [], "open_loops": []}'}}]})
        prompts.append(body["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "按当下这一段来看，节奏挺紧凑的。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "显式开关边界", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]

        # Seed a real past message + verified holistic note
        _send(c, root, sid, "上次去星砂影院看午夜场印象特别深。")
        st = c.app.state.store
        first_msg = st.one("SELECT id FROM messages WHERE workspace_id=? AND role='user'", (wid,))
        c.app.state.service.holistic.apply_review_output(
            wid,
            c.app.state.service.holistic.prepare_review_inputs(wid, c.app.state.service.memory),
            HolisticReviewOutput(claims=[{
                "section": "user_model",
                "text": "看过星砂影院的午夜场。",
                "quotes": [{"message_id": first_msg["id"], "quote": "星砂影院"}],
            }]),
            memory_engine=c.app.state.service.memory,
        )

        # 1. Explicit UI `no_past_mention` with plain neutral query -> keeps user_model implicitly, forbids mention, no lookup
        prompts.clear()
        r_imp = _send(c, root, sid, "这段开头你觉得怎么样？", history_mode="no_past_mention")
        h_imp = r_imp["debug"]["holistic"]
        assert h_imp["past_policy"] == "implicit_only"
        assert h_imp["policy_source"] == "explicit_control"
        assert h_imp["mention_policy"] == "no_past_mention"
        assert h_imp["lookup"]["need_lookup"] is False
        assert "星砂影院" in r_imp["debug"]["memory_context"]
        assert "不要主动提及" in prompts[-1][0]["content"]

        # 2. Explicit UI `current_only` with plain neutral query -> ZERO past context, ZERO recent turns, ZERO extract/review calls!
        prompts.clear()
        r_cur = _send(c, root, sid, "这段开头你觉得怎么样？", history_mode="current_only")
        h_cur = r_cur["debug"]["holistic"]
        assert h_cur["past_policy"] == "current_only"
        assert h_cur["policy_source"] == "explicit_control"
        assert h_cur["scene_tier"] == "current_only"
        assert r_cur["debug"]["memory_context"] == ""
        assert r_cur["debug"]["recent_message_ids"] == []
        assert len(prompts) == 1
        assert "星砂影院" not in json.dumps(prompts[-1], ensure_ascii=False)
        assert [call["stage"] for call in r_cur["debug"]["calls"]] == ["reply"]


def test_native_tool_calling_single_pass_lookup_exclusion_and_400_fallback(tmp_path):
    """Verifies:
    1. Direct reply with tools available uses 1 reply call (no separate lookup-judge call!).
    2. When model calls `search_past_memory`, server executes read-only controlled search (honoring exclusions) and completes reply.
    3. When provider rejects `tools` with HTTP 400 (`ToolsUnsupportedError`), service transparently falls back to JSON gate + reply.
    """
    state_flag = {"mode": "direct"}
    seen_stages = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "response_format" in body and "历史补查决策器" in sys_msg:
            seen_stages.append("json_lookup")
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
                "need_lookup": True, "queries": ["纸质手账"], "include_assistant": False, "reason": "fallback",
            }, ensure_ascii=False)}}]})
        if "response_format" in body:
            seen_stages.append("extract")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories": [], "open_loops": []}'}}]})

        if "tools" in body:
            if state_flag["mode"] == "unsupported_400":
                seen_stages.append("tools_400")
                return httpx.Response(400, json={"error": {"message": "tools parameter is not supported by this endpoint"}})
            if state_flag["mode"] == "call_tool":
                seen_stages.append("tools_request")
                return httpx.Response(200, json={
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_past_memory",
                                    "arguments": json.dumps({"queries": ["纸质手账", "星砂影院"], "reason": "核实早期记录"}, ensure_ascii=False),
                                },
                            }],
                        }
                    }]
                })
            seen_stages.append("tools_direct")
            return httpx.Response(200, json={"choices": [{"message": {"content": "今天风大，出门记得带外套。"}}]})

        # Second round after tool response OR plain reply after JSON fallback
        if any(m.get("role") == "tool" for m in body["messages"]):
            seen_stages.append("tools_followup")
            tool_payload = next(m["content"] for m in body["messages"] if m.get("role") == "tool")
            assert "纸质手账" in tool_payload
            assert "星砂影院" not in tool_payload  # excluded message MUST NOT leak to tool result!
            return httpx.Response(200, json={"choices": [{"message": {"content": "你之前说纸质手账抄写太耗时，翻找也老对不上日期。"}}]})

        seen_stages.append("plain_reply")
        return httpx.Response(200, json={"choices": [{"message": {"content": "兜底查到了纸质手账那段原话。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "工具调用验证", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        s1 = c.get(f"{root}/sessions").json()[0]["id"]

        _send(c, root, s1, "我决定换掉原来那套纸质手账，抄写太耗时了。")
        _send(c, root, s1, "周末去星砂影院看了午夜场。")
        # Exclude cinema message and review so older history exists
        st = c.app.state.store
        cinema = st.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%星砂影院%'", (wid,))
        c.delete(f"{root}/holistic/evidence/{cinema['id']}").raise_for_status()
        c.post(f"{root}/maintenance", json={"advance_days": 30}).raise_for_status()
        c.app.state.service.holistic.apply_review_output(
            wid,
            c.app.state.service.holistic.prepare_review_inputs(wid, c.app.state.service.memory),
            HolisticReviewOutput(unchanged=True, claims=[]),
            memory_engine=c.app.state.service.memory,
        )
        s2 = c.post(f"{root}/sessions", json={"title": "新会话"}).json()["id"]

        # Case 1: direct single-pass reply (NO extra lookup call)
        seen_stages.clear()
        state_flag["mode"] = "direct"
        r1 = _send(c, root, s2, "今天风好大啊。")
        assert "tools_direct" in seen_stages
        assert "json_lookup" not in seen_stages
        assert r1["debug"]["holistic"]["lookup"]["mode"] == "tool"
        assert r1["debug"]["holistic"]["lookup"]["need_lookup"] is False

        # Case 2: model invokes read-only `search_past_memory`, excluded cinema message stays blocked
        seen_stages.clear()
        state_flag["mode"] = "call_tool"
        r2 = _send(c, root, s2, "我之前为什么不用纸质手账了？")
        assert seen_stages[-2:] == ["tools_request", "tools_followup"]
        assert r2["debug"]["holistic"]["lookup"]["mode"] == "tool"
        assert r2["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("纸质手账" in h["content"] for h in r2["debug"]["holistic"]["lookup"]["hits"])
        assert all("星砂影院" not in h["content"] for h in r2["debug"]["holistic"]["lookup"]["hits"])
        assert r2["debug"]["holistic"]["referenced_past_quotes"]

        # Case 3: endpoint returns HTTP 400 on `tools` -> seamless JSON gate + plain reply fallback!
        seen_stages.clear()
        state_flag["mode"] = "unsupported_400"
        r3 = _send(c, root, s2, "再帮我查下纸质手账的事。")
        assert "tools_400" in seen_stages
        assert "json_lookup" in seen_stages
        assert "plain_reply" in seen_stages
        assert r3["debug"]["holistic"]["lookup"]["mode"] == "json_gate"
        assert r3["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("纸质手账" in h["content"] for h in r3["debug"]["holistic"]["lookup"]["hits"])


def test_production_prompts_are_clean_of_test_scenarios_and_enforce_gender_neutrality():
    from yuyi.provider import EXTRACT_PROMPT

    combined = "\n".join([HOLISTIC_REVIEW_PROMPT, HOLISTIC_LOOKUP_PROMPT, HOLISTIC_MENTION_POLICY, EXTRACT_PROMPT])
    # Must explicitly guard against guessing gender / unstated motives in BOTH review and extraction!
    assert "绝不擅自写“他/她”" in HOLISTIC_REVIEW_PROMPT
    assert "绝不擅自写“他/她”" in EXTRACT_PROMPT
    assert "用户" in HOLISTIC_REVIEW_PROMPT
    # Must NOT contain test-scenario words from discussions or pilot fixtures
    for leaked in ("布展", "展览", "邀请函", "吐司", "烘焙", "观鸟", "陶艺", "慢跑", "三千字", "写小说"):
        assert leaked not in combined, f"Test scenario word leaked into production prompt: {leaked}"


def test_compare_holistic_notes_and_mention_ablations_offline(tmp_path):
    fixture = json.loads((Path(__file__).parents[1] / "experiments/holistic_eval.json").read_text(encoding="utf-8"))
    cfg = {
        "provider": "demo",
        "persona_mode": "v2_banter",
        "temperature": 0.7,
        "embedding_model": "",
        "proactive_enabled": False,
        "digital_life_enabled": False,
        "llm_memory_selector": False,
        "sync_holistic_review": True,
    }
    res_notes = run_ablation("notes", fixture, cfg, tmp_path / "notes", 42, SharedBudget(0))
    assert res_notes["conditions"] == ["with_notes", "without_notes"]
    assert len(res_notes["comparisons"]) == len(fixture["probes"])
    assert any(c["input_chars_diff"] > 0 for c in res_notes["comparisons"])

    res_mention = run_ablation("mention", fixture, cfg, tmp_path / "mention", 42, SharedBudget(0))
    assert res_mention["conditions"] == ["free", "restrained"]
    assert all(c["prompt_equal_except_mention_policy"] for c in res_mention["comparisons"])


def test_capped_provider_counts_complete_message_calls(tmp_path):
    from scripts.compare_holistic import SharedCappedProvider
    from yuyi.config import Settings

    store = Store(tmp_path / "cap.sqlite3")
    budget = SharedBudget(0)
    provider = SharedCappedProvider(Settings(tmp_path), store, tmp_path / "cap.log", budget)
    with pytest.raises(RuntimeError, match="上限"):
        provider.complete_message("w", "r", "reply", [{"role": "user", "content": "hi"}], {"provider": "api"})


def test_incremental_review_preserves_untouched_sections_and_respects_clear_and_dirty(tmp_path):
    """Live-eval regression (Bug #1): incremental review updating only user_model/recent_digest
    MUST preserve still-valid relationship_model & self_model (unless dirty or explicitly cleared)."""
    store = Store(tmp_path / "inc_keep.sqlite3")
    wid = store.create_workspace("增量保留", "holistic")["id"]
    sid = store.create_session(wid)["id"]
    h, m = HolisticEngine(store), MemoryEngine(store)

    def add(role, text):
        mid = uid()
        with store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, wid, sid, role, text, store.now(wid), uid()))
        return mid

    u1 = add("user", "我看资料时喜欢先看实操参数，别一上来铺理论。")
    a1 = add("assistant", "收到，以后挑东西尽量先讲实操要点。")
    st1, _, out1 = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(claims=[
            {"section": "user_model", "text": "喜欢先看实操参数。", "quotes": [{"message_id": u1, "quote": "先看实操参数"}]},
            {"section": "relationship_model", "text": "约定了直奔实操要点。", "quotes": [{"message_id": u1, "quote": "别一上来铺理论"}]},
            {"section": "self_model", "text": "我会先列实操要点再展开。", "quotes": [{"message_id": a1, "quote": "先讲实操要点"}]},
            {"section": "recent_digest", "text": "聊了阅读资料的习惯。", "quotes": [{"message_id": u1, "quote": "我看资料时"}]},
        ]),
        memory_engine=m,
    )
    assert out1 == "applied" and st1["relationship_model"] and st1["self_model"]

    # Review 2 only emits claims for user_model & recent_digest -> relationship_model & self_model MUST survive!
    u2 = add("user", "周末打算多散步放松一下。")
    st2, _, out2 = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(claims=[
            {"section": "user_model", "text": "喜欢先看实操参数，周末想散步放松。", "quotes": [
                {"message_id": u1, "quote": "先看实操参数"},
                {"message_id": u2, "quote": "周末打算多散步"},
            ]},
            {"section": "recent_digest", "text": "周末计划多散步放松。", "quotes": [{"message_id": u2, "quote": "多散步放松"}]},
        ]),
        memory_engine=m,
    )
    assert out2 == "applied"
    assert "直奔实操要点" in st2["relationship_model"]
    assert "先列实操要点" in st2["self_model"]
    assert any(ev["section"] == "relationship_model" for ev in st2["evidence"])
    assert any(ev["section"] == "self_model" for ev in st2["evidence"])

    # Explicit clear_sections MUST clear the requested section cleanly
    u3 = add("user", "今天晴天。")
    st3, _, _ = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(
            clear_sections=["self_model"],
            claims=[{"section": "recent_digest", "text": "今天晴天。", "quotes": [{"message_id": u3, "quote": "今天晴天"}]}],
        ),
        memory_engine=m,
    )
    assert st3["self_model"] == ""
    assert "直奔实操要点" in st3["relationship_model"]

    # After excluding u1 (dirty=True), prior relationship_model referencing u1 MUST NEVER be retained!
    h.exclude_evidence(wid, u1)
    st4, _, _ = h.apply_review_output(
        wid,
        h.prepare_review_inputs(wid, m),
        HolisticReviewOutput(claims=[{"section": "recent_digest", "text": "今天晴天。", "quotes": [{"message_id": u3, "quote": "今天晴天"}]}]),
        memory_engine=m,
    )
    assert st4["relationship_model"] == ""
    assert "实操" not in st4["user_model"]


def test_holistic_episode_deduplicates_single_turn_fragments_and_sets_truthful_initial_status(tmp_path):
    """Live-eval regression (Bug #2): consolidating multi-turn episode supersedes covered single-turn
    extract cards without blocking their raw messages, protects user-edited cards, and assigns truthful
    archived status when already decayed below 0.18 at review time."""
    from yuyi.models import Candidate

    store = Store(tmp_path / "dedup.sqlite3")
    base = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda wid: (base + timedelta(days=store.workspace(wid)["clock_days"])).isoformat()
    wid = store.create_workspace("去重归并", "holistic")["id"]
    sid = store.create_session(wid)["id"]
    h, m = HolisticEngine(store), MemoryEngine(store)

    def add_user(day, text):
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (day, wid))
            mid = uid()
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, wid, sid, "user", text, store.now(wid), uid()))
        return mid

    m1 = add_user(0, "这周练水彩调色快把我折腾烦了，画出来总发灰。")
    m2 = add_user(2, "其实画风景本身我挺喜欢的，只是没控好水分比例。")
    m3 = add_user(5, "今天先控干笔触再叠色，那张雨后街景通透多了，我端详了好半天。")
    # Simulate per-turn extract creating two single-turn fragment cards
    f1 = m.ingest(wid, m1, [Candidate(kind="episode", key="ep:wc_gray", content="练水彩发灰觉得烦", evidence_quote="画出来总发灰")], auto_confirm=True)[0][0]
    f2 = m.ingest(wid, m3, [Candidate(kind="episode", key="ep:wc_clear", content="控干笔触画出了通透的雨后街景", evidence_quote="那张雨后街景通透多了")], auto_confirm=True)[0][0]

    # Advance to Day 90 and consolidate via holistic review
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=90 WHERE id=?", (wid,))
    card = m.upsert_holistic_episode(
        wid,
        key="watercolor_moisture_arc",
        event_id="ev_wc_01",
        kind="episode",
        content="水彩初期因水分没控好发灰烦躁，但其实喜欢画风景；控干笔触后画出通透雨后街景。",
        scope="画画",
        importance=0.65,
        topics=["水彩"],
        verified_quotes=[
            {"message_id": m1, "quote": "画出来总发灰", "created_at": base.isoformat()},
            {"message_id": m2, "quote": "只是没控好水分比例", "created_at": (base + timedelta(days=2)).isoformat()},
            {"message_id": m3, "quote": "那张雨后街景通透多了", "created_at": (base + timedelta(days=5)).isoformat()},
        ],
    )
    assert card is not None
    # Created at Day 90 from Day 5 quotes -> strength already < 0.18, so truthful initial status is 'archived'
    assert card["status"] == "archived"
    # Covered single-turn fragments retired to 'superseded' (zero duplicate active/archived twins!)
    by_id = {c["id"]: c for c in m.list(wid)}
    assert by_id[f1]["status"] == "superseded"
    assert by_id[f2]["status"] == "superseded"
    # Raw messages MUST STILL be searchable via controlled_search (NOT blocked as superseded-only!)
    hits = h.controlled_search(wid, m, ["雨后街景"])
    assert any("雨后街景" in hit["content"] for hit in hits)


