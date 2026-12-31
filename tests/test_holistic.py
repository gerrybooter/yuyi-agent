"""Tests for v0.5.1 holistic 4-layer synergy strategy (offline, zero network calls)."""
import json
from datetime import datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.holistic import HOLISTIC_TOTAL_CHARS
from yuyi.models import ChatInput
from yuyi.store import uid


@pytest.fixture
def client(tmp_path):
    def forbid(_):
        pytest.fail("Unexpected network call in offline holistic test")

    app = create_app(tmp_path, httpx.MockTransport(forbid))
    st = app.state.store
    st.now = lambda wid: (datetime(2026, 1, 1, 12) + timedelta(days=st.workspace(wid)["clock_days"])).isoformat()
    with TestClient(app) as c:
        yield c


def send(client, root, sid, text):
    return client.post(
        f"{root}/sessions/{sid}/chat",
        json={"content": text, "request_id": uid()},
    ).raise_for_status().json()


def test_holistic_demo_counter_evidence_and_agentic_lookup(client):
    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"

    state = client.get(f"{root}/holistic").raise_for_status().json()
    assert state["enabled"] is True
    assert state["version"] >= 1
    assert "两面证据" in state["user_model"]
    assert state["relationship_model"] and state["self_model"] and state["recent_digest"]
    assert len(state["evidence"]) >= 3
    assert state["budget"]["blocks_used"] <= HOLISTIC_TOTAL_CHARS

    # 1. Explicit past-decision query triggers controlled lookup and retrieves Day 0 reason
    recall = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    h_dbg = recall["debug"]["holistic"]
    assert h_dbg["scene_tier"] == "holistic"
    assert h_dbg["lookup"]["need_lookup"] is True
    assert h_dbg["lookup"]["hits"]
    assert any("老方案" in h["content"] or "纯全文总结" in h["content"] for h in h_dbg["lookup"]["hits"])
    assert h_dbg["total_chars"] <= HOLISTIC_TOTAL_CHARS

    # 2. Casual greeting uses minimal tier: dramatically smaller prompt, skips user_model & lookup
    hi = send(client, root, sid, "早啊")
    assert hi["debug"]["holistic"]["scene_tier"] == "minimal"
    assert hi["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert hi["debug"]["holistic"]["budget_used"]["user_model"] == 0
    assert hi["debug"]["holistic"]["budget_used"]["recent_digest"] == 0
    assert hi["debug"]["holistic"]["total_chars"] < 550

    # 3. New-topic casual recommendation uses unified holistic tier (no hardcoded focused regex) & skips offline lookup
    casual = send(client, root, sid, "有什么悬疑片推荐？")
    assert casual["debug"]["holistic"]["scene_tier"] == "holistic"
    assert casual["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert "严禁像背档案一样" in casual["debug"]["memory_context"]

    # 4. Temporary relax request no longer wipes other rapport cues via regex; model receives current-turn priority rule
    relax = send(client, root, sid, "今天不想动脑，推荐部轻松的电影。")
    assert relax["debug"]["holistic"]["scene_tier"] == "holistic"
    assert "当下要求永远最高优先" in relax["debug"]["memory_context"]

    # Demo workspace never invokes paid LLM APIs
    assert client.get(f"{root}/stats").json()["llm"]["calls"] == 0


def test_holistic_excluded_message_blocks_card_backflow_in_review_and_lookup(client):
    """P0 regression (Codex audit): clicking '不作依据' MUST block BOTH the raw message AND derived cards!"""
    ws = client.post("/api/workspaces", json={"name": "排除防回流", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid1 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    send(client, root, sid1, "这份实验结论有什么证据支持？我想核对推导过程。")

    rev1 = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert rev1["version"] == 1
    st = client.app.state.store
    cinema_msg = st.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%星砂影院%'", (wid,))
    assert cinema_msg is not None

    # Verify a memory card WAS created from that message
    cards = client.get(f"{root}/memories").json()
    assert any("星砂影院" in c["content"] for c in cards)

    # User clicks "不作依据" on the cinema message
    after_excl = client.delete(f"{root}/holistic/evidence/{cinema_msg['id']}").raise_for_status().json()
    assert after_excl["dirty"] is True
    assert after_excl["user_model"] == ""
    # Original message stays intact in DB
    assert st.one("SELECT id FROM messages WHERE id=?", (cinema_msg["id"],))

    # Next review MUST NOT receive the cinema card or mention 星砂影院
    rebuilt = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert rebuilt["dirty"] is False
    assert "星砂影院" not in json.dumps(rebuilt, ensure_ascii=False)

    # Agentic lookup MUST NOT retrieve the cinema card or raw message either!
    sid2 = client.post(f"{root}/sessions", json={"title": "追问影院"}).json()["id"]
    res = send(client, root, sid2, "你还记得我上次去星砂影院看电影吗？")
    assert "星砂影院" not in res["debug"]["memory_context"]
    assert not any("星砂影院" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])


def test_holistic_session_deletion_blocks_backflow(client):
    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"
    st = client.app.state.store

    sessions = client.get(f"{root}/sessions").json()
    day0_sess = next(s for s in sessions if "老方案" in s["title"])
    client.delete(f"{root}/sessions/{day0_sess['id']}").raise_for_status()
    after_del = client.get(f"{root}/holistic").json()
    assert after_del["dirty"] is True
    res = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    assert "纯全文总结" not in res["debug"]["memory_context"]
    assert not any("纯全文总结" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])
    assert not st.rows("PRAGMA foreign_key_check")


def test_holistic_retracted_and_superseded_cards_cannot_leak_via_lookup(client):
    # Legacy standard-mode regression: tests immediate foreground card creation + retract isolation.
    ws = client.app.state.store.create_workspace("撤回与替代测试", "holistic", holistic_mode="standard")
    wid = ws["id"]
    sid1 = client.app.state.store.create_session(wid)["id"]
    root = f"/api/workspaces/{wid}"
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    client.post(f"{root}/maintenance", json={"advance_days": 20}).raise_for_status()

    cards = client.get(f"{root}/memories").json()
    cinema_card = next(c for c in cards if "星砂影院" in c["content"])
    client.patch(f"{root}/memories/{cinema_card['id']}", json={"status": "retracted"}).raise_for_status()

    sid2 = client.post(f"{root}/sessions", json={"title": "追问测试"}).json()["id"]
    res = send(client, root, sid2, "你还记得我上次去哪家影院看电影吗？")
    assert "星砂影院" not in res["debug"]["memory_context"]
    assert not any("星砂影院" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])


def test_holistic_retracting_one_card_preserves_unrelated_earlier_history(client):
    """Surgical blocking regression: retracting a Day 20 card MUST NOT erase unrelated Day 0 history!"""
    ws = client.post("/api/workspaces", json={"name": "精准阻断不失忆", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid0 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid0, "今天顺手把原来那套纸质手账法换掉了，每次抄写太耗时。")
    client.post(f"{root}/maintenance", json={"advance_days": 20}).raise_for_status()
    sid1 = client.post(f"{root}/sessions", json={"title": "影院记录"}).json()["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

    # Retract ONLY the Day 20 cinema card
    cards = client.get(f"{root}/memories").json()
    cinema_card = next(c for c in cards if "星砂影院" in c["content"])
    client.patch(f"{root}/memories/{cinema_card['id']}", json={"status": "retracted"}).raise_for_status()

    # Advance 75 more days so Day 0 notebook card archives
    client.post(f"{root}/maintenance", json={"advance_days": 75}).raise_for_status()
    rebuilt = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert "星砂影院" not in json.dumps(rebuilt, ensure_ascii=False)

    # Day 0 unrelated archived notebook decision MUST STILL be retrievable via controlled lookup!
    sid2 = client.post(f"{root}/sessions", json={"title": "追问手账"}).json()["id"]
    res = send(client, root, sid2, "你还记得我最早为什么换掉原来那套纸质手账法吗？")
    assert res["debug"]["holistic"]["lookup"]["need_lookup"] is True
    assert any("纸质手账" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])
    assert "星砂影院" not in res["debug"]["memory_context"]


def test_holistic_ungrounded_hallucination_blocked_in_both_claims_and_flat_paths(tmp_path):
    """P0 regression (Codex audit): hallucinated judgment with fake quote MUST NOT be saved into holistic_state!"""
    mode = {"use_claims": True}

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            if mode["use_claims"]:
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "用户非常讨厌所有电影。",
                            "scope": "娱乐",
                            "quotes": [{"message_id": "nonexistent-id", "quote": "我讨厌所有电影"}],
                        }
                    ]
                }
            else:
                out = {
                    "user_model": "用户非常讨厌所有电影。",
                    "relationship_model": "我们无话不谈。",
                    "self_model": "我是余忆。",
                    "recent_digest": "聊了电影。",
                    "evidence": [
                        {"section": "user_model", "claim": "讨厌电影", "message_id": "fake-id", "quote": "不存在的假话"}
                    ],
                }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "好的，今天吃鸡蛋挺清淡的。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "幻觉拦截", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "今天午饭吃的鸡蛋。")

        # 1. Claims path blocks ungrounded hallucination completely
        mode["use_claims"] = True
        rev_claims = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in rev_claims["user_model"]
        assert rev_claims["user_model"] == ""
        assert rev_claims["evidence"] == []
        assert len(rev_claims["warnings"]) >= 1

        # 2. Legacy flat path ALSO blocks ungrounded hallucination completely
        mode["use_claims"] = False
        rev_flat = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in rev_flat["user_model"]
        assert rev_flat["user_model"] == ""
        assert rev_flat["relationship_model"] == ""
        assert rev_flat["recent_digest"] == ""
        assert len(rev_flat["warnings"]) >= 1

        # 3. Next turn prompt MUST NOT contain the hallucinated claim
        sid2 = c.post(f"{root}/sessions", json={"title": "新窗口"}).json()["id"]
        nxt = send(c, root, sid2, "有什么悬疑片推荐？")
        assert "讨厌所有电影" not in nxt["debug"]["memory_context"]


def test_holistic_live_claims_protocol_verifies_quotes_and_rejects_hallucinations(tmp_path):
    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            real_user_msg = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            real_asst_msg = next((m for m in payload["recent_dialogue_messages"] if m["role"] == "assistant"), None)
            out = {
                "claims": [
                    {
                        "section": "user_model",
                        "text": "重视方法的可追溯性与细节准确度。",
                        "scope": "工作方法",
                        "quotes": [{"message_id": real_user_msg["id"], "quote": real_user_msg["content"][:10]}],
                    },
                    {
                        "section": "user_model",
                        "text": "编造的无效判断应当被丢弃。",
                        "scope": "假判断",
                        "quotes": [{"message_id": real_user_msg["id"], "quote": "从未说过的假话"}],
                    },
                    *(
                        [{
                            "section": "relationship_model",
                            "text": "拿助手冒充用户会被丢弃。",
                            "quotes": [{"message_id": real_asst_msg["id"], "quote": real_asst_msg["content"][:6]}],
                        }]
                        if real_asst_msg else []
                    ),
                ]
            }
            content = json.dumps(out, ensure_ascii=False)
        elif "tools" in body and body["messages"][-1]["role"] == "user" and "手账" in body["messages"][-1]["content"]:
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_notebook_1",
                            "type": "function",
                            "function": {
                                "name": "search_past_memory",
                                "arguments": json.dumps({"queries": ["纸质手账法"], "reason": "核实换掉纸质手账法的原因"}, ensure_ascii=False),
                            },
                        }],
                    }
                }]
            })
        elif "回忆检索决策器" in sys_msg or "历史补查决策器" in sys_msg:
            q = json.loads(body["messages"][-1]["content"])["current_query"]
            need = "手账" in q
            content = json.dumps({"need_lookup": need, "queries": ["纸质手账法"] if need else [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "这是模拟的真实模型回复。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "API协同", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "我决定把原来那套纸质手账法换掉，因为抄写太耗时。")
        rev = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "可追溯性" in rev["user_model"]
        assert "编造的无效判断" not in rev["user_model"]
        assert rev["relationship_model"] == ""
        assert len(rev["evidence"]) == 1
        assert len(rev["warnings"]) >= 2

        # 等工作记忆退场后才需要真正翻库。
        c.post(f"{root}/maintenance", json={"advance_days": 1}).raise_for_status()
        sid2 = c.post(f"{root}/sessions", json={"title": "新窗口"}).json()["id"]
        reply = send(c, root, sid2, "你还记得我最早为什么换掉原来那套纸质手账法吗？")
        assert reply["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("手账" in h["content"] for h in reply["debug"]["holistic"]["lookup"]["hits"])
        assert reply["debug"]["holistic"]["total_chars"] <= HOLISTIC_TOTAL_CHARS


@pytest.mark.parametrize("strategy", ["lifecycle", "summary", "none"])
def test_non_holistic_workspace_rejects_holistic_review(client, strategy):
    ws = client.post("/api/workspaces", json={"name": f"对照-{strategy}", "strategy": strategy}).raise_for_status().json()
    root = f"/api/workspaces/{ws['id']}"
    assert client.get(f"{root}/holistic").json()["enabled"] is False
    assert client.post(f"{root}/holistic/review", json={"force": True}).status_code == 400


@pytest.mark.parametrize(
    "query",
    [
        "你还记得我最早为什么换掉原来那套纸质手账法吗？",
        "我为什么不用纸质手账了？",
        "我为啥不用纸质手账了？",
        "手账那会儿为啥换掉的？",
        "我记手账遇到了什么问题？",
    ],
)
def test_holistic_colloquial_recall_variants_all_trigger_lookup(client, query):
    """P0 regression (Codex v0.5.2): all colloquial recall phrasings MUST reach lookup and recover Day 0."""
    ws = client.post("/api/workspaces", json={"name": "口语翻库", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid0 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid0, "今天顺手把原来那套按颜色分类的纸质手账法换掉了，每次抄写太耗时，翻找旧笔记也老对不上日期。")
    client.post(f"{root}/maintenance", json={"advance_days": 95}).raise_for_status()
    client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

    sid1 = client.post(f"{root}/sessions", json={"title": "口语追问"}).json()["id"]
    res = send(client, root, sid1, query)
    lk = res["debug"]["holistic"]["lookup"]
    assert lk["need_lookup"] is True, f"Failed to trigger lookup for: {query}"
    assert any("纸质手账" in h["content"] for h in lk["hits"]), f"Failed to recover notebook note for: {query}"


@pytest.mark.parametrize(
    "utterance",
    [
        "我拿到录取了！",
        "我又没考过",
        "我是不是不适合写东西",
        "我又卡住了",
        "我到底适不适合写小说？",
    ],
)
def test_holistic_substantive_short_utterances_never_downgrade_to_minimal(client, utterance):
    """P0 regression (Codex v0.5.2): only true greetings use minimal; real life/emotion lines MUST NOT."""
    from yuyi.holistic import classify_holistic_scene

    tier, _ = classify_holistic_scene(utterance)
    assert tier != "minimal", f"Misclassified as minimal: {utterance}"
    assert tier == "holistic"


def test_holistic_mixed_real_and_fake_quote_drops_entire_claim_and_blocks_flat_borrowing(tmp_path):
    """P0 regression (Codex v0.5.2): mixing 1 real quote + 1 fake quote MUST drop the ENTIRE claim."""
    stage = {"mode": "seed"}

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            real_msg = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            if stage["mode"] == "seed":
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "午饭吃了鸡蛋。",
                            "quotes": [{"message_id": real_msg["id"], "quote": "鸡蛋"}],
                        }
                    ]
                }
            elif stage["mode"] == "mixed_claims":
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "用户今天吃了鸡蛋，而且讨厌所有电影。",
                            "quotes": [
                                {"message_id": real_msg["id"], "quote": "鸡蛋"},
                                {"message_id": real_msg["id"], "quote": "我讨厌电影"},
                            ],
                        }
                    ]
                }
            else:
                # Legacy flat mode trying to smuggle hallucinated text by borrowing prior valid evidence
                out = {
                    "user_model": "用户今天吃了鸡蛋，而且讨厌所有电影。",
                    "relationship_model": "",
                    "self_model": "",
                    "recent_digest": "",
                    "evidence": [],
                }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "挺清淡的。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "原子核验", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "今天午饭吃的鸡蛋。")

        # Seed valid v1 state
        stage["mode"] = "seed"
        v1 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "鸡蛋" in v1["user_model"]

        # Mixed 1 real + 1 fake quote -> entire tainted claim MUST be dropped!
        stage["mode"] = "mixed_claims"
        v2 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in v2["user_model"]
        # A fully rejected batch must not erase the previously verified record.
        assert v2["user_model"] == v1["user_model"]
        assert v2["version"] == v1["version"]
        assert v2["review_mode"] == "rejected"

        # Re-seed v1, then try legacy flat smuggling without new verified evidence -> blocked!
        stage["mode"] = "seed"
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
        stage["mode"] = "flat_borrow"
        v3 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in v3["user_model"]


def test_holistic_exclusion_blocks_paired_assistant_reply_and_retract_hides_notice(tmp_path):
    """P0 regression (Codex v0.5.2):
    1. Excluding user message MUST also exclude its paired assistant reply from review inputs.
    2. Retracted card old_content MUST NOT enter recent_lifecycle_notices.
    3. Regenerating (retry_turn) a cited assistant reply MUST invalidate stale holistic_state.
    """
    seen_review_payloads = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            seen_review_payloads.append(payload)
            asst_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "assistant"]
            user_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            claims = []
            if user_msgs:
                claims.append({
                    "section": "user_model",
                    "text": "近期聊了日常。",
                    "quotes": [{"message_id": user_msgs[-1]["id"], "quote": user_msgs[-1]["content"][:6]}],
                })
            if asst_msgs:
                claims.append({
                    "section": "self_model",
                    "text": "回应了对方的话题。",
                    "quotes": [{"message_id": asst_msgs[-1]["id"], "quote": asst_msgs[-1]["content"][:6]}],
                })
            content = json.dumps({"claims": claims}, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            text = json.loads(body["messages"][-1]["content"]).get("user_message", "")
            if "星砂影院" in text:
                content = json.dumps({
                    "memories": [{
                        "operation": "add", "kind": "episode", "key": "cinema_visit",
                        "content": "上次去星砂影院看了场午夜电影", "quote": "星砂影院",
                        "importance": 0.7, "topics": ["电影"],
                    }],
                    "open_loops": [],
                }, ensure_ascii=False)
            else:
                content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            user_q = body["messages"][-1]["content"]
            content = "星砂影院午夜场挺有气氛的。" if "星砂影院" in user_q else "这是另一段普通对话回复。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "隔离全链路", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "上次去星砂影院看了场午夜电影，印象特别深。")
        t2 = send(c, root, sid, "今天天气挺好的，散了会儿步。")
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

        # 1. Exclude cinema user message -> paired assistant reply ("星砂影院午夜场...") MUST NOT reach next review!
        st = c.app.state.store
        cinema_msg = st.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%星砂影院%' AND role='user'", (wid,))
        c.delete(f"{root}/holistic/evidence/{cinema_msg['id']}").raise_for_status()
        seen_review_payloads.clear()
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
        assert seen_review_payloads
        assert "星砂影院" not in json.dumps(seen_review_payloads[-1], ensure_ascii=False)

        # 2. Retracting a card MUST NOT leak its old_content in recent_lifecycle_notices!
        cards = c.get(f"{root}/memories").json()
        if cards:
            c.patch(f"{root}/memories/{cards[0]['id']}", json={"status": "retracted"}).raise_for_status()
            seen_review_payloads.clear()
            c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
            assert "星砂影院" not in json.dumps(seen_review_payloads[-1]["recent_lifecycle_notices"], ensure_ascii=False)

        # 3. Retrying/regenerating a cited assistant reply MUST clear stale holistic_state & mark dirty!
        before_retry = c.get(f"{root}/holistic").json()
        assert before_retry["self_model"] != ""
        c.post(f"{root}/sessions/{sid}/turns/{t2['turn_id']}/retry").raise_for_status()
        # Wait if background rebuild ran, or check that old assistant message id is gone from evidence
        c.app.state.service.wait_holistic_review(wid, timeout=5.0)
        after_retry = c.get(f"{root}/holistic").json()
        assert all(ev["message_id"] != t2["message"]["id"] for ev in after_retry["evidence"])


def test_holistic_background_review_does_not_block_reply_and_companion_policy_fires(tmp_path):
    """P1 regression (Codex v0.5.2):
    1. Routine live review runs in background after reply returns (review_mode == 'background').
    2. Self-doubt query activates mention_policy == 'companion'.
    """
    seen_system_prompts = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            content = json.dumps({
                "claims": [{
                    "section": "user_model",
                    "text": "后台复盘写入的观察。",
                    "quotes": [{"message_id": u["id"], "quote": u["content"][:6]}],
                }]
            }, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            seen_system_prompts.append(sys_msg)
            content = "自然的朋友回应。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "后台复盘测试", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        # Send 5 turns -> 5th turn schedules background holistic review AFTER reply!
        last = None
        for i in range(5):
            last = send(c, root, sid, f"第 {i + 1} 轮测试记录一下日常进展，慢慢摸索节奏。")
        assert last["debug"]["holistic"]["review_mode"] == "background"
        c.app.state.service.wait_holistic_review(wid, timeout=5.0)
        hs = c.get(f"{root}/holistic").json()
        assert hs["version"] >= 1
        assert "后台复盘写入的观察" in hs["user_model"]

        # Normal holistic turn hands semantic expression judgment to the model (HOLISTIC_MENTION_POLICY) without hardcoded companion regex
        doubt = send(c, root, sid, "老是卡文写不出来，你说我是不是根本没写故事的天赋？")
        assert doubt["debug"]["holistic"]["mention_policy"] == "holistic"
        assert "少给泛泛安慰" in seen_system_prompts[-1]
        assert "绝对不要主动提及" not in seen_system_prompts[-1]


def test_codex_b_excluded_user_message_blocks_paired_agent_stance_card_and_preserves_unrelated(tmp_path):
    """Codex Item B (P0): excluding user turn MUST block paired assistant reply AND its agent_stance card,
    while keeping unrelated cards retrievable."""
    from yuyi.models import AgentStanceCandidate, AgentStanceExtraction, Candidate, Extraction, HolisticLookupPlan
    from yuyi.service import ChatService
    from yuyi.store import Store

    class StubProvider:
        answer = "好的。"
        def extract(self, *args, **kw):
            return Extraction(memories=[])
        def reply(self, *args, **kw):
            return self.answer
        def extract_agent_stance(self, *args, **kw):
            return AgentStanceExtraction(stances=[AgentStanceCandidate(
                key="影院看法", content=self.answer, evidence_quote=self.answer, topics=["星砂影院"],
            )])
        def decide_holistic_lookup(self, *args, **kw):
            return HolisticLookupPlan(need_lookup=False)

    store = Store(tmp_path / "b.sqlite3")
    p = StubProvider()
    svc = ChatService(store, p, None)
    cfg = dict(provider="api", model="offline-stub", persona_mode="v2_banter")
    w = store.create_workspace("排除配对观点卡", "holistic")["id"]
    sid = store.create_session(w)["id"]

    # Add an unrelated card that MUST remain retrievable
    r0 = svc.chat(w, sid, ChatInput(content="今天去植物园看了兰花展。", request_id=uid()), config_override=cfg)
    u0 = store.one("SELECT user_message_id FROM turns WHERE id=?", (r0["turn_id"],))["user_message_id"]
    svc.memory.ingest(w, u0, [Candidate(kind="episode", key="orchid", content="去植物园看了兰花展", evidence_quote="兰花展")], auto_confirm=True)

    # Paired stance turn -> exclude user message
    p.answer = "我觉得星砂影院的午夜场挺适合看老电影的。"
    r1 = svc.chat(w, sid, ChatInput(content="你怎么看星砂影院？", request_id=uid()), config_override=cfg)
    u1 = store.one("SELECT user_message_id FROM turns WHERE id=?", (r1["turn_id"],))["user_message_id"]
    svc.holistic.exclude_evidence(w, u1)

    snap = svc.holistic.prepare_review_inputs(w, svc.memory)
    search_hits = svc.holistic.controlled_search(w, svc.memory, ["星砂影院"])
    assert "星砂影院" not in str(snap["target_msgs"])
    assert "星砂影院" not in str(snap["cards"])
    assert "星砂影院" not in str(search_hits)
    # Unrelated card remains intact & searchable
    unrelated_hits = svc.holistic.controlled_search(w, svc.memory, ["兰花展"])
    assert any("兰花展" in h["content"] for h in unrelated_hits)


def test_codex_c_and_g_real_background_thread_retry_append_exclude_and_failure(tmp_path):
    """Codex Items C (P0) & G (P1): real background thread race checks:
    1. retry mid-review: discarded stale '我喜欢蓝色。' MUST NEVER appear in blocks/evidence/next prompt; coalesced rerun picks up '红色。'.
    2. append mid-review: 2 new turns completed during review -> turns_since_review == 2, pending_messages == 4.
    3. exclude mid-review: discarded stale excluded reply MUST NOT enter blocks.
    4. background review failure: preserves prior valid blocks and exposes failure status + memory_changes log.
    """
    from threading import Event
    from yuyi.models import Extraction, HolisticLookupPlan, HolisticReviewOutput
    from yuyi.service import ChatService
    from yuyi.store import Store

    store = Store(tmp_path / "cg.sqlite3")
    cfg = dict(provider="api", model="offline-stub", persona_mode="v2_banter")

    def run_case(case_name: str):
        entered, resume = Event(), Event()
        review_calls = {"n": 0}

        class Local:
            answer = "好的。"
            fail_review = False
            def extract(self, *args, **kw):
                return Extraction(memories=[])
            def reply(self, *args, **kw):
                return self.answer
            def extract_agent_stance(self, *args, **kw):
                from yuyi.models import AgentStanceExtraction
                return AgentStanceExtraction(stances=[])
            def decide_holistic_lookup(self, *args, **kw):
                return HolisticLookupPlan(need_lookup=False)
            def review_holistic(self, wid, rid, prior, msgs, *args, **kw):
                review_calls["n"] += 1
                if self.fail_review:
                    raise RuntimeError("simulated upstream 503")
                old = msgs[-1]
                if review_calls["n"] == 1:
                    entered.set()
                    assert resume.wait(5), "background review never resumed"
                return HolisticReviewOutput(claims=[{
                    "section": "self_model",
                    "text": "我之前回答过：" + old["content"],
                    "quotes": [{"message_id": old["id"], "quote": old["content"]}],
                }])

        p = Local()
        svc = ChatService(store, p, None)
        w = store.create_workspace(f"bg-{case_name}", "holistic")["id"]
        sid = store.create_session(w)["id"]
        for i in range(4):
            svc.chat(w, sid, ChatInput(content=f"记录日常进展{i}", request_id=uid()), config_override=cfg)
        p.answer = "我喜欢蓝色。"
        r = svc.chat(w, sid, ChatInput(content="你偏爱哪种颜色？", request_id=uid()), config_override=cfg)
        assert r["debug"]["holistic"]["review_queued"] is True
        assert r["debug"]["holistic"]["reviewed_this_turn"] is False
        assert entered.wait(5)
        try:
            p.answer = "红色。"
            if case_name == "retry":
                svc.retry_turn(w, sid, r["turn_id"], config_override=cfg)
            elif case_name == "append":
                svc.chat(w, sid, ChatInput(content="记录日常进展五", request_id=uid()), config_override=cfg)
                svc.chat(w, sid, ChatInput(content="记录日常进展六", request_id=uid()), config_override=cfg)
            elif case_name == "exclude":
                svc.holistic.exclude_evidence(w, r["message"]["id"])
        finally:
            resume.set()
            svc.wait_holistic_review(w, timeout=8)
        return svc, w, sid, p

    # 1. retry: deleted "我喜欢蓝色。" MUST NOT appear anywhere; coalesced rerun captures "红色。"!
    svc_r, w_r, sid_r, _ = run_case("retry")
    st_r = svc_r.holistic.get_state(w_r)
    assert "蓝色" not in st_r["self_model"]
    assert all("蓝色" not in ev["quote"] for ev in st_r["evidence"])
    assert "红色" in st_r["self_model"]
    nxt_r = svc_r.chat(w_r, sid_r, ChatInput(content="早啊", request_id=uid()), config_override=cfg)
    assert "蓝色" not in nxt_r["debug"]["memory_context"]

    # 2. append: 2 new turns completed while review ran -> turns_since_review == 2, pending_messages == 4!
    svc_a, w_a, sid_a, p_a = run_case("append")
    st_a = svc_a.holistic.get_state(w_a)
    assert st_a["turns_since_review"] == 2
    assert st_a["pending_messages"] == 4
    assert svc_a.holistic_review_status(w_a)["state"] == "succeeded"

    # 3. exclude: excluded reply MUST NOT appear in blocks!
    svc_e, w_e, _, _ = run_case("exclude")
    st_e = svc_e.holistic.get_state(w_e)
    assert "蓝色" not in st_e["self_model"]

    # 4. failure visibility: failed background review keeps valid prior state & records error cleanly!
    p_a.fail_review = True
    prev_self = st_a["self_model"]
    for i in range(3):
        svc_a.chat(w_a, sid_a, ChatInput(content=f"继续测试失败保护{i}", request_id=uid()), config_override=cfg)
    svc_a.wait_holistic_review(w_a, timeout=5)
    assert svc_a.holistic.get_state(w_a)["self_model"] == prev_self
    rs = svc_a.holistic_review_status(w_a)
    assert rs["state"] == "failed"
    assert "RuntimeError" in rs["last_error"]
    assert store.one("SELECT 1 FROM memory_changes WHERE workspace_id=? AND action='holistic_review_failed'", (w_a,))


def test_codex_d_explicit_refusal_overrides_companion_and_prevents_conflicting_prompt(client):
    """Codex Item D (P0) + v0.6.0 semantic routing: explicit refusal MUST enforce no_past_mention / current_only
    with ZERO conflicting instructions; non-refusal utterances hand semantic nuance to unified holistic policy."""
    from yuyi.persona import build_v2_messages

    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"

    cases = [
        ("别提以前的事，你觉得我适不适合写小说？", "no_past_mention", True),
        ("不要聊过去的经历，你说我能不能坚持下来？", "no_past_mention", True),
        ("别参考以前的事，你觉得我适不适合写小说？", "no_past_mention", False),
        ("我今天只想吐槽，我是不是不适合写小说？", "holistic", True),
        ("我电脑卡住了", "holistic", True),
        ("拉链卡住了怎么办？", "holistic", True),
        ("你觉得我晚饭吃什么？", "holistic", True),
        ("老是卡文，我是不是没写故事的天赋？", "holistic", True),
    ]
    for query, expected_policy, expect_ctx in cases:
        res = send(client, root, sid, query)
        h = res["debug"]["holistic"]
        assert h["mention_policy"] == expected_policy, f"Wrong policy for {query}: {h}"
        if not expect_ctx:
            assert res["debug"]["memory_context"] == ""
        msgs = build_v2_messages(query, [], res["debug"]["memory_context"], mention_policy=h["mention_policy"])
        sys_prompt = msgs[0]["content"]
        if expected_policy == "no_past_mention":
            assert "不要主动提及" in sys_prompt
            assert "不要只给泛泛安慰" not in sys_prompt
        else:
            assert "不要主动提及" not in sys_prompt


def test_codex_e_malformed_quote_missing_message_id_rejects_claim_and_keeps_valid_sibling(tmp_path):
    """Codex Item E (P1): parser MUST NOT silently drop a quote missing message_id; tainted claim is rejected
    while valid sibling claim in same batch is preserved, and flat self_model without evidence is blocked."""
    from yuyi.provider import Provider
    from yuyi.service import ChatService
    from yuyi.store import Store

    store = Store(tmp_path / "e.sqlite3")
    cfg = dict(provider="api", model="offline-stub", persona_mode="v2_banter")
    w = store.create_workspace("畸形引文拦截", "holistic", holistic_mode="standard")["id"]
    sid = store.create_session(w)["id"]

    class SeedProvider(Provider):
        def complete(self, wid, rid, stage, messages, config, json_output=False):
            if stage == "extract":
                return json.dumps({"memories": [], "open_loops": []})
            if stage == "holistic_review":
                u = store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user'", (w,))["id"]
                return json.dumps({
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "午饭是鸡蛋，还讨厌电影",
                            "quotes": [{"message_id": u, "quote": "鸡蛋"}, {"quote": "我讨厌电影"}],
                        },
                        {
                            "section": "recent_digest",
                            "text": "午饭吃了鸡蛋。",
                            "quotes": [{"message_id": u, "quote": "鸡蛋"}],
                        },
                    ]
                }, ensure_ascii=False)
            return "好的。"

    svc = ChatService(store, SeedProvider(None, store), None)
    svc.chat(w, sid, ChatInput(content="午饭吃了鸡蛋。", request_id=uid()), config_override={**cfg, "provider": "demo"})
    state, warnings = svc.holistic.review(w, uid(), SeedProvider(None, store), svc.memory, cfg)
    assert "讨厌电影" not in state["user_model"]
    assert state["user_model"] == ""
    assert "鸡蛋" in state["recent_digest"]
    assert any("格式残缺" in warn for warn in warnings)

    # Also test legacy flat response with ONLY self_model and zero evidence -> blocked!
    class FlatSelfOnly(Provider):
        def complete(self, *args, **kw):
            return json.dumps({"self_model": "编造的过往自我认识。", "evidence": []}, ensure_ascii=False)

    st2, w2 = svc.holistic.review(w, uid(), FlatSelfOnly(None, store), svc.memory, cfg)
    assert "编造的过往自我认识" not in st2["self_model"]
    assert w2


def test_codex_f_past_recall_with_movie_book_words_and_no_unrelated_habit_leakage(tmp_path):
    """Codex Item F (P1):
    1. Past recall questions containing 电影/书单/推荐 MUST reach lookup judge & support assistant-reply search.
    2. Unrelated global habit card MUST NOT leak into exact lookup for '纸质手账'.
    3. New recommendation '有什么悬疑片推荐？' still skips unnecessary lookup.
    """
    from yuyi.models import Candidate, Extraction, HolisticLookupPlan
    from yuyi.service import ChatService
    from yuyi.store import Store

    lookup_reached = []

    class LookupSpy:
        def extract(self, *args, **kw):
            return Extraction(memories=[])
        def reply(self, *args, **kw):
            return "之前我给你推荐过《三体》和《银河帝国》。"
        def extract_agent_stance(self, *args, **kw):
            from yuyi.models import AgentStanceExtraction
            return AgentStanceExtraction(stances=[])
        def decide_holistic_lookup(self, wid, rid, query, *args, **kw):
            lookup_reached.append(query)
            if "悬疑片推荐" in query:
                return HolisticLookupPlan(need_lookup=False, queries=[], reason="new_rec")
            return HolisticLookupPlan(need_lookup=True, queries=["三体"], reason="spy")

    store = Store(tmp_path / "f.sqlite3")
    spy = LookupSpy()
    svc = ChatService(store, spy, None)
    cfg = dict(provider="api", model="offline-stub", persona_mode="v2_banter")
    w = store.create_workspace("精准翻查", "holistic")["id"]
    sid = store.create_session(w)["id"]

    t = "这阵子把作息往前调了一小时，早上清醒多了。"
    r = svc.chat(w, sid, ChatInput(content=t, request_id=uid()), config_override=cfg)
    u = store.one("SELECT user_message_id FROM turns WHERE id=?", (r["turn_id"],))["user_message_id"]
    svc.memory.ingest(w, u, [Candidate(kind="habit", key="作息", content=t, evidence_quote=t, scope="general")], auto_confirm=True)
    svc.memory.maintain(w, 95)
    svc.holistic.review(w, uid(), svc.provider if False else type("D", (), {
        "review_holistic": lambda *a, **k: __import__("yuyi.holistic", fromlist=["demo_review_holistic"]).demo_review_holistic(a[3], a[4], a[5])
    })(), svc.memory, {**cfg, "provider": "demo"})

    # 1. Unrelated global habit MUST NOT return on '纸质手账'!
    assert svc.holistic.controlled_search(w, svc.memory, ["纸质手账"]) == []

    # 2. Past recall queries with 电影 / 书单 / 推荐 MUST reach lookup judge; new recommendation MUST skip!
    state = svc.holistic.get_state(w)
    for q in ("我上回看的电影是哪部？", "去年我发你的书单有哪几本？", "你以前推荐过哪本书？",
              "我忘了之前为什么不用手账了，你还记得吗？", "上次你推荐的书叫什么？",
              "我忘了以前推荐的书名了，能再说一次吗？"):
        lk = svc.holistic.decide_and_lookup(w, uid(), q, state, [], spy, svc.memory, cfg)
        assert q in lookup_reached, f"Past recall was wrongly skipped before lookup judge: {q}"
        if "推荐" in q:
            assert any(h["source_type"] == "assistant_message" and "三体" in h["content"] for h in lk["hits"])

    lookup_reached.clear()
    # v0.6.0: no regex pre-blocks non-greeting queries; model judge decides need_lookup=False cleanly, while bare greetings skip!
    lk_new = svc.holistic.decide_and_lookup(w, uid(), "有什么悬疑片推荐？", state, [], spy, svc.memory, cfg)
    assert lk_new["need_lookup"] is False
    assert "有什么悬疑片推荐？" in lookup_reached
    lookup_reached.clear()
    lk_hi = svc.holistic.decide_and_lookup(w, uid(), "早啊", state, [], spy, svc.memory, cfg)
    assert lk_hi["need_lookup"] is False
    assert lookup_reached == []


def test_codex_a_compare_holistic_reports_injected_extract_failure_honestly(tmp_path):
    """Codex Item A: injecting 1 extract failure MUST surface in build_summary.failed & failures (never hidden)."""
    from scripts.compare_holistic import SharedBudget, SharedCappedProvider, run_strategy
    from yuyi.provider import ProviderError

    fixture = {
        "sessions": [{"day": 0, "title": "s0", "messages": ["记录一条测试消息。"]}],
        "advance_to_day": 5,
        "probes": [{"id": "p0", "name": "p0", "query": "早啊"}],
    }

    class FlakyExtractProvider(SharedCappedProvider):
        def extract(self, workspace_id, request_id, *args, **kwargs):
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO llm_calls(id,workspace_id,request_id,stage,provider,model,input_tokens,output_tokens,latency_ms,success,created_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (uid(), workspace_id, request_id, "extract", "api", "stub", 10, 0, 12.0, 0, self.store.now(workspace_id)),
                )
            raise ProviderError("SimulatedTimeout")

    budget = SharedBudget(0)
    out = run_strategy(
        "holistic",
        fixture,
        {"provider": "demo", "persona_mode": "v2_banter", "embedding_model": "", "sync_holistic_review": True},
        tmp_path,
        42,
        budget,
        provider_factory=lambda s, st, j, b: FlakyExtractProvider(s, st, j, b),
    )
    assert out["build_summary"]["failed"] == 1
    assert out["build_summary"]["failures"][0]["stage"] == "extract"
    assert out["build_summary"]["warnings"]


