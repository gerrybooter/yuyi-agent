"""Tests for v0.5.1 holistic 4-layer synergy strategy (offline, zero network calls)."""
import json
from datetime import datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.holistic import HOLISTIC_TOTAL_CHARS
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

    # 1. Explicit past-decision query triggers controlled Agentic DB Lookup and retrieves Day 0 reason
    recall = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    h_dbg = recall["debug"]["holistic"]
    assert h_dbg["scene_tier"] == "full"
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

    # 3. New-topic casual recommendation uses focused tier with implicitness restraint & skips DB lookup
    casual = send(client, root, sid, "有什么悬疑片推荐？")
    assert casual["debug"]["holistic"]["scene_tier"] == "focused"
    assert casual["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert casual["debug"]["holistic"]["temp_override"] is False
    assert "严禁点破" in casual["debug"]["memory_context"]
    assert casual["debug"]["holistic"]["budget_used"]["recent_digest"] == 0

    # 4. Temporary relax request suspends user_model habits cleanly
    relax = send(client, root, sid, "今天不想动脑，推荐部轻松的电影。")
    assert relax["debug"]["holistic"]["scene_tier"] == "focused"
    assert relax["debug"]["holistic"]["temp_override"] is True
    assert relax["debug"]["holistic"]["budget_used"]["user_model"] == 0
    assert "完全放下过往" in relax["debug"]["memory_context"]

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
    ws = client.post("/api/workspaces", json={"name": "撤回与替代测试", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid1 = client.get(f"{root}/sessions").json()[0]["id"]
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
        elif "回忆检索决策器" in sys_msg:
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
