"""Tests for v0.5.0 holistic 3-layer synergy strategy (offline, zero network calls)."""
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
    assert "两面证据" in state["user_model"] or "反证" in json.dumps(state["evidence"], ensure_ascii=False)
    assert state["relationship_model"] and state["self_model"] and state["recent_digest"]
    assert len(state["evidence"]) >= 3
    assert state["budget"]["blocks_used"] <= HOLISTIC_TOTAL_CHARS

    # 1. Explicit past-decision query triggers controlled Agentic DB Lookup and retrieves Day 0 reason
    recall = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    h_dbg = recall["debug"]["holistic"]
    assert h_dbg["lookup"]["need_lookup"] is True
    assert h_dbg["lookup"]["hits"]
    assert any("老方案" in h["content"] or "纯全文总结" in h["content"] for h in h_dbg["lookup"]["hits"])
    assert h_dbg["total_chars"] <= HOLISTIC_TOTAL_CHARS

    # 2. New-topic casual recommendation does NOT trigger DB lookup; replies from 4-block understanding
    casual = send(client, root, sid, "有什么悬疑片推荐？")
    assert casual["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert casual["debug"]["holistic"]["temp_override"] is False
    assert "我眼中的你" in casual["debug"]["memory_context"]

    # 3. Temporary relax request sets temp_override flag
    relax = send(client, root, sid, "今天不想动脑，推荐部轻松的电影。")
    assert relax["debug"]["holistic"]["temp_override"] is True
    assert "优先听从眼前这一句" in relax["debug"]["memory_context"]

    # Demo workspace never invokes paid LLM APIs
    assert client.get(f"{root}/stats").json()["llm"]["calls"] == 0


def test_holistic_exclusion_and_deletion_block_backflow(client):
    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"
    st = client.app.state.store

    # Exclude one cited message from holistic evidence -> clears stale text & marks dirty
    state = client.get(f"{root}/holistic").json()
    target_mid = state["evidence"][0]["message_id"]
    after_excl = client.delete(f"{root}/holistic/evidence/{target_mid}").raise_for_status().json()
    assert after_excl["dirty"] is True
    assert after_excl["user_model"] == ""
    assert all(ev["message_id"] != target_mid for ev in after_excl["evidence"])
    # Original message stays intact in DB
    assert st.one("SELECT id FROM messages WHERE id=?", (target_mid,))

    # Rebuilding review must not re-cite the excluded message
    rebuilt = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert rebuilt["dirty"] is False
    assert all(ev["message_id"] != target_mid for ev in rebuilt["evidence"])

    # Deleting the Day 0 session removes the old-plan reason from BOTH holistic state and agentic lookup
    sessions = client.get(f"{root}/sessions").json()
    day0_sess = next(s for s in sessions if "老方案" in s["title"])
    client.delete(f"{root}/sessions/{day0_sess['id']}").raise_for_status()
    after_del = client.get(f"{root}/holistic").json()
    assert after_del["dirty"] is True
    res = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    assert "纯全文总结" not in res["debug"]["memory_context"]
    assert not any("纯全文总结" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])
    assert not st.rows("PRAGMA foreign_key_check")


def test_holistic_retracted_card_cannot_leak_via_lookup(client):
    ws = client.post("/api/workspaces", json={"name": "协同测试", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid1 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    client.post(f"{root}/maintenance", json={"advance_days": 20}).raise_for_status()

    # Retract the cinema card
    cards = client.get(f"{root}/memories").json()
    cinema_card = next(c for c in cards if "星砂影院" in c["content"])
    client.patch(f"{root}/memories/{cinema_card['id']}", json={"status": "retracted"}).raise_for_status()

    sid2 = client.post(f"{root}/sessions", json={"title": "追问测试"}).json()["id"]
    res = send(client, root, sid2, "你还记得我上次去哪家影院看电影吗？")
    assert "星砂影院" not in res["debug"]["memory_context"]
    assert not any("星砂影院" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])


def test_holistic_live_protocol_verifies_quotes_and_rejects_hallucinations(tmp_path):
    calls = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        calls.append(sys_msg[:40])
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            real_user_msg = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            real_asst_msg = next((m for m in payload["recent_dialogue_messages"] if m["role"] == "assistant"), None)
            out = {
                "user_model": "工作时注重推导依据，娱乐偏好证据不足。",
                "relationship_model": "讨论直接坦率。",
                "self_model": "保持诚实 AI 视角。",
                "recent_digest": "讨论了推导逻辑。",
                "evidence": [
                    {"section": "user_model", "claim": "合法证据", "message_id": real_user_msg["id"], "quote": real_user_msg["content"][:10]},
                    {"section": "user_model", "claim": "编造引文", "message_id": real_user_msg["id"], "quote": "从未说过的假话"},
                    *([{"section": "user_model", "claim": "拿助手冒充用户", "message_id": real_asst_msg["id"], "quote": real_asst_msg["content"][:8]}] if real_asst_msg else []),
                ],
            }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            q = json.loads(body["messages"][-1]["content"])["current_query"]
            need = "老方案" in q
            content = json.dumps({"need_lookup": need, "queries": ["老方案"] if need else [], "reason": "mock"}, ensure_ascii=False)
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
        send(c, root, sid, "我放弃了老方案，因为容易把细节改偏。")
        rev = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert len(rev["evidence"]) == 1
        assert rev["evidence"][0]["claim"] == "合法证据"
        assert len(rev["warnings"]) >= 1

        sid2 = c.post(f"{root}/sessions", json={"title": "新窗口"}).json()["id"]
        reply = send(c, root, sid2, "你还记得我为什么放弃老方案吗？")
        assert reply["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("老方案" in h["content"] for h in reply["debug"]["holistic"]["lookup"]["hits"])
        assert reply["debug"]["holistic"]["total_chars"] <= HOLISTIC_TOTAL_CHARS


@pytest.mark.parametrize("strategy", ["lifecycle", "summary", "none"])
def test_non_holistic_workspace_rejects_holistic_review(client, strategy):
    ws = client.post("/api/workspaces", json={"name": f"对照-{strategy}", "strategy": strategy}).raise_for_status().json()
    root = f"/api/workspaces/{ws['id']}"
    assert client.get(f"{root}/holistic").json()["enabled"] is False
    assert client.post(f"{root}/holistic/review", json={"force": True}).status_code == 400
