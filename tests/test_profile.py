"""Test cross-topic transfer with a synthetic history and no network."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts.compare_profiles import replay
from scripts.compare_strategies import CappedProvider
from yuyi.app import create_app
from yuyi.config import Settings
from yuyi.memory import CONTEXT_BYTES
from yuyi.profile import PROFILE_BYTES, SELF_VOICE, observe, overview
from yuyi.store import Store, uid


@pytest.fixture
def client(tmp_path):
    def forbid(_):
        pytest.fail("Unexpected network access in offline profile demo")

    app = create_app(tmp_path, httpx.MockTransport(forbid))
    st = app.state.store
    st.now = lambda wid: (datetime(2026, 1, 1) + timedelta(days=st.workspace(wid)["clock_days"])).isoformat()
    with TestClient(app) as c:
        yield c


def setup_demo(client):
    sample = client.post("/api/demo/profile").raise_for_status().json()
    return "/api/workspaces/" + sample["workspace"]["id"], sample["session"]["id"]


def send(client, root, sid, text, request_id=None):
    return client.post(f"{root}/sessions/{sid}/chat", json={
        "content": text, "request_id": request_id or uid(),
    }).raise_for_status().json()


def advance(client, root, days=1):
    client.post(root + "/maintenance", json={"advance_days": days}).raise_for_status()


def test_profile_crosses_topics_and_is_switchable(client):
    root, sid = setup_demo(client)
    q = "有什么悬疑片推荐？"
    result = send(client, root, sid, q)["debug"]
    assert not result["selected_memories"] and not result["near_timeline_context"] and not result["mid_timeline_context"]
    assert "内部逻辑" in result["memory_context"]
    assert "检查这份方案" not in result["memory_context"]
    assert result["profile"]["reason"] == "applied"
    assert len(result["profile"]["context"].encode()) <= PROFILE_BYTES
    assert result["memory_bytes"] <= CONTEXT_BYTES
    assert {i["signal"] for i in result["profile"]["used"]} == {"review", "reasoning"}
    client.put(root + "/profile", json={"enabled": False}).raise_for_status()
    disabled = send(client, root, sid, q)["debug"]
    assert not disabled["memory_context"] and disabled["profile"] is None
    send(client, root, sid, "我平时喜欢轻松的电影。")
    restored = client.put(root + "/profile", json={"enabled": True}).json()
    assert not any(i["signal"] == "easy" for i in restored["items"])
    assert send(client, root, sid, q)["debug"]["profile"]["reason"] == "applied"
    assert client.get(root + "/stats").json()["llm"]["calls"] == 0


def test_situational_preference_and_current_request_override_inference(client):
    root, sid = setup_demo(client)
    now = send(client, root, sid, "今天不想动脑，推荐部轻松的电影。")["debug"]
    assert now["profile"]["reason"] == "current" and not now["profile"]["used"]
    assert send(client, root, sid, "今天请简短讲讲这部电影。")["debug"]["profile"]["reason"] == "current"
    assert send(client, root, sid, "今晚想看一部悬疑片，有推荐吗？")["debug"]["profile"]["reason"] == "applied"
    assert send(client, root, sid, "Tonight any mystery movie recommendations?")["debug"]["profile"]["reason"] == "applied"
    assert not send(client, root, sid, "给朋友推荐部电影吧")["debug"]["profile"]["used"]
    assert send(client, root, sid, "推荐部电影？")["debug"]["profile"]["reason"] == "applied"
    send(client, root, sid, "平时我看电影就喜欢轻松的，以后不要按工作时的样子推。")
    advance(client, root)
    result = send(client, root, sid, "有什么电影值得看？")["debug"]["profile"]
    assert [i["signal"] for i in result["used"]] == ["easy"]
    assert "内部逻辑" in send(client, root, sid, "帮我分析报告")["debug"]["profile"]["context"]
    send(client, root, sid, "我现在改主意了，我喜欢烧脑的电影。")
    assert [i["signal"] for i in send(client, root, sid, "电影推荐？")["debug"]["profile"]["used"]] == ["complex"]
    assert send(client, root, sid, "还记得我说过哪部电影吗？")["debug"]["profile"]["reason"] == "recall"


def test_distinct_turns_only_and_no_reinforcement_from_retry(client):
    wid = client.post("/api/workspaces", json={"name": "legacy-profile", "strategy": "lifecycle"}).raise_for_status().json()["id"]
    root = f"/api/workspaces/{wid}"
    sid = client.get(root + "/sessions").json()[0]["id"]
    text = "这个结论有什么证据？"
    request = uid()
    msg = send(client, root, sid, text, request)
    assert send(client, root, sid, text, request)["cached"]
    client.post(f"{root}/sessions/{sid}/turns/{msg['turn_id']}/retry").raise_for_status()
    send(client, root, sid, "能给我证据吗？")
    advance(client, root)
    send(client, root, sid, text)
    advance(client, root)
    latest = send(client, root, sid, "还有什么证据支持这个判断？")["debug"]
    assert not latest["profile"]["used"]
    item = next(i for i in overview(client.app.state.store, wid) if i["signal"] == "reasoning")
    assert item["count"] == 2 and item["basis"] == "pending"


@pytest.mark.parametrize("remove", ["exclude", "delete_session", "delete_card", "edit", "retract", "age"])
def test_sources_can_leave_the_profile(client, remove):
    root, sid = setup_demo(client)
    wid = root.split("/")[-1]
    st = client.app.state.store
    item = next(i for i in overview(st, wid) if i["signal"] == "reasoning")
    source = item["sources"][0]["message_id"]
    other = client.get("/api/workspaces").json()[0]["id"]
    assert client.delete(f"/api/workspaces/{other}/profile/{source}").status_code == 404
    if remove == "exclude":
        client.delete(root + "/profile/" + source).raise_for_status()
        assert st.one("SELECT 1 FROM messages WHERE id=?", (source,))
        assert not client.post(root + "/profile/import").json()["added"]
    elif remove == "age":
        advance(client, root, 91)
    elif remove == "delete_session":
        session = st.one("SELECT session_id FROM messages WHERE id=?", (source,))["session_id"]
        client.delete(root + "/sessions/" + session).raise_for_status()
    else:
        card = st.one("SELECT memory_id FROM memory_sources WHERE message_id=?", (source,))["memory_id"]
        url = root + "/memories/" + card
        if remove == "delete_card":
            client.delete(url).raise_for_status()
        else:
            client.patch(url, json={"content": "普通聊天"} if remove == "edit" else {"status": "retracted"}).raise_for_status()
    assert not send(client, root, sid, "推荐部电影吧")["debug"]["profile"]["used"]
    assert not st.rows("PRAGMA foreign_key_check")


@pytest.mark.parametrize("mode", ["none", "summary"])
def test_control_workspace_has_no_profile(client, mode):
    wid = client.post("/api/workspaces", json={"strategy": mode}).json()["id"]
    root = "/api/workspaces/" + wid
    sid = client.get(root + "/sessions").json()[0]["id"]
    assert send(client, root, sid, "我喜欢轻松的电影。")["debug"]["profile"] is None
    assert not client.get(root + "/profile").json()["enabled"]
    assert client.put(root + "/profile", json={"enabled": True}).status_code == 400
    assert not client.app.state.store.rows("SELECT * FROM profile_signals")


def test_observations_use_only_verified_words():
    assert not observe("今天我只想放松，推荐个电影。")
    assert not observe("朋友说我喜欢烧脑的电影。")
    assert not observe("你好", [{"signal": "reasoning", "quote": "能给我推导吗？"}])
    assert not observe("记得吗", [None, {"signal": [], "quote": "记得吗"}])
    data = observe("我看电影就喜欢轻松的，以后别按工作时的偏好推荐。",
                   [{"signal": "candor", "quote": "以后别按工作时的偏好推荐。"}])
    assert [x["signal"] for x in data] == ["easy"]


def test_legacy_import_is_opt_in_and_exclusions_survive(client):
    root, sid = setup_demo(client)
    st = client.app.state.store
    wid = root.split("/")[-1]
    with st.connect() as db:
        db.execute("DELETE FROM profile_signals")
        db.execute("UPDATE turns SET debug_json='{}' WHERE workspace_id=?", (wid,))
    assert not client.get(root + "/profile").json()["items"]
    imported = client.post(root + "/profile/import").raise_for_status().json()
    assert imported["added"] > 0
    assert not client.post(root + "/profile/import").json()["added"]
    source = imported["items"][0]["sources"][0]["message_id"]
    client.delete(root + "/profile/" + source).raise_for_status()
    assert not client.post(root + "/profile/import").json()["added"]
    assert not send(client, root, sid, "推荐部电影？")["debug"]["profile"]["used"]
    assert not st.rows("SELECT * FROM llm_calls")


def test_live_protocol_uses_user_evidence_only_and_no_extra_calls(tmp_path):
    requests = []

    def mock(req):
        body = json.loads(req.content)
        requests.append(body)
        if "response_format" in body:
            user = json.loads(body["messages"][-1]["content"])["current_user_text"]
            output = json.dumps({"memories": [], "observations": [
                {"signal": "examples", "quote": "从未说过的内容"},
                {"signal": "reasoning", "quote": user},
            ]}, ensure_ascii=False)
        else:
            output = "我喜欢看轻松的电影。"
        return httpx.Response(200, json={"choices": [{"message": {"content": output}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock"}).raise_for_status()
        wid = c.post("/api/workspaces", json={"name": "legacy-live-profile", "strategy": "lifecycle"}).raise_for_status().json()["id"]
        root = "/api/workspaces/" + wid
        sid = c.get(root + "/sessions").json()[0]["id"]
        for i in range(3):
            send(c, root, sid, f"第{i}种说法能站得住吗？")
            # Keep the independent timeline summarizer out of this call-count check.
            advance(c, root, 16)
        assert len(requests) == 6
        assert "内部逻辑" not in requests[-1]["messages"][0]["content"]
        assert [it["signal"] for it in overview(c.app.state.store, wid)] == ["reasoning"]
        advance(c, root, 16)
        fresh = c.post(root + "/sessions", json={}).json()["id"]
        send(c, root, fresh, "推荐部电影？")
        prompt = requests[-1]["messages"][0]["content"]
        assert "内部逻辑" in prompt and SELF_VOICE in prompt
        assert "能站得住" not in prompt and "轻松的电影" not in prompt
        assert len(requests) == 8
        c.put(root + "/profile", json={"enabled": False})
        send(c, root, fresh, "推荐一本小说？")
        assert "observations" not in requests[-2]["messages"][0]["content"]
        assert SELF_VOICE not in requests[-1]["messages"][0]["content"]


def test_frozen_history_replay_does_not_learn_questions(tmp_path):
    fixture = json.loads((Path(__file__).parents[1] / "experiments/profile_transfer.json").read_text(encoding="utf8"))
    store = Store(tmp_path / "replay.sqlite3")
    provider = CappedProvider(Settings(tmp_path), store, tmp_path / "log", 0)
    results = [replay(store, provider, {"provider":"demo"}, history, fixture, 42)
               for history in fixture["histories"]]
    for r in results:
        assert r["first"]["shared_card_count"] == 0
        assert r["first"]["profile"]["reason"] == "applied"
        assert r["temporary"]["profile"]["reason"] == "current"
        assert r["followup"]["profile"]["reason"] == "scoped"
        assert set(x["condition"] for x in r["first"]["outputs"]) == {"cards", "summary", "profile"}
    assert results[0]["first"]["profile"]["context"] != results[1]["first"]["profile"]["context"]
    assert not store.rows("SELECT id FROM messages WHERE content=?", (fixture["question"],))
    assert provider.count == 0
