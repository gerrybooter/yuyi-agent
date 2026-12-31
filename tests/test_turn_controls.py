"""Regression tests for the history boundary *at provider inputs*, including retries."""
import json

import pytest

from yuyi.holistic import resolve_past_policy
from yuyi.models import ChatInput, Extraction, HolisticLookupPlan
from yuyi.provider import ProviderError
from yuyi.service import ChatService
from yuyi.store import Store, uid, utcnow


class Recorder:
    def __init__(self):
        self.inputs = []
        self.extracts = 0
        self.fail = False

    def extract(self, *args, **kwargs):
        self.extracts += 1
        return Extraction(memories=[])

    def decide_holistic_lookup(self, *args, **kwargs):
        return HolisticLookupPlan(need_lookup=False, queries=[], reason="test")

    def reply(self, w, req, text, recent, context, selected, cfg, **kwargs):
        self.inputs.append((recent, context, selected, cfg.get("mention_policy"), kwargs))
        if self.fail:
            raise ProviderError("synthetic failure")
        return "收到。"

    def summarize(self, *args):
        return "旧摘要"


CFG = {"provider": "demo", "persona_mode": "v2_banter"}


def setup_space(tmp_path, strategy="holistic"):
    s = Store(tmp_path / "turns.db")
    w = s.create_workspace("测试", strategy)["id"]
    sid = s.create_session(w)["id"]
    with s.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (uid(), w, sid, "user", "我在桥北学滑冰。", utcnow(), uid()))
    return ChatService(s, Recorder(), None), w, sid


@pytest.mark.parametrize("strategy", ["holistic", "lifecycle", "summary", "none"])
@pytest.mark.parametrize("failed", [True, False])
def test_current_only_survives_restart_and_retry(tmp_path, strategy, failed):
    svc, w, sid = setup_space(tmp_path, strategy)
    data = ChatInput(content="讲讲落日", request_id=uid(), history_mode="current_only")
    svc.provider.fail = failed
    if failed:
        with pytest.raises(ProviderError):
            svc.chat(w, sid, data, config_override=CFG)
    else:
        svc.chat(w, sid, data, config_override=CFG)
        assert svc.chat(w, sid, data, config_override=CFG)["cached"]
    with pytest.raises(ValueError):
        svc.chat(w, sid, data.model_copy(update={"history_mode": "auto"}), config_override=CFG)
    tid = svc.store.one("SELECT id FROM turns")["id"]
    svc.provider.fail = False
    svc = ChatService(Store(svc.store.path), svc.provider, None)
    for _ in range(2):
        svc.retry_turn(w, sid, tid, config_override=CFG)
    assert svc.provider.extracts == 0
    assert len(svc.provider.inputs) == 3
    for recent, ctx, selected, policy, other in svc.provider.inputs:
        assert not (recent or ctx or selected)
        assert policy == "no_past_mention"
        assert not any(other[k] for k in ("cross_session_tail", "familiarity_text", "timeline_footprints", "digital_life_notes"))


@pytest.mark.parametrize("strategy", ["holistic", "lifecycle", "summary"])
def test_no_mention_survives_regeneration(tmp_path, strategy):
    svc, w, sid = setup_space(tmp_path, strategy)
    data = ChatInput(content="帮我想个开头", request_id=uid(), history_mode="no_past_mention")
    r = svc.chat(w, sid, data, config_override=CFG)
    svc.retry_turn(w, sid, r["turn_id"], config_override=CFG)
    assert [row[3] for row in svc.provider.inputs] == ["no_past_mention"] * 2
    if strategy == "holistic":
        assert all(not row[0] for row in svc.provider.inputs)  # 不提往事时只留隐式认识
    else:
        assert svc.provider.inputs[0][0]


def test_stronger_text_limit_wins_even_with_no_mention_button(tmp_path):
    assert resolve_past_policy("只看这段文字", "no_past_mention")[0] == "current_only"
    svc, w, sid = setup_space(tmp_path)
    data = ChatInput(content="只看这段文字", request_id=uid(), history_mode="no_past_mention")
    r = svc.chat(w, sid, data, config_override=CFG)
    svc.retry_turn(w, sid, r["turn_id"], config_override=CFG)
    assert not svc.provider.extracts
    assert all(not recent and not ctx for recent, ctx, *_ in svc.provider.inputs)


def test_legacy_controls_can_be_restored_from_completed_debug(tmp_path):
    svc, w, sid = setup_space(tmp_path)
    u = svc.store.one("SELECT id FROM messages")["id"]
    meta = {"holistic": {"past_policy": "current_only", "policy_source": "explicit_control"}}
    t, rid, aid = uid(), uid(), uid()
    with svc.store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (aid, w, sid, "assistant", "生成的旧回答", utcnow(), rid))
        db.execute("""INSERT INTO turns(id,workspace_id,session_id,request_id,user_message_id,
                    assistant_message_id,status,debug_json,created_at) VALUES(?,?,?,?,?,?,?,?,?)""",
                   (t, w, sid, rid, u, aid, "completed", json.dumps(meta), utcnow()))
    svc.retry_turn(w, sid, t, config_override=CFG)
    assert svc.provider.inputs[-1][3] == "no_past_mention"
    assert not svc.provider.inputs[-1][0]


def test_current_only_and_regeneration_do_not_bump_holistic_review_counter(tmp_path):
    svc, w, sid = setup_space(tmp_path, "holistic")
    r1 = svc.chat(w, sid, ChatInput(content="讲讲落日", request_id=uid(), history_mode="current_only"), config_override=CFG)
    assert svc.holistic.get_state(w)["turns_since_review"] == 0
    svc.retry_turn(w, sid, r1["turn_id"], config_override=CFG)
    assert svc.holistic.get_state(w)["turns_since_review"] == 0
    r2 = svc.chat(w, sid, ChatInput(content="今天散步了", request_id=uid()), config_override=CFG)
    assert svc.holistic.get_state(w)["turns_since_review"] == 1
    svc.retry_turn(w, sid, r2["turn_id"], config_override=CFG)
    assert svc.holistic.get_state(w)["turns_since_review"] == 1


def test_non_latest_failed_turn_is_not_retryable_in_messages_api(tmp_path):
    from fastapi.testclient import TestClient
    from yuyi.app import create_app
    app = create_app(tmp_path)
    svc = app.state.service
    w = app.state.store.rows("SELECT id FROM workspaces")[0]["id"]
    sid = app.state.store.rows("SELECT id FROM sessions WHERE workspace_id=?", (w,))[0]["id"]
    rec = Recorder()
    rec.fail = True
    svc.provider = rec
    with pytest.raises(ProviderError):
        svc.chat(w, sid, ChatInput(content="失败轮", request_id=uid()), config_override=CFG)
    rec.fail = False
    svc.chat(w, sid, ChatInput(content="成功轮", request_id=uid()), config_override=CFG)
    client = TestClient(app)
    msgs = client.get(f"/api/workspaces/{w}/sessions/{sid}/messages").json()
    failed_msg = next(m for m in msgs if m["content"] == "失败轮")
    assert failed_msg["turn_status"] == "failed"
    assert failed_msg["can_retry"] is False
