"""Synthetic, isolated checks for correction, preference evidence and implicit cues."""
import json
from datetime import datetime, timedelta

import httpx
import pytest

from yuyi.config import Settings
from yuyi.cues import LISTEN_KEY, recurring_situation
from yuyi.memory import pack_reply
from yuyi.models import AgentStanceCandidate, Candidate, ChatInput, ConsolidationItem, MemoryEdit
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid


@pytest.fixture
def case(tmp_path):
    def no_network(_):
        pytest.fail("unexpected model call")

    store = Store(tmp_path / "synthetic.sqlite3")
    store.now = lambda w: (datetime(2026, 1, 1) + timedelta(days=store.workspace(w)["clock_days"])).isoformat()
    settings = Settings(tmp_path)
    provider = Provider(settings, store, httpx.MockTransport(no_network))
    service = ChatService(store, provider, settings)
    wid = store.create_workspace("synthetic", "lifecycle")["id"]
    return service, wid, store.create_session(wid)["id"]


def raw(case, text, role="user", request_id=None):
    service, wid, sid = case
    mid = uid()
    with service.store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (mid, wid, sid, role, text, service.store.now(wid), request_id or uid()))
    return mid


def chat(case, text):
    service, wid, sid = case
    return service.chat(wid, sid, ChatInput(content=text, request_id=uid()))["debug"]


def card(key, quote, kind="fact"):
    return Candidate(kind=kind, key=key, content=quote, evidence_quote=quote)


def test_proactive_prompt_starts_after_deletion(case, monkeypatch):
    svc, wid, sid = case
    first = chat(case, "我曾经住在风铃路77号。")
    svc.memory.delete(wid, first["written_memory_ids"][0])
    svc.memory.maintain(wid, .01)
    recent = chat(case, "明天下午我要交开题报告，现在还有两页没写完。")
    assert recent["recent_message_ids"] == []
    svc.memory.maintain(wid, 1)
    captures = []

    def intercept(workspace, request_id, stage, messages, config, json_output=False):
        assert stage == "proactive_gate"
        captures.append(messages[-1]["content"])
        return '{"action":"NO_REPLY"}'

    monkeypatch.setattr(svc.provider, "complete", intercept)
    svc.check_proactive(wid, sid, config_override={"provider": "api", "proactive_enabled": True})
    assert len(captures) == 1 and "风铃路" not in captures[0] and "开题报告" in captures[0]


@pytest.mark.parametrize("operation", ["edit", "correct", "retract", "delete"])
def test_same_evidence_and_assistant_do_not_reintroduce_old_claim(case, operation):
    svc, wid, _ = case
    engine = svc.memory
    before, after, side = "我家猫的名字叫豆包。", "我家猫的名字叫米粒。", "我喜欢看电影。"
    rid = uid()
    mid = raw(case, before + side, request_id=rid)
    ids, _ = engine.ingest(wid, mid, [card("name", before), card("event", before, "episode"), card("film", side)])
    opinion = "我觉得你家猫的名字豆包特别可爱。"
    aid = raw(case, opinion, "assistant", rid)
    stances, _ = engine.ingest_agent_stances(wid, mid, aid, [
        AgentStanceCandidate(key="name-opinion", content=opinion, evidence_quote=opinion)])
    engine.maintain(wid, .2)
    if operation == "correct":
        candidate = card("name", after).model_copy(update={"operation": "correct", "target_id": ids[0]})
        engine.ingest(wid, raw(case, after), [candidate])
    elif operation == "delete":
        engine.delete(wid, ids[0])
    else:
        edit = MemoryEdit(content=after) if operation == "edit" else MemoryEdit(status="retracted")
        engine.edit(wid, ids[0], edit)

    assert engine.get(wid, ids[2])["status"] == "active"
    for mid in (ids[1], stances[0]):
        assert engine.get(wid, mid)["status"] == "superseded"
    for query in ("你还记得我家猫的名字吗？", "豆包这个名字"):
        text, _ = engine.retrieve(wid, query, for_reply=True)
        assert "豆包" not in text
        if operation in {"edit", "correct"} and "还记得" in query:
            assert "米粒" in text
        pools = engine.prepare_llm_selector_candidates(wid, query)
        assert "豆包" not in str(pools["active_pool"] + pools["archived_pool"])


def test_later_stance_with_selected_source_invalidated_on_session_removal(case):
    svc, wid, sid = case
    quote = "我在栖云路开了一家书店。"
    ids, _ = svc.memory.ingest(wid, raw(case, quote), [card("store", quote)])
    later = (svc, wid, svc.store.create_session(wid)["id"])
    rid = uid()
    user = raw(later, "你觉得选址怎么样？", request_id=rid)
    view = "我觉得栖云路开书店挺合适。"
    assistant = raw(later, view, "assistant", rid)
    with svc.store.connect() as db:
        db.execute("""INSERT INTO turns(id,workspace_id,session_id,request_id,user_message_id,
                   assistant_message_id,status,debug_json,created_at) VALUES(?,?,?,?,?,?,?,?,?)""",
                   (uid(), wid, later[2], rid, user, assistant, "completed",
                    json.dumps({"selected_memories": [{"id": ids[0]}]}), svc.store.now(wid)))
    stances, _ = svc.memory.ingest_agent_stances(wid, user, assistant, [
        AgentStanceCandidate(key="opinion", content=view, evidence_quote=view)])
    svc.delete_session(wid, sid)
    assert svc.memory.get(wid, stances[0])["status"] == "superseded"
    assert not chat(later, "我们接着聊吧。")["recent_message_ids"]


@pytest.mark.parametrize("subject,name", [("猫", "米粒"), ("乐队", "长夏"), ("新店", "萤火")])
def test_explicit_lookup_handles_possessives_without_vector(case, subject, name):
    svc, wid, _ = case
    original = f"我家的{subject}叫{name}。"
    candidate = card("mine", original).model_copy(update={"content": f"用户的{subject}叫{name}。"})
    svc.memory.ingest(wid, raw(case, original), [candidate])
    other = f"朋友家的{subject}叫星星。"
    svc.memory.ingest(wid, raw(case, other), [card("other", other)])
    svc.memory.maintain(wid, 30)
    ctx, cards = svc.memory.retrieve(wid, f"你还记得我家{subject}叫什么吗？", for_reply=True)
    assert cards[0]["memory_key"] == "mine" and name in ctx
    assert not any(m.get("recall_anchor") for m in cards if m["memory_key"] == "other")


def test_correction_replay_uses_each_quote_once_after_a_month(case):
    svc, wid, _ = case
    first = "我家猫叫豆包，刚刚趴在键盘上睡着了。"
    change = "纠正一下，豆包是朋友家的猫，我家的猫叫米粒。"
    ids, _ = svc.memory.ingest(wid, raw(case, first), [card("pet", first), card("nap", first, "episode")])
    svc.memory.maintain(wid, 1)
    changes = [
        Candidate(key="pet", kind="fact", content="用户的猫叫米粒。", operation="correct",
                  target_id=ids[0], evidence_quote=change, importance=.9),
        Candidate(key="nap", kind="episode", content="朋友的猫在键盘上睡着了。", operation="correct",
                  target_id=ids[1], evidence_quote=change, importance=.9),
    ]
    svc.memory.ingest(wid, raw(case, change), changes)
    svc.memory.maintain(wid, 29)
    session = svc.store.create_session(wid)["id"]
    debug = chat((svc, wid, session), "你还记得我家猫叫什么吗？")
    assert debug["memory_context"].count(change) == 1
    assert first not in debug["memory_context"]
    assert not debug["near_timeline_context"] and not debug["mid_timeline_context"]
    assert debug["retrieval_report"]["suppressed_counts"]["duplicate_quote"] == 1
    assert debug["retrieval_report"]["suppressed_counts"]["budget_trimmed"] == 0


@pytest.mark.parametrize("remove_first", [False, True])
def test_shared_vector_only_invalidated_if_card_must_change(case, remove_first):
    svc, wid, sid = case
    second = (svc, wid, svc.store.create_session(wid)["id"])
    for where, text in [(case, "我以前最喜欢在河边骑车。"), (second, "我喜欢骑车。")]:
        ids, _ = svc.memory.ingest(wid, raw(where, text), [card("bike", text)], embeddings=[[1.0, 0.0]])
    result = svc.delete_session(wid, sid if remove_first else second[2])
    assert result["vectors_invalidated"] == int(remove_first)
    item = svc.memory.get(wid, ids[0])
    assert (item["embedding"] is None) == remove_first
    assert ("河边" not in item["content"]) == remove_first


@pytest.mark.parametrize("second_key", [None, "different_key"])
def test_listening_preference_survives_missing_or_renamed_extraction(case, second_key):
    svc, wid, _ = case
    first = "我诉苦时希望先听我说，别一上来就分析。"
    second = "工作好烦，别说教，我就是想吐个槽。"
    steps = []
    for text, key in [(first, "venting"), (second, second_key)]:
        report = {}
        candidates = [card(key, text, "habit")] if key else []
        svc.memory.ingest(wid, raw(case, text), candidates, auto_confirm=True, habit_report=report)
        steps.append(report)
        svc.memory.maintain(wid, 4)
    svc.memory.maintain(wid, 20)
    [habit] = svc.memory.list(wid)
    assert habit["memory_key"] == LISTEN_KEY
    assert habit["status"] == "active" and habit["habit_mode"] == "confirmed"
    assert steps[1]["alignment"] == ("aligned" if second_key else "from_quote")
    assert steps[1]["decisions"][0]["decision"] == "reinforced"
    assert "先听" in svc.memory.retrieve(wid, "最近很烦。", for_reply=True)[0]


@pytest.mark.parametrize("text", [
    "今天我希望你先听我说，我只是想吐槽。", "这一次只是心烦。", "我只想吐槽。",
    "朋友说他好烦，别说教，先听我说。", "我心烦的时候不用先听我说，直接给我建议。",
    "还是那次，别说教，我就是想吐个槽。",
])
def test_no_automatic_preference_from_incidental_wording(case, text):
    svc, wid, _ = case
    svc.memory.ingest(wid, raw(case, text), [], auto_confirm=True)
    assert not svc.memory.list(wid)


def test_recurring_pattern_requires_two_distinct_episodes_and_hides_names(case):
    svc, wid, _ = case
    for i, text in enumerate(["巷子里的月桂店很好吃", "周末赶进度外卖凑合", "中午忙得只好点快餐"]):
        candidate = card(str(i), text, "episode").model_copy(update={"topics": ["饮食"]})
        svc.memory.ingest(wid, raw(case, text), [candidate])
        svc.memory.maintain(wid, 1)
    [(topic, episodes)] = svc.memory.find_consolidation_candidates(wid)
    imp = svc.memory.save_consolidation(wid, topic, episodes, ConsolidationItem(
        key="meals", content="喜欢月桂店，忙时吃快餐", scope="月桂店"))
    for query, expected in [("今晚吃饭", "时间紧"), ("Meal?", "time pressure"), ("夕飯どうする？", "余裕")]:
        text, _ = pack_reply([imp], query=query)
        assert expected in text and "月桂店" not in text
    assert not recurring_situation(["今天不用加班", "这次加班", "做了便当"])
