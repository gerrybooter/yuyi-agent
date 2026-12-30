"""Offline regression tests for source boundaries, review integrity and turn-level consent."""
import pytest

from yuyi.holistic import HolisticEngine, past_policy
from yuyi.memory import MemoryEngine
from yuyi.models import Candidate, ChatInput, Extraction, HolisticReviewOutput, MemoryEdit
from yuyi.service import ChatService
from yuyi.store import Store, uid, utcnow
from yuyi.provider import Provider, ProviderError


@pytest.mark.parametrize("response", ["{}", '{"claims":[{}]}', '{"claims":["bad"]}'])
def test_corrupt_review_cannot_masquerade_as_intentional_empty_result(response):
    class Parser(Provider):
        def complete(self, *args, **kwargs):
            return response
    with pytest.raises(ProviderError):
        Parser(None, None).review_holistic("w", "r", {}, [], [], {"provider": "api"})


@pytest.fixture
def space(tmp_path):
    store = Store(tmp_path / "observations.sqlite3")
    wid = store.create_workspace("合成", "holistic")["id"]
    sid = store.create_session(wid)["id"]
    return store, wid, sid


def record(space, text):
    store, wid, sid = space
    mid = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (mid, wid, sid, "user", text, utcnow(), uid()))
    return mid


@pytest.mark.parametrize("edit", [MemoryEdit(importance=0.73), MemoryEdit(status="archived")])
def test_metadata_edit_does_not_authorize_excluded_quote(space, edit):
    store, wid, _ = space
    h, m = HolisticEngine(store), MemoryEngine(store)
    ids = []
    for text, body in [
        ("上次去星砂影院看了场午夜电影，印象特别深。", "用户去过星砂影院看午夜电影"),
        ("又去星砂影院看新片了。", "用户又去了星砂影院"),
    ]:
        ids.append(record(space, text))
        m.ingest(wid, ids[-1], [Candidate(key="影院", content=body,
                 evidence_quote=text, topics=["星砂影院"])], auto_confirm=True)
    assert len(m.list(wid)) == 1
    m.edit(wid, m.list(wid)[0]["id"], edit)
    h.get_state(wid)
    h.exclude_evidence(wid, ids[0])
    assert "午夜" not in str(h.controlled_search(wid, m, ["午夜电影"]))
    assert "午夜" not in str(h.prepare_review_inputs(wid, m)["enriched_cards"])
    assert any(x["id"] == ids[1] for x in h.controlled_search(wid, m, ["星砂影院"]))
    cards = m.list(wid)
    m.attach_recall_quotes(wid, cards, allowed_message_ids={ids[1]})
    assert cards[0]["source_message_id"] == ids[1]


@pytest.mark.parametrize("query,expected", [
    ("我忘了之前为什么不用纸质手账了，你还记得吗？", "normal"),
    ("我忘了以前推荐的书名了，能再说一次吗？", "normal"),
    ("我不想翻旧账，你觉得我适不适合读研？", "implicit_only"),
    ("你觉得我适不适合写小说？别拿过去的事举例。", "implicit_only"),
    ("Please don’t bring up my past.", "implicit_only"),
    ("前の話は持ち出さないで。", "implicit_only"),
    ("你能只根据这段文字判断我适不适合写小说吗？", "current_only"),
    ("Please ignore our previous messages.", "current_only"),
    ("前の話を参考にしないで。", "current_only"),
])
def test_history_intent(space, query, expected):
    store, wid, _ = space
    h = HolisticEngine(store)
    assert past_policy(query) == expected
    state = dict(h.get_state(wid), user_model="记得一次讨论")
    result = h.assemble_context(wid, query, state, [], {})
    assert (result["mention_policy"] == "no_past_mention") == (expected != "normal")
    assert bool(result["context"]) == (expected != "current_only")


def test_current_only_skips_all_other_model_stages(space):
    store, wid, sid = space
    record(space, "上次的项目是写小说")
    class ReplyOnly:
        def reply(self, w, req, text, recent, ctx, selected, cfg, **kw):
            assert not recent and not ctx and not selected and not any(kw[k] for k in (
                "cross_session_tail", "familiarity_text", "digital_life_notes", "timeline_footprints"))
            assert cfg["mention_policy"] == "no_past_mention"
            return "我觉得这段文字中的人物对话可以再精简一点。"

    svc = ChatService(store, ReplyOnly(), None)
    for _ in range(5):
        svc.holistic.bump_turn(wid)
    result = svc.chat(wid, sid, ChatInput(content="只看这段文字给我意见", request_id=uid()),
                      config_override={"provider": "api", "model": "stub", "digital_life_enabled": True})
    assert result["debug"]["holistic"]["review_reason"] == "current_only"
    assert result["debug"]["recent_message_ids"] == []


def test_ordinary_decision_is_not_forced_into_companion(space):
    store, wid, _ = space
    h = HolisticEngine(store)
    state = dict(h.get_state(wid), user_model="写作的时候在意逻辑")
    for q in ("你觉得我是不是应该换个键盘？", "你觉得我是不是应该订票？", "我是不是不适合读研？"):
        assert h.assemble_context(wid, q, state, [], {})["mention_policy"] == "holistic"
    # Frozen experimental condition override works for normal turns, while user refusal still wins
    assert h.assemble_context(wid, "推荐部电影", state, [], {}, forced_mention_policy="restrained")["mention_policy"] == "restrained"
    assert h.assemble_context(wid, "别提以前的事，推荐部电影", state, [], {}, forced_mention_policy="free")["mention_policy"] == "no_past_mention"


def test_rejected_batch_preserves_valid_state_and_cursor_but_never_revives_exclusions(space):
    store, wid, _ = space
    h, m = HolisticEngine(store), MemoryEngine(store)
    first = record(space, "我喜欢散步")
    def apply(mid, quote):
        output = HolisticReviewOutput(claims=[dict(section="user_model", text="爱散步",
            quotes=[dict(message_id=mid, quote=quote)])])
        return h.apply_review_output(wid, h.prepare_review_inputs(wid, m), output, check_guard=True)
    good, _, _ = apply(first, "我喜欢散步")
    second = record(space, "今天下雨了")
    rejected, warnings, outcome = apply(second, "不存在的引文")
    assert outcome == "rejected" and warnings
    for key in ("version", "last_reviewed_msg_rowid", "evidence", "user_model"):
        assert rejected[key] == good[key]
    assert rejected["pending_messages"] == 1
    h.exclude_evidence(wid, first)
    dirty, _, outcome = apply(first, "我喜欢散步")
    assert outcome == "rejected" and dirty["dirty"]
    assert not dirty["user_model"] and not dirty["evidence"]
    empty_bad, _, outcome_bad = h.apply_review_output(wid, h.prepare_review_inputs(wid, m),
                                                      HolisticReviewOutput(claims=[]))
    assert outcome_bad == "rejected" and empty_bad["dirty"]
    empty, _, outcome = h.apply_review_output(wid, h.prepare_review_inputs(wid, m),
                                              HolisticReviewOutput(unchanged=True, claims=[]))
    assert outcome == "applied" and not empty["dirty"]


@pytest.mark.parametrize("sync", [True, False])
def test_review_validation_failure_reported_without_automatic_retry(space, sync):
    store, wid, sid = space
    class Stub:
        def extract(self, *args, **kw):
            return Extraction(memories=[])
        def reply(self, *args, **kw):
            return "好的。"
        def review_holistic(self, w, rid, prior, msgs, *args, **kw):
            with store.connect() as db:
                db.execute("INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                           (uid(), w, rid, "holistic_review", "api", "stub", 1, 1, 1, 1, utcnow()))
            return HolisticReviewOutput(claims=[dict(section="user_model", text="爱散步",
                quotes=[dict(message_id=msgs[0]["id"], quote="错引")])])
    svc = ChatService(store, Stub(), None)
    cfg = dict(provider="api", model="stub", sync_holistic_review=sync)
    for i in range(5):
        res = svc.chat(wid, sid, ChatInput(content=f"第{i}轮", request_id=uid()), config_override=cfg)
    svc.wait_holistic_review(wid, timeout=5)
    assert svc.holistic_review_status(wid)["state"] == "failed"
    assert len(store.rows("SELECT * FROM llm_calls")) == 1
    assert svc.holistic.get_state(wid)["version"] == 0
    if sync:
        assert res["debug"]["warnings"]
        assert res["debug"]["calls"][0]["stage"] == "holistic_review"
        assert res["debug"]["holistic"]["review_mode"] == "rejected"
