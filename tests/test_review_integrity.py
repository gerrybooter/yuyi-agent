"""Real SQLite stores and simulated review output, with no network access."""
import json

import pytest

from yuyi.holistic import HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import Candidate, HolisticReviewOutput
from yuyi.provider import Provider
from yuyi.store import Store, uid, utcnow


@pytest.fixture
def space(tmp_path):
    s = Store(tmp_path / "review.sqlite3")
    w = s.create_workspace("Conversation", "holistic")["id"]
    sid = s.create_session(w)["id"]

    def add(*texts):
        ids = [uid() for _ in texts]
        with s.connect() as db:
            db.executemany("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", [
                (mid, w, sid, "user", text, utcnow(), uid()) for mid, text in zip(ids, texts)
            ])
        return ids

    return s, w, HolisticEngine(s), MemoryEngine(s), add


def claim(section, mid, quote, text):
    return dict(section=section, text=text, quotes=[dict(message_id=mid, quote=quote)])


def apply(space, **fields):
    _, w, h, m, _ = space
    return h.apply_review_output(w, h.prepare_review_inputs(w, m),
                                 HolisticReviewOutput(**fields), memory_engine=m, check_guard=True)


@pytest.mark.parametrize("n", [39, 40, 41, 55, 100])
def test_rebuild_consumes_each_remaining_message_once(space, n):
    s, w, h, m, add = space
    first, *others = add(*(f"记录{i}" for i in range(n)))
    h.get_state(w)
    h.exclude_evidence(w, first)
    seen = []
    for i in range(3):
        prep = h.prepare_review_inputs(w, m)
        ids = [r["id"] for r in prep["target_msgs"]]
        assert not set(seen).intersection(ids)
        seen.extend(ids)
        if i == 0:
            out = HolisticReviewOutput(claims=[claim("user_model", others[0], "记录1", "第一批有效信息")])
        else:
            assert prep["prior"]["user_model"] == "第一批有效信息"
            out = HolisticReviewOutput(unchanged=True)
        st, _, result = h.apply_review_output(w, prep, out, memory_engine=m, check_guard=True)
        assert result == "applied"
        if not prep["has_more_batches"]:
            break
        # A restart must not rewind progress.
        h = HolisticEngine(Store(s.path))
    assert seen == others
    assert not st["dirty"] and st["pending_messages"] == 0
    assert st["user_model"] == "第一批有效信息"


def test_second_batch_failure_retries_and_reexclusion_invalidates_progress(space):
    _, w, h, m, add = space
    a, b, *tail = add(*(f"记录{i}" for i in range(45)))
    h.get_state(w)
    h.exclude_evidence(w, a)
    st, _, _ = apply(space, claims=[claim("user_model", b, "记录1", "早期内容")])
    prep = h.prepare_review_inputs(w, m)
    assert [msg["id"] for msg in prep["target_msgs"]] == tail[-4:]
    bad, _, outcome = apply(space, claims=[claim("user_model", tail[-1], "假话", "坏结果")])
    assert outcome == "rejected"
    assert bad["last_reviewed_msg_rowid"] == st["last_reviewed_msg_rowid"]
    h.exclude_evidence(w, b)
    _, _, outcome = h.apply_review_output(w, prep, HolisticReviewOutput(unchanged=True),
                                          memory_engine=m, check_guard=True)
    assert outcome == "discarded_stale"
    restart = h.prepare_review_inputs(w, m)
    assert restart["target_msgs"][0]["id"] == tail[0]
    assert not restart["prior"]["user_model"]


def test_episodes_only_invalid_sibling_and_explicit_clear(space):
    s, w, h, m, add = space
    # Legacy stored recent_digest claim regression: explicitly use standard mode.
    with s.connect() as db:
        db.execute("UPDATE workspaces SET holistic_mode='standard' WHERE id=?", (w,))
    u, v = add("我喜欢美术。", "英文交流用短句。")
    apply(space, claims=[claim("user_model", u, "喜欢美术", "偏爱美术"),
                         claim("relationship_model", v, "英文交流用短句", "英语用短句")])
    t, = add("去公园了。")
    st, _, out = apply(space, episodes=[dict(key="park", content="去公园", quotes=[
        dict(message_id=t, quote="去公园")])])
    assert out == "applied" and st["user_model"] == "偏爱美术"
    assert st["relationship_model"] == "英语用短句" and len(st["evidence"]) == 2
    st, warnings, out = apply(space, claims=[claim("user_model", t, "不存在", "怕冷"),
                                            claim("recent_digest", t, "公园", "去公园")])
    assert warnings and out == "applied"
    assert st["user_model"] == "偏爱美术" and st["recent_digest"] == "去公园"
    st, _, _ = apply(space, clear_sections=["user_model"])
    assert not st["user_model"] and st["relationship_model"] == "英语用短句"
    assert {e["section"] for e in st["evidence"]} == {"recent_digest", "relationship_model"}
    st, _, _ = apply(space, claims=[])
    assert st["recent_digest"] == "去公园"
    h.exclude_evidence(w, v)
    cleared, _, _ = apply(space, unchanged=True)
    assert not cleared["relationship_model"] and not cleared["evidence"]


def test_review_parser_handles_string_false_and_clear_only(space):
    s, w, _, _, _ = space
    class Parser(Provider):
        def complete(self, *args, **kw):
            return json.dumps(self.result)

    p = Parser(None, s)
    p.result = {"unchanged": "false", "claims": []}
    assert not p.review_holistic(w, uid(), {}, [], [], {"provider": "api"}).unchanged
    p.result = {"clear_sections": ["self_model"]}
    assert p.review_holistic(w, uid(), {}, [], [], {"provider": "api"}).clear_sections == ["self_model"]


@pytest.mark.parametrize("use_same_kind", [False, True])
@pytest.mark.parametrize("old_hobby", [False, True])
def test_two_facts_in_one_message_keep_their_own_quotes(space, use_same_kind, old_hobby):
    s, w, _, m, add = space
    mid, = add("我养了一只叫桂圆的猫。另外，我新学了木工。")
    cat = Candidate(kind="episode" if use_same_kind else "fact", key="cat",
                    content="猫叫桂圆", evidence_quote="叫桂圆的猫")
    hobby = Candidate(kind="episode", key="hobby", content="木工", evidence_quote="我新学了木工")
    cat_id = m.ingest(w, mid, [cat, hobby] if old_hobby else [cat], auto_confirm=True)[0][0]
    proposal = dict(key="wood", content="开始学木工", quotes=[dict(message_id=mid, quote="我新学了木工")])
    apply(space, unchanged=True, episodes=[proposal])
    apply(space, unchanged=True, episodes=[proposal])
    valid = [c for c in m.list(w) if c["status"] == "active"]
    assert len(valid) == 2 and m.get(w, cat_id)["content"] == "猫叫桂圆"
    quotes = {c["content"]: s.one("SELECT quote FROM memory_sources WHERE memory_id=?", (c["id"],))["quote"]
              for c in valid}
    assert quotes == {"猫叫桂圆": "叫桂圆的猫", "开始学木工": "我新学了木工"}


def test_repeated_key_does_not_replace_unrelated_quote(space):
    s, w, _, m, add = space
    mid, = add("周一去跳舞，周二去滑雪。")
    old = Candidate(kind="episode", key="activity", content="跳舞", evidence_quote="周一去跳舞")
    mid1 = m.ingest(w, mid, [old], auto_confirm=True)[0][0]
    apply(space, unchanged=True, episodes=[dict(key="activity", content="去滑雪",
          quotes=[dict(message_id=mid, quote="周二去滑雪")])])
    assert m.get(w, mid1)["content"] == "跳舞"
    assert m.get(w, mid1)["status"] == "active"
    assert s.one("SELECT quote FROM memory_sources WHERE memory_id=?", (mid1,))["quote"] == "周一去跳舞"


def test_card_delete_survives_source_cascade(space):
    s, w, h, m, add = space
    u, other = add("我的储物柜是石榴七号。", "今天散步了。")
    item = Candidate(kind="fact", key="locker", content="石榴七号", evidence_quote="石榴七号")
    card = m.ingest(w, u, [item], auto_confirm=True)[0][0]
    h.get_state(w)
    m.delete(w, card)
    h = HolisticEngine(Store(s.path))
    assert [r["id"] for r in h.prepare_review_inputs(w, m)["target_msgs"]] == [other]
    assert not h.controlled_search(w, m, ["储物柜"])
    assert s.one("SELECT content FROM messages WHERE id=?", (u,))["content"].startswith("我的储物柜")


def test_delete_preserves_only_disjoint_sibling_span(space):
    _, w, h, m, add = space
    mid, = add("猫叫桂圆。另外，我在学木工。")
    ids = m.ingest(w, mid, [
        Candidate(kind="fact", key="cat", content="猫叫桂圆", evidence_quote="猫叫桂圆"),
        Candidate(kind="episode", key="wood", content="学习木工", evidence_quote="我在学木工"),
    ])[0]
    m.delete(w, ids[0])
    hits = h.controlled_search(w, m, ["木工"])
    assert hits and "我在学木工" in str(hits)
    assert "桂圆" not in str(hits)
    assert not h.controlled_search(w, m, ["桂圆"])
    h.exclude_evidence(w, mid)
    assert not h.controlled_search(w, m, ["木工"])


def test_removing_second_session_purges_merged_detail(space):
    from yuyi.service import ChatService
    s, w, h, m, add = space
    u, = add("我去游泳。")
    second = s.create_session(w)["id"]
    v = uid()
    with s.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (v, w, second, "user", "队名叫雨燕。", utcnow(), uid()))
    apply(space, episodes=[dict(key="swim", content="游泳队名叫雨燕",
          quotes=[dict(message_id=u, quote="我去游泳"), dict(message_id=v, quote="队名叫雨燕")])])
    ChatService(s, None, None).delete_session(w, second)
    assert "雨燕" not in str(h.prepare_review_inputs(w, m)["enriched_cards"])
    assert not h.controlled_search(w, m, ["雨燕"])
    assert h.controlled_search(w, m, ["游泳"])
    assert not s.rows("PRAGMA foreign_key_check")


def test_cards_and_review_commit_or_roll_back_together(space):
    import sqlite3
    s, w, h, m, add = space
    u, = add("喜欢露营。")
    before = h.get_state(w)
    with s.connect() as db:
        db.execute("""CREATE TRIGGER fail_review BEFORE UPDATE ON holistic_state
                      BEGIN SELECT RAISE(ABORT, 'injected write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        apply(space, episodes=[dict(key="camp", content="喜欢露营",
              quotes=[dict(message_id=u, quote="喜欢露营")])])
    assert h.get_state(w) == before and not m.list(w)


def test_future_batch_quote_rejected_even_if_stored(space):
    s, w, h, m, add = space
    ids = add(*(f"内容{i}。" for i in range(41)))
    state, _, outcome = apply(space, claims=[claim("user_model", ids[-1], "内容40", "越过本批")])
    assert outcome == "rejected" and state["pending_messages"] == 41
    assert not m.upsert_holistic_episode(w, key="bad", content="跨空间引用",
        verified_quotes=[{"message_id":uid(), "quote":"内容40"}])


def test_rewritten_episode_retires_outdated_embedding(space):
    s, w, h, m, add = space
    mid, = add("坐船到了岛上。")
    candidate = Candidate(kind="episode", key="trip", content="旅行", evidence_quote="坐船到了岛上")
    card_id = m.ingest(w, mid, [candidate], embeddings=[[0.1, 0.2]])[0][0]
    apply(space, episodes=[dict(key="trip",content="乘船上岛",
          quotes=[dict(message_id=mid,quote="坐船到了岛上")])])
    assert m.get(w, card_id)["content"] == "乘船上岛"
    assert m.get(w, card_id)["embedding"] is None


def test_future_batch_edited_and_disjoint_cards_do_not_leak_into_first_batch(space):
    from yuyi.models import MemoryEdit
    _, w, h, m, add = space
    first_40 = add(*(f"普通记录{i}。" for i in range(40)))
    future_edit_mid, future_disjoint_mid, tail_mid = add(
        "以后要买手磨咖啡壶。", "猫叫桂圆。另外，我在学木工。", "第43条正常记录。",
    )
    edit_cid = m.ingest(
        w, future_edit_mid,
        [Candidate(kind="fact", key="grinder", content="想买手磨咖啡壶", evidence_quote="买手磨咖啡壶")],
        auto_confirm=True,
    )[0][0]
    m.edit(w, edit_cid, MemoryEdit(content="手动改写：打算买手磨咖啡壶"))
    cat_cid, wood_cid = m.ingest(
        w, future_disjoint_mid,
        [
            Candidate(kind="fact", key="cat", content="猫叫桂圆", evidence_quote="猫叫桂圆"),
            Candidate(kind="episode", key="wood", content="学习木工", evidence_quote="我在学木工"),
        ],
        auto_confirm=True,
    )[0]
    m.delete(w, cat_cid)
    prep = h.prepare_review_inputs(w, m)
    assert prep["has_more_batches"] is True
    batch1_ids = {c["id"] for c in prep["cards"]}
    assert edit_cid not in batch1_ids
    assert wood_cid not in batch1_ids
    assert [r["id"] for r in prep["target_msgs"]] == first_40
    # Advance through Batch 1 and confirm Batch 2 now legitimately sees both cards and tail_mid.
    h.apply_review_output(w, prep, HolisticReviewOutput(unchanged=True), memory_engine=m)
    prep2 = h.prepare_review_inputs(w, m)
    assert prep2["has_more_batches"] is False
    assert [r["id"] for r in prep2["target_msgs"]] == [tail_mid]
    batch2_ids = {c["id"] for c in prep2["cards"]}
    assert edit_cid in batch2_ids and wood_cid in batch2_ids
