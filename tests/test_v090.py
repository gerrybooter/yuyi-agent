"""工作记忆、默认唤起、归档和画像的边界。全部使用合成对话。"""
import pytest

from yuyi.app import create_app
from yuyi.holistic import WORKING_CHARS, WORKING_TURNS
from yuyi.models import HolisticReviewOutput
from yuyi.store import uid


@pytest.fixture
def space(tmp_path):
    svc = create_app(tmp_path).state.service
    store = svc.store
    wid = store.create_workspace("山海", "holistic")["id"]
    sids = [store.create_session(wid)["id"] for _ in range(2)]

    def turn(text, window=0, reply="知道了。"):
        mid, request = uid(), uid()
        at = store.now(wid)
        with store.connect() as db:
            db.executemany("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", [
                (mid, wid, sids[window], "user", text, at, request),
                (uid(), wid, sids[window], "assistant", reply, at, request),
            ])
        return {"message_id": mid, "quote": text}

    return svc, wid, turn


def review(svc, wid, **kwargs):
    engine = svc.holistic
    state, warnings, result = engine.apply_review_output(
        wid, engine.prepare_review_inputs(wid, svc.memory),
        HolisticReviewOutput(**kwargs), memory_engine=svc.memory,
    )
    assert result == "applied", warnings
    return state


def dialogue(svc, wid, query="接着说说。", mode="auto"):
    return svc.holistic.working_dialogue(
        wid, query, uid(), snapshot=svc.holistic.build_turn_snapshot(wid), history_mode=mode,
    )


def test_shared_dialogue_keeps_pairs_across_windows_and_review(space):
    svc, wid, turn = space
    for i in range(12):
        turn(f"第{i}道题", i % 2, f"第{i}个回答")
    before = dialogue(svc, wid)
    assert len(before) == WORKING_TURNS * 2
    assert [m["content"] for m in before[::2]] == [f"第{i}道题" for i in range(2, 12)]
    assert all(a["request_id"] == b["request_id"] for a, b in zip(before[::2], before[1::2]))
    review(svc, wid, unchanged=True)
    assert dialogue(svc, wid) == before
    assert not dialogue(svc, wid, "换个话题，去哪里吃饭？")
    assert not dialogue(svc, wid, "你好")
    assert not dialogue(svc, wid, mode="current_only")
    assert not dialogue(svc, wid, mode="no_past_mention")
    svc.memory.maintain(wid, 20 / 1440)
    assert 0 < len(dialogue(svc, wid)) < len(before)
    assert dialogue(svc, wid, "刚才讲过哪些题？") == before
    svc.memory.maintain(wid, 11 / 1440)
    assert not dialogue(svc, wid)
    assert svc.holistic.controlled_search(wid, svc.memory, ["第3道题"])


def test_char_budget_does_not_split_exchange_or_reinsert_pending_messages(space):
    svc, wid, turn = space
    turn("海边的沙堡", reply="沙" * (WORKING_CHARS - 8))
    turn("晚饭去哪里吃？", 1)
    recent = dialogue(svc, wid)
    assert len(recent) == 2
    state = svc.holistic.get_state(wid, memory_engine=svc.memory)
    result = svc.holistic.assemble_context(wid, "吃什么呢？", state, recent, {})
    assert "沙堡" not in result["context"]
    assert svc.holistic.has_older_history(wid, state, recent, svc.memory)[0]


def test_casual_memory_fades_without_losing_recall_or_boosting_strength(space):
    svc, wid, turn = space
    q = turn("昨天聊到熔岩巨蟹，我押螃蟹赢。")
    review(svc, wid, episodes=[dict(key="crab", importance=0.15, quotes=[q],
                                   content="一起猜虚构角色的胜负，用户押螃蟹。", topics=["熔岩巨蟹"])])
    engine = svc.holistic
    card, = svc.memory.list(wid)
    assert card["half_life_days"] == pytest.approx(4 / 24)
    svc.memory.maintain(wid, 45 / 1440)
    cards = engine.eligible_cards(wid, svc.memory, include_archived=False)
    state = engine.get_state(wid, memory_engine=svc.memory)
    assert "螃蟹" in state["recent_digest"]
    ordinary = engine.assemble_context(wid, "给我推荐一部电影。", state, [], {}, active_cards=cards)
    assert "螃蟹" not in ordinary["context"]
    assert any(row["reason"] == "weak_cue" for row in ordinary["recent_digest_dedup_skipped"])
    cued = engine.assemble_context(wid, "熔岩巨蟹那场呢？", state, [], {}, active_cards=cards)
    assert "螃蟹" in cued["context"]
    assert svc.memory.list(wid)[0]["strength_at"] == card["strength_at"]
    svc.memory.maintain(wid, 1)
    assert svc.memory.list(wid)[0]["status"] == "archived"
    assert engine.controlled_search(wid, svc.memory, ["熔岩巨蟹"])


def test_repeated_questions_do_not_become_a_preference_or_a_relationship(space):
    svc, wid, turn = space
    a = turn("云端骑士打得过巨蟹吗？")
    b = turn("那冰川巨人呢？", 1)
    c = turn("记得刚刚聊了什么吗？", 1)
    st = review(svc, wid, claims=[
        dict(section="user_model", text="用户喜欢比较虚构角色的战斗力。", quotes=[a, b]),
        dict(section="relationship_model", text="用户会抽查余忆的记忆。", quotes=[c]),
    ])
    assert not st["user_model"] and not st["relationship_model"]
    assert not st["pending_messages"]
    q = turn("我平时喜欢用虚构角色比战斗力。")
    st = review(svc, wid, claims=[dict(section="user_model", text="用户喜欢比较虚构角色。", quotes=[q])])
    assert "虚构角色" in st["user_model"]


def test_two_separate_experiences_can_support_an_impression(space):
    svc, wid, turn = space
    first = turn("今天给朋友家的小猫画了肖像。")
    review(svc, wid, episodes=[dict(key="cat", content="给朋友家的小猫画了肖像。", quotes=[first])])
    svc.memory.maintain(wid, 2)
    second = turn("周末给邻居家的小狗画了肖像。", 1)
    prepared = svc.holistic.prepare_review_inputs(wid, svc.memory)
    assert first["message_id"] not in {m["id"] for m in prepared["target_msgs"]}
    assert first["message_id"] in {q["message_id"] for q in prepared["prior"]["related_episode_quotes"]}
    state = review(svc, wid, claims=[
        dict(section="user_model", text="用户有时会给熟人画宠物。", quotes=[first, second]),
    ])
    assert "宠物" in state["user_model"]


def test_followup_recall_respects_topic_user_and_source_boundaries(space):
    svc, wid, turn = space
    first = turn("熔岩巨蟹厉害吗？", reply="我押骑士赢。")
    middle = turn("那冰川巨人呢？")
    last = turn("我还是觉得那个螃蟹赢。")
    turn("另外，我觉得这次面试好难。")
    turn("我觉得另一个窗口的内容不能混进来。", 1)
    search = svc.holistic.controlled_search
    params = dict(recall_context="刚才我是怎么说的？")
    hits = search(wid, svc.memory, ["熔岩巨蟹"], **params)
    assert [h["id"] for h in hits] == [first["message_id"], middle["message_id"], last["message_id"]]
    assert all(h["role"] == "user" for h in hits)
    assert len(search(wid, svc.memory, ["熔岩巨蟹"])) == 1
    assert len(search(wid, svc.memory, ["熔岩巨蟹"], exclude_message_ids={middle["message_id"]}, **params)) == 1
    assert len(search(wid, svc.memory, ["熔岩巨蟹"], char_budget=70, **params)) == 1


def test_related_past_quote_cannot_seed_another_episode(space):
    svc, wid, turn = space
    first = turn("周末给朋友家的猫画了水彩肖像。")
    review(svc, wid, episodes=[dict(key="cat", content="画了猫的水彩肖像。", quotes=[first])])
    svc.memory.maintain(wid, 2)
    turn("今天给邻居家的狗画了水彩肖像。")
    engine = svc.holistic
    prepared = engine.prepare_review_inputs(wid, svc.memory)
    assert prepared["prior"]["related_episode_quotes"]
    _, _, result = engine.apply_review_output(
        wid, prepared,
        HolisticReviewOutput(episodes=[dict(key="fake", content="再次画了猫。", quotes=[first])]),
        memory_engine=svc.memory,
    )
    assert result == "rejected"
    assert [c["memory_key"] for c in svc.memory.list(wid)] == ["cat"]
    engine.exclude_evidence(wid, first["message_id"])
    rebuilt = engine.prepare_review_inputs(wid, svc.memory)
    assert not rebuilt["prior"].get("related_episode_quotes")


@pytest.mark.parametrize("boundary", ["switch", "other_chat", "late"])
def test_neighbor_search_stops_at_boundaries(space, boundary):
    svc, wid, turn = space
    first = turn("熔岩巨蟹的对手是谁？")
    if boundary == "late":
        svc.memory.maintain(wid, 7 / 1440)
    turn("换个话题，下午去爬山。" if boundary == "switch" else "我觉得还是蓝色好。",
         window=int(boundary == "other_chat"))
    hits = svc.holistic.controlled_search(wid, svc.memory, ["熔岩巨蟹"], recall_context="刚才说啥了？")
    assert [h["id"] for h in hits] == [first["message_id"]]
