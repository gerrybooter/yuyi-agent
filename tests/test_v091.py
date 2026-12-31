"""Regression probes for short sessions, turn controls and direct self-reports."""
import json

import httpx
import pytest

from yuyi.app import create_app
from yuyi.models import ChatInput, HolisticReviewOutput
from yuyi.store import uid


@pytest.fixture
def chat(tmp_path):
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": "收到。"}}]})

    svc = create_app(tmp_path, httpx.MockTransport(respond)).state.service
    store = svc.store
    wid = store.create_workspace("跨窗", "holistic")["id"]
    windows = [store.create_session(wid)["id"] for _ in range(2)]

    def add(text, answer="收到。", window=0):
        req, mid = uid(), uid()
        at = store.now(wid)
        with store.connect() as db:
            db.executemany("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", [
                (mid, wid, windows[window], "user", text, at, req),
                (uid(), wid, windows[window], "assistant", answer, at, req),
            ])
        return mid

    def ask(text, mode="auto", window=0):
        calls.clear()
        cfg = dict(svc.settings.snapshot(), provider="api", model="mock", api_key="test",
                   base_url="https://model.example/v1", embedding_model="", persona_mode="v2_banter",
                   proactive_enabled=False, digital_life_enabled=False)
        result = svc.chat(wid, windows[window], ChatInput(content=text, request_id=uid(), history_mode=mode),
                          config_override=cfg)
        return result["debug"], calls[0]

    return svc, wid, add, ask


@pytest.mark.parametrize("window", [0, 1])
def test_return_to_unreviewed_edit_after_break(chat, window):
    svc, wid, add, ask = chat
    add("我的段落标题是桥下的猫。", "保留这个标题。")
    add("那开头呢？", "把第一段挪到最后。")
    add("第二段呢？", "删掉第二段的第一句。")
    svc.memory.maintain(wid, 35 / 1440)
    d, body = ask("按你刚才说的改完了，你看看。", window=window)
    assert len(body["messages"][1:-1]) == 6
    assert "删掉第二段" in body["messages"][-2]["content"]
    assert d["holistic"]["working_memory"]["turns"] == 3


@pytest.mark.parametrize("window", [0, 1])
def test_single_pending_application_before_review(chat, window):
    svc, wid, add, ask = chat
    add("刚交了青岚申请好紧张。")
    svc.memory.maintain(wid, 4 / 24)
    d, body = ask("等消息等得好烦。", window=window)
    assert any("青岚" in item["content"] for item in body["messages"][1:-1])
    assert "240 分钟" in body["messages"][0]["content"]
    assert d["holistic"]["working_memory"]["route"] == "pending_wait"
    assert not d["holistic"]["recent_digest_event_ids"]
    assert not svc.memory.list(wid)


@pytest.mark.parametrize("case", ["unrelated", "ambiguous", "old", "resolved", "excluded", "other_person"])
def test_waiting_does_not_pick_the_wrong_application(chat, case):
    svc, wid, add, ask = chat
    mid = add("我室友刚交了青岚申请。" if case == "other_person" else "我刚提交了青岚申请。")
    if case == "ambiguous":
        add("我也提交了青川申请。", window=1)
    if case == "resolved":
        add("青岚已经通过了！")
    if case == "excluded":
        svc.holistic.exclude_evidence(wid, mid)
    svc.memory.maintain(wid, 1 if case == "old" else 4 / 24)
    _, body = ask("晚饭吃什么？" if case == "unrelated" else "等消息等得好烦。")
    assert not body["messages"][1:-1]


@pytest.mark.parametrize("mode, expected", [("no_past_mention", 2), ("current_only", 0)])
def test_control_keeps_only_local_immediate_task_or_nothing(chat, mode, expected):
    svc, wid, add, ask = chat
    add("我有个过去的秘密。")
    svc.memory.maintain(wid, 6 / 1440)
    add("隔壁窗的另一个秘密。", window=1)
    add("标题是《海风吹到旧码头》。", "可以再精简。")
    d, body = ask("把这个标题改短一点。", mode)
    assert len(body["messages"][1:-1]) == expected
    assert not body.get("tools") and not d["holistic"]["lookup"]["hits"]
    full = str(body["messages"])
    assert "秘密" not in full and ("旧码头" in full) == bool(expected)


@pytest.mark.parametrize("source, claim, keep", [
    ("我每周都会自己手冲咖啡。", "用户习惯每周自己手冲咖啡。", True),
    ("我准备明年去日本读研。", "用户倾向明年赴日读研。", True),
    ("今天试了一次手冲咖啡。", "用户习惯每周手冲咖啡。", False),
    ("我朋友喜欢手冲咖啡。", "用户喜欢手冲咖啡。", False),
    ("我喜欢看书。今天试了一次手冲咖啡。", "用户习惯每周手冲咖啡。", False),
    ("我每周都会自己手冲咖啡。", "用户喜欢玩桌游。", False),
    ("我喜欢看书。今天试了一次手冲咖啡。", "用户喜欢手冲咖啡。", False),
    ("我准备明年去日本读研。", "用户喜欢日本文化。", False),
    ("以后讨论问题请直接先说结论，再给依据。", "偏好先说结论再给依据", True),
    ("我平时喜欢手冲咖啡。", "用户喜欢手冲咖啡。", True),
])
def test_review_ties_the_impression_to_the_actual_self_report(chat, source, claim, keep):
    svc, wid, add, _ = chat
    mid = add(source)
    engine = svc.holistic
    state, _, result = engine.apply_review_output(
        wid, engine.prepare_review_inputs(wid, svc.memory),
        HolisticReviewOutput(claims=[dict(section="user_model", text=claim,
                                         quotes=[dict(message_id=mid, quote=source)])]),
        memory_engine=svc.memory,
    )
    assert result == "applied"
    assert (claim in state["user_model"]) is keep

@pytest.mark.parametrize("case", ["late", "switch", "different_subject", "withdrawn", "no_past"])
def test_resumption_guards(chat, case):
    svc, wid, add, ask = chat
    mid = add("帮我写一个题目。", "海风与帆。")
    if case == "withdrawn":
        svc.holistic.exclude_evidence(wid, mid)
    svc.memory.maintain(wid, (130 if case == "late" else 35) / 1440)
    query = {"switch": "换个话题，按你刚才建议的方式吃饭？", "different_subject": "晚饭有什么推荐？"}
    _, body = ask(query.get(case, "按你刚才说的改好了。"), "no_past_mention" if case == "no_past" else "auto")
    assert not body["messages"][1:-1]


def test_local_control_skips_interleaved_window_and_limits_to_two_turns(chat):
    _, _, add, ask = chat
    for label in ("甲", "乙", "丙"):
        add("方案" + label)
    add("隔壁窗的秘密", window=1)
    d, body = ask("把最后两个再比较一下。", "no_past_mention")
    assert [m["content"] for m in body["messages"][1:-1:2]] == ["方案乙", "方案丙"]
    assert d["holistic"]["working_memory"]["route"] == "local_task"
    assert not body.get("tools")
