"""v0.7.2 第一批回归测试：撤回意图辨析、命名目标优先、冲突不猜删与失败重试幂等（0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from yuyi.config import Settings
from yuyi.models import Candidate, ChatInput
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid

X_TEXT = "上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。"
Y_TEXT = "最近我在自学尤克里里，昨天终于学会了第一首歌。"


def _make_mock_transport(captured: list[dict], *, fail_reply_once: list[bool] | None = None):
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        sys_prompt = str(msgs[0].get("content") or "") if msgs else ""
        is_extract = "open_loops" in sys_prompt and "memories" in sys_prompt
        is_stance = "stances" in sys_prompt and "余忆本轮回复" in sys_prompt
        is_review = "unchanged" in sys_prompt and "retract_claim_ids" in sys_prompt
        stage = "extract" if is_extract else ("stance" if is_stance else ("review" if is_review else "reply"))
        captured.append({"stage": stage, "body": body})

        if is_extract:
            payload = {"memories": [], "open_loops": []}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})
        if is_stance:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"stances": []})}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        if is_review:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"unchanged": True})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}})
        if fail_reply_once and fail_reply_once[0]:
            fail_reply_once[0] = False
            return httpx.Response(500, json={"error": {"message": "injected upstream 500"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "好的，明白了。"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})

    return httpx.MockTransport(_handler)


def _cfg(settings: Settings, mode: str, provider_kind: str = "api") -> dict:
    return {
        **settings.snapshot(),
        "provider": provider_kind,
        "base_url": "https://mock.local/v1",
        "model": "mock-model",
        "api_key": "mock-key",
        "embedding_model": "",
        "holistic_write_mode": mode,
        "sync_holistic_review": True,
    }


def _seed_xy(svc: ChatService, wid: str, sid: str, cfg: dict) -> tuple[str, str]:
    svc.chat(wid, sid, ChatInput(content=X_TEXT, request_id=uid()), config_override=cfg)
    svc.chat(wid, sid, ChatInput(content=Y_TEXT, request_id=uid()), config_override=cfg)
    users = svc.store.rows("SELECT id, content FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))
    x_id, y_id = users[0]["id"], users[1]["id"]
    if not any("青石码头" in c["content"] for c in svc.memory.list(wid)):
        svc.memory.ingest(
            wid, x_id,
            [Candidate(kind="episode", key="ep:dock", content="上次在青石码头迷路差点误了末班船", evidence_quote="青石码头迷路差点误了末班船")],
            auto_confirm=True,
        )
    if not any("尤克里里" in c["content"] for c in svc.memory.list(wid)):
        svc.memory.ingest(
            wid, y_id,
            [Candidate(kind="episode", key="ep:ukulele", content="最近在自学尤克里里并学会第一首歌", evidence_quote="自学尤克里里，昨天终于学会了第一首歌")],
            auto_confirm=True,
        )
    return x_id, y_id


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize(
    "utterance",
    [
        "请不要把刚才那段经历删掉。",
        "别把刚才那段经历删掉，我还留着呢。",
        "不用撤回青石码头那段经历。",
        "朋友刚才跟我说“把那段经历删掉”。",
        "如果以后我想把刚才那段经历删掉怎么办？",
        "怎么把刚才那段经历删掉？",
        "可以把青石码头那段经历排除吗？",
        "我忘了那件事发生在哪儿了，你还记得吗？",
    ],
)
def test_v072_b1_negated_quoted_hypothetical_question_never_withdraws(tmp_path: Path, mode: str, utterance: str):
    """否定、引用别人说法、假设句、询问如何撤回与回忆提问一律 0 排除、0 撤卡。"""
    store = Store(tmp_path / f"safe_{mode}.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    prov = Provider(settings, store, transport=_make_mock_transport(captured))
    svc = ChatService(store, prov, settings)
    wid = store.create_workspace("safe", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode, "api")

    svc.chat(wid, sid, ChatInput(content=X_TEXT, request_id=uid()), config_override=cfg)
    u1 = store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))["id"]
    if not any("青石码头" in c["content"] for c in svc.memory.list(wid)):
        svc.memory.ingest(
            wid, u1,
            [Candidate(kind="episode", key="ep:dock", content="上次在青石码头迷路差点误了末班船", evidence_quote="青石码头迷路差点误了末班船")],
            auto_confirm=True,
        )

    svc.chat(wid, sid, ChatInput(content=utterance, request_id=uid()), config_override=cfg)
    assert svc.holistic.excluded_message_ids_with_paired(wid) == set(), f"{utterance!r} ({mode}) 不应排除任何消息"
    dock_cards = [c for c in svc.memory.list(wid) if "青石码头" in c["content"]]
    assert dock_cards and all(c["status"] == "active" for c in dock_cards)


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize("via_replay", [False, True])
def test_v072_b1_named_target_overrides_backref_excludes_only_x_keeps_y(tmp_path: Path, mode: str, via_replay: bool):
    """X → Y → “别再用青石码头那段经历。” 必须只排除 X 及配对回复，保留 Y，且覆盖 chat、replay、跨窗、重启与重整理。"""
    db_path = tmp_path / f"named_{mode}_{via_replay}.sqlite3"
    store = Store(db_path)
    settings = Settings(tmp_path)
    captured: list[dict] = []
    prov = Provider(settings, store, transport=_make_mock_transport(captured))
    svc = ChatService(store, prov, settings)
    wid = store.create_workspace("named", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode, "api")

    x_id, y_id = _seed_xy(svc, wid, sid, cfg)
    all_before = store.rows("SELECT id, role, request_id FROM messages WHERE workspace_id=? ORDER BY rowid ASC", (wid,))
    x_req = next(m["request_id"] for m in all_before if m["id"] == x_id)
    x_pair = {m["id"] for m in all_before if m["request_id"] == x_req}
    y_req = next(m["request_id"] for m in all_before if m["id"] == y_id)
    y_pair = {m["id"] for m in all_before if m["request_id"] == y_req}

    captured.clear()
    cmd = "别再用青石码头那段经历。"
    if via_replay:
        svc.replay_fixed_turn(wid, sid, cmd, "好的，已不再使用那段经历。", request_id=uid(), config_override=cfg)
    else:
        svc.chat(wid, sid, ChatInput(content=cmd, request_id=uid()), config_override=cfg)

    excl = svc.holistic.excluded_message_ids_with_paired(wid)
    assert x_pair.issubset(excl), f"X 及配对回复应被排除，实际 excl={excl}"
    assert y_pair.isdisjoint(excl), f"Y 不得被误排除，实际 excl={excl}"

    # 当轮所有模拟 HTTP 请求中不得携带完整 X 原句（当前指令仅提地名不算泄露）
    for req in captured:
        blob = json.dumps(req["body"], ensure_ascii=False)
        assert "迷路差点误了末班船" not in blob, f"当轮 {req['stage']} 泄露了 X 原句"

    # Y 卡片保持 active 且可查，X 卡片已撤回且不可查
    cards = svc.memory.list(wid)
    assert any("尤克里里" in c["content"] and c["status"] == "active" for c in cards)
    assert all(c["status"] != "active" for c in cards if "青石码头" in c["content"])
    assert svc.holistic.controlled_search(wid, svc.memory, ["末班船", "青石码头"]) == []
    assert any("尤克里里" in h["content"] for h in svc.holistic.controlled_search(wid, svc.memory, ["尤克里里"]))

    # 跨窗 + 重启 + 重新整理后结果不变
    store2 = Store(db_path)
    prov2 = Provider(settings, store2, transport=_make_mock_transport(captured))
    svc2 = ChatService(store2, prov2, settings)
    svc2.holistic.review_with_outcome(wid, uid(), prov2, svc2.memory, cfg, reason="manual_rebuild")
    sid2 = store2.create_session(wid, "新窗")["id"]
    captured.clear()
    svc2.chat(wid, sid2, ChatInput(content="我最近在学什么乐器来着？", request_id=uid()), config_override=cfg)
    assert svc2.holistic.excluded_message_ids_with_paired(wid) == excl
    assert svc2.holistic.controlled_search(wid, svc2.memory, ["末班船"]) == []
    assert any("尤克里里" in h["content"] for h in svc2.holistic.controlled_search(wid, svc2.memory, ["尤克里里"]))
    for req in captured:
        assert "迷路差点误了末班船" not in json.dumps(req["body"], ensure_ascii=False)


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
def test_v072_b1_unmatched_ambiguous_conflicting_targets_never_guess_delete(tmp_path: Path, mode: str):
    """名称匹配不到、命中多条、或与回指冲突时一律不猜删，当轮避免使用可疑材料且不声称已完成撤回。"""
    # 1) 名称匹配不到：不能退回删 Y
    store1 = Store(tmp_path / f"unmatched_{mode}.sqlite3")
    settings1 = Settings(tmp_path)
    cap1: list[dict] = []
    svc1 = ChatService(store1, Provider(settings1, store1, transport=_make_mock_transport(cap1)), settings1)
    wid1 = store1.create_workspace("u1", "holistic")["id"]
    sid1 = store1.create_session(wid1, "对话")["id"]
    cfg1 = _cfg(settings1, mode, "api")
    _seed_xy(svc1, wid1, sid1, cfg1)
    res1 = svc1.chat(wid1, sid1, ChatInput(content="别再用海边露营那段经历。", request_id=uid()), config_override=cfg1)
    assert svc1.holistic.excluded_message_ids_with_paired(wid1) == set()
    assert res1["debug"]["holistic"]["local_withdrawal_executed"] is False
    assert res1["debug"]["holistic"]["withdrawal_resolution"] == "not_found"

    # 2) 命中多条：不能猜删其中任何一条，且当轮避免把可疑候选带入回复上下文
    store2 = Store(tmp_path / f"ambig_{mode}.sqlite3")
    settings2 = Settings(tmp_path)
    cap2: list[dict] = []
    svc2 = ChatService(store2, Provider(settings2, store2, transport=_make_mock_transport(cap2)), settings2)
    wid2 = store2.create_workspace("u2", "holistic")["id"]
    sid2 = store2.create_session(wid2, "对话")["id"]
    cfg2 = _cfg(settings2, mode, "api")
    svc2.chat(wid2, sid2, ChatInput(content=X_TEXT, request_id=uid()), config_override=cfg2)
    svc2.chat(wid2, sid2, ChatInput(content="后来又去青石码头看了一场特别美的日落。", request_id=uid()), config_override=cfg2)
    cap2.clear()
    res2 = svc2.chat(wid2, sid2, ChatInput(content="别再用青石码头那段经历。", request_id=uid()), config_override=cfg2)
    assert svc2.holistic.excluded_message_ids_with_paired(wid2) == set()
    assert res2["debug"]["holistic"]["local_withdrawal_executed"] is False
    assert res2["debug"]["holistic"]["withdrawal_resolution"] == "ambiguous"
    for req in cap2:
        if req["stage"] == "reply":
            blob = json.dumps(req["body"], ensure_ascii=False)
            assert "迷路差点误了末班船" not in blob
            assert "看了一场特别美的日落" not in blob

    # 3) 名称与近指冲突（X=青石码头，Y=尤克里里，说“把青石码头刚才那条记录删掉”）：不猜删
    store3 = Store(tmp_path / f"conflict_{mode}.sqlite3")
    settings3 = Settings(tmp_path)
    cap3: list[dict] = []
    svc3 = ChatService(store3, Provider(settings3, store3, transport=_make_mock_transport(cap3)), settings3)
    wid3 = store3.create_workspace("u3", "holistic")["id"]
    sid3 = store3.create_session(wid3, "对话")["id"]
    cfg3 = _cfg(settings3, mode, "api")
    _seed_xy(svc3, wid3, sid3, cfg3)
    cap3.clear()
    res3 = svc3.chat(wid3, sid3, ChatInput(content="把青石码头刚才那条记录删掉。", request_id=uid()), config_override=cfg3)
    assert svc3.holistic.excluded_message_ids_with_paired(wid3) == set()
    assert res3["debug"]["holistic"]["local_withdrawal_executed"] is False
    assert res3["debug"]["holistic"]["withdrawal_resolution"] == "conflict"


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
def test_v072_b1_failed_retry_resend_regen_and_restart_only_exclude_y_once(tmp_path: Path, mode: str):
    """X → Y → “请把刚才那段经历删掉。” 遇 HTTP 500 后 retry_turn、同请求重发、完成重生成、重启重试都只能排除 Y 一次，绝不连删 X。"""
    db_path = tmp_path / f"retry_{mode}.sqlite3"
    store = Store(db_path)
    settings = Settings(tmp_path)
    captured: list[dict] = []
    fail_flag = [False]
    prov = Provider(settings, store, transport=_make_mock_transport(captured, fail_reply_once=fail_flag))
    svc = ChatService(store, prov, settings)
    wid = store.create_workspace("retry_wd", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode, "api")

    x_id, y_id = _seed_xy(svc, wid, sid, cfg)
    all_before = store.rows("SELECT id, role, request_id FROM messages WHERE workspace_id=? ORDER BY rowid ASC", (wid,))
    x_req = next(m["request_id"] for m in all_before if m["id"] == x_id)
    x_pair = {m["id"] for m in all_before if m["request_id"] == x_req}
    y_req = next(m["request_id"] for m in all_before if m["id"] == y_id)
    y_pair = {m["id"] for m in all_before if m["request_id"] == y_req}

    # 1) 首次发送撤回指令，当轮回复返回 HTTP 500
    fail_flag[0] = True
    req_id_1 = uid()
    with pytest.raises(Exception):
        svc.chat(wid, sid, ChatInput(content="请把刚才那段经历删掉。", request_id=req_id_1), config_override=cfg)

    excl_after_fail = svc.holistic.excluded_message_ids_with_paired(wid)
    assert y_pair.issubset(excl_after_fail)
    assert x_pair.isdisjoint(excl_after_fail)

    latest_turn = store.one("SELECT id FROM turns WHERE workspace_id=? AND session_id=? ORDER BY rowid DESC LIMIT 1", (wid, sid))
    turn_id = latest_turn["id"]

    # 2) 按原 turn_id 执行 retry_turn（会更换 request_id）：绝不可再次解析剩余历史把 X 删掉！
    captured.clear()
    res_retry = svc.retry_turn(wid, sid, turn_id, config_override=cfg)
    assert res_retry["turn_id"] == turn_id
    excl_after_retry = svc.holistic.excluded_message_ids_with_paired(wid)
    assert excl_after_retry == excl_after_fail
    assert x_pair.isdisjoint(excl_after_retry)
    for req in captured:
        assert "学会了第一首歌" not in json.dumps(req["body"], ensure_ascii=False)

    # 3) 对已完成轮次再次 retry_turn（重新生成）：仍只排除 Y
    res_regen = svc.retry_turn(wid, sid, turn_id, config_override=cfg)
    assert res_regen["turn_id"] == turn_id
    assert svc.holistic.excluded_message_ids_with_paired(wid) == excl_after_fail

    # 4) 模拟重启后再对同一 turn_id 重新生成：仍只排除 Y，X 卡片与检索完好
    store2 = Store(db_path)
    prov2 = Provider(settings, store2, transport=_make_mock_transport(captured))
    svc2 = ChatService(store2, prov2, settings)
    svc2.retry_turn(wid, sid, turn_id, config_override=cfg)
    assert svc2.holistic.excluded_message_ids_with_paired(wid) == excl_after_fail
    assert any("青石码头" in c["content"] and c["status"] == "active" for c in svc2.memory.list(wid))
    assert any("青石码头" in h["content"] for h in svc2.holistic.controlled_search(wid, svc2.memory, ["青石码头", "末班船"]))
    assert svc2.holistic.controlled_search(wid, svc2.memory, ["尤克里里"]) == []

    # 5) 同 request_id 失败后重发也只能生效一次（新开一轮另测）
    sid2 = store2.create_session(wid, "同窗重发")["id"]
    z1 = "上周去城西书店买了一本旧诗集。"
    z2 = "昨晚在阳台看到一颗很亮的流星。"
    svc2.chat(wid, sid2, ChatInput(content=z1, request_id=uid()), config_override=cfg)
    svc2.chat(wid, sid2, ChatInput(content=z2, request_id=uid()), config_override=cfg)
    fail_flag2 = [True]
    svc2.provider = Provider(settings, store2, transport=_make_mock_transport(captured, fail_reply_once=fail_flag2))
    same_req = uid()
    with pytest.raises(Exception):
        svc2.chat(wid, sid2, ChatInput(content="请把刚才那段经历删掉。", request_id=same_req), config_override=cfg)
    excl_mid = svc2.holistic.excluded_message_ids_with_paired(wid)
    svc2.chat(wid, sid2, ChatInput(content="请把刚才那段经历删掉。", request_id=same_req), config_override=cfg)
    assert svc2.holistic.excluded_message_ids_with_paired(wid) == excl_mid
    assert any("旧诗集" in h["content"] for h in svc2.holistic.controlled_search(wid, svc2.memory, ["旧诗集"]))
