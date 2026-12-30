"""v0.7.2 第二批回归测试：部分复盘失败/空 unchanged:false 拒收、重试无重复强化、建库失败隔离与盲评资格核验（0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import scripts.compare_v070 as cmp070
from scripts.compare_holistic import SharedCappedProvider
from yuyi.config import Settings
from yuyi.holistic import HolisticEngine, MAX_REVIEW_RETRIES
from yuyi.memory import MemoryEngine
from yuyi.models import HolisticEpisodeProposal, HolisticQuoteRef, HolisticReviewOutput
from yuyi.provider import Provider
from yuyi.store import Store, uid, utcnow


def _seed_two_pairs(store: Store, wid: str) -> tuple[str, str, str, str]:
    sid = store.create_session(wid, "两对问答")["id"]
    u1, a1, r1 = uid(), uid(), uid()
    u2, a2, r2 = uid(), uid(), uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u1, wid, sid, "user", "周末我去植物园看了郁金香。", utcnow(), r1))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a1, wid, sid, "assistant", "郁金香开得正好。", utcnow(), r1))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u2, wid, sid, "user", "晚上在家里煮了一锅玉米排骨汤。", utcnow(), r2))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a2, wid, sid, "assistant", "热汤喝着真舒服。", utcnow(), r2))
    return u1, a1, u2, a2


def test_v072_b2_partial_episode_failure_rejects_whole_batch_and_retries_cleanly(tmp_path: Path):
    """两对问答一好一坏（第二条 message_ids 含假 ID）时整批拒收不跳段，重试成功无重复强化，连续失败达上限停顿并支持人工恢复。"""
    store = Store(tmp_path / "partial.sqlite3")
    holistic = HolisticEngine(store)
    mem = MemoryEngine(store)
    wid = store.create_workspace("partial", "holistic")["id"]
    u1, a1, u2, a2 = _seed_two_pairs(store, wid)

    # 再加一条已被用户明确排除的消息，验证复盘拒收和重试都不会令其复活
    sid_ex = store.create_session(wid, "排除消息")["id"]
    u_ex = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_ex, wid, sid_ex, "user", "这条敏感旧事请排除。", utcnow(), uid()))
    holistic.exclude_evidence(wid, u_ex)

    bad_partial = HolisticReviewOutput(
        unchanged=False,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:tulip",
                content="周末去植物园看了郁金香",
                message_ids=[u1, a1],
                quotes=[HolisticQuoteRef(message_id=u1, quote="周末我去植物园看了郁金香")],
            ),
            HolisticEpisodeProposal(
                key="ep:soup",
                content="晚上在家煮了玉米排骨汤",
                message_ids=[u2, "fake_nonexistent_id"],
                quotes=[HolisticQuoteRef(message_id=u2, quote="晚上在家里煮了一锅玉米排骨汤")],
            ),
        ],
    )

    prep = holistic.prepare_review_inputs(wid, mem)
    state, warnings, outcome = holistic.apply_review_output(wid, prep, bad_partial, memory_engine=mem, reason="manual")
    assert outcome == "rejected", f"存在非法片段时不得 applied 跳过第二对问答，实际 outcome={outcome}"
    assert state["pending_messages"] == 4
    assert len(mem.list(wid)) == 0
    assert u_ex in holistic.excluded_message_ids_with_paired(wid)

    # 连续失败达到重试上限后自动停顿，不死循环也不静默前进
    for _ in range(MAX_REVIEW_RETRIES - 1):
        prep_i = holistic.prepare_review_inputs(wid, mem)
        state, _, out_i = holistic.apply_review_output(wid, prep_i, bad_partial, memory_engine=mem, reason="auto")
        assert out_i == "rejected"
    assert state["review_retry_count"] == MAX_REVIEW_RETRIES
    should_run, reason = holistic.should_review(wid, "普通聊天")
    assert should_run is False and reason == "retry_limit_reached"
    assert state["pending_messages"] == 4

    # 人工恢复（合法输出）：两张卡一次写入、无重复强化、游标清零、排除消息仍不可用
    good_output = HolisticReviewOutput(
        unchanged=False,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:tulip",
                content="周末去植物园看了郁金香",
                message_ids=[u1, a1],
                quotes=[HolisticQuoteRef(message_id=u1, quote="周末我去植物园看了郁金香")],
            ),
            HolisticEpisodeProposal(
                key="ep:soup",
                content="晚上在家煮了玉米排骨汤",
                message_ids=[u2, a2],
                quotes=[HolisticQuoteRef(message_id=u2, quote="晚上在家里煮了一锅玉米排骨汤")],
            ),
        ],
    )
    prep_ok = holistic.prepare_review_inputs(wid, mem)
    state_ok, _, out_ok = holistic.apply_review_output(wid, prep_ok, good_output, memory_engine=mem, reason="manual")
    assert out_ok == "applied"
    assert state_ok["pending_messages"] == 0
    assert state_ok["review_retry_count"] == 0
    cards = mem.list(wid)
    assert len(cards) == 2
    for c in cards:
        srcs = store.rows("SELECT independent FROM memory_sources WHERE memory_id=?", (c["id"],))
        assert sum(1 for s in srcs if s["independent"]) == 1
    assert u_ex in holistic.excluded_message_ids_with_paired(wid)
    assert holistic.controlled_search(wid, mem, ["敏感旧事"]) == []


@pytest.mark.parametrize(
    "raw_payload,expected_outcome",
    [
        ({"unchanged": False}, "rejected"),
        ({"unchanged": False, "claims": [], "episodes": []}, "rejected"),
        ({"unchanged": False, "pending_tail_message_ids": []}, "rejected"),
        ({"unchanged": False, "claims": [], "episodes": [], "pending_tail_message_ids": []}, "rejected"),
        ({"unchanged": True}, "applied"),
    ],
)
def test_v072_b2_empty_non_unchanged_json_rejected_while_unchanged_true_allowed(
    tmp_path: Path, raw_payload: dict, expected_outcome: str,
):
    """unchanged=false 搭配空数组/空字段必须拒收并保留待处理消息；合法 unchanged=true 才允许清零。"""
    store = Store(tmp_path / "empty_nu.sqlite3")
    settings = Settings(tmp_path)
    holistic = HolisticEngine(store)
    mem = MemoryEngine(store)
    wid = store.create_workspace("empty_nu", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid, sid, "user", "今天下班路上买了一束向日葵。", utcnow(), "req1"))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid, sid, "assistant", "向日葵摆在桌上特别亮堂。", utcnow(), "req1"))

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(raw_payload, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        })

    prov = Provider(settings, store, transport=httpx.MockTransport(_handler))
    cfg = {
        **settings.snapshot(),
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "model": "mock-model",
        "api_key": "mock-key",
        "json_mode": True,
    }
    state, _, outcome = holistic.review_with_outcome(wid, uid(), prov, mem, cfg, reason="history_end")
    assert outcome == expected_outcome
    if expected_outcome == "rejected":
        assert state["pending_messages"] == 2
    else:
        assert state["pending_messages"] == 0


def test_v072_b2_compare_build_review_rejection_marks_failed_and_blocks_blind_pairs(tmp_path: Path):
    """S_A 复盘持续返回 {"unchanged":false} 被拒收时，建库必须标 failed、剔出有效盲评配对、保留失败分母且 stop_reason 不为 completed。"""
    def _chat_json(content: str):
        return {
            "id": "mock-c",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 12},
        }

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "MEMORY.md" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({
                    "memory_md": "# Memory Index\n- [2026-01-01] `bg.md`: 三国杀",
                    "topic_updates": [{"slug": "bg", "action": "write", "content": "顺手牵羊"}],
                }, ensure_ascii=False)))
            # S_A 的 holistic_review 一律返回非法空变化 {"unchanged": false}
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": False})))
        return httpx.Response(200, json=_chat_json("好的，我知道了。"))

    transport = httpx.MockTransport(_handler)

    def _factory(settings, store, journal, budget):
        p = SharedCappedProvider(settings, store, journal, budget)
        p.transport = transport
        return p

    cfg = {
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "api_key": "sk-MOCK-KEY-1234",
        "model": "mock-model",
        "temperature": 0.37,
        "reasoning_effort": "low",
        "json_mode": True,
        "embedding_model": "",
        "embedding_base_url": "",
        "embedding_api_key": "",
        "digital_life_enabled": False,
        "persona_mode": "v2_banter",
    }
    out_dir = tmp_path / "build_reject"
    report = cmp070.run_comparison(
        arms=["M", "S_A"],
        theme_ids=["boardgame"],
        live=True,
        max_calls=80,
        seed=42,
        out_dir=out_dir,
        provider_factory=_factory,
        config_override=cfg,
    )
    sa_rows = [r for r in report["results"] if r["arm"] == "S_A"]
    assert len(sa_rows) == 2
    assert all(r["build_status"] == "failed" for r in sa_rows)
    assert all(r["build_eligible_for_comparison"] is False for r in sa_rows)
    sa_exec = report["summary_by_arm"]["S_A"]["call_execution"]
    assert "holistic_review" in sa_exec["failure_stages"]
    assert sa_exec["completed_probes"] == 0
    assert sa_exec["unrun_probes"] == 12
    assert report["stop_reason"] != "completed"
    assert report["reconciliation"]["matched"] is True

    # 盲评导出不得静默把建库失败的 S_A 混入有效配对，并显式记录跳过分母与原因
    exported = cmp070.export_blind_review_from_report(
        out_dir / "report.json",
        pairs=[("M", "S_A")],
        seed=42,
        out_dir=tmp_path / "blind_check",
    )
    assert exported[0]["pair_count"] == 0
    key_data = json.loads(Path(exported[0]["blind_key_json"]).read_text(encoding="utf-8"))
    assert key_data["pair_count"] == 0
    assert len(key_data["skipped_ineligible_pairs"]) == 2
    assert all("build_failed" in item["reason"] or "ineligible" in item["reason"] for item in key_data["skipped_ineligible_pairs"])

    # 篡改 report.json 里的 fixture_sha256 时，离线盲评导出必须拒绝（防止历史预览与报告不符）
    tampered = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    tampered["fixture_sha256"] = "0" * 64
    tampered_path = tmp_path / "tampered_report.json"
    tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="样本|fixture|摘要"):
        cmp070.export_blind_review_from_report(tampered_path, pairs=[("M", "S_A")], seed=42, out_dir=tmp_path / "blind_bad")


def test_v072_b2_direct_empty_non_unchanged_with_prior_claims_and_demo_all_excluded(tmp_path: Path):
    """已有既有认识时直接传空 unchanged=False 仍须拒收；全部原话排除后 demo 复盘返回 unchanged=True 并正常清脏。"""
    from yuyi.holistic import demo_review_holistic

    store = Store(tmp_path / "empty_direct.sqlite3")
    holistic = HolisticEngine(store)
    mem = MemoryEngine(store)
    wid = store.create_workspace("empty_direct", "holistic")["id"]
    u1, a1, u2, a2 = _seed_two_pairs(store, wid)

    # 先写入一条合法既有认识
    prep1 = holistic.prepare_review_inputs(wid, mem)
    st1, _, out1 = holistic.apply_review_output(
        wid,
        prep1,
        HolisticReviewOutput(
            unchanged=False,
            claims=[{
                "op": "add",
                "section": "user_model",
                "text": "周末去植物园看过郁金香。",
                "quotes": [{"message_id": u1, "quote": "周末我去植物园看了郁金香"}],
            }],
        ),
        memory_engine=mem,
    )
    assert out1 == "applied" and st1["user_model"]

    # 新增一条消息后，直接对引擎传入 unchanged=False 空负载：即使 prior 有既有认识也不得被被动 kept 放行
    sid_extra = store.create_session(wid, "新增")["id"]
    u3 = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u3, wid, sid_extra, "user", "今晚风很大。", utcnow(), uid()))
    prep2 = holistic.prepare_review_inputs(wid, mem)
    st2, _, out2 = holistic.apply_review_output(
        wid, prep2, HolisticReviewOutput(unchanged=False, claims=[], episodes=[]), memory_engine=mem,
    )
    assert out2 == "rejected"
    assert st2["pending_messages"] == 1

    # 无有效用户消息时，demo_review_holistic 返回 unchanged=True；排除旧原话后复盘可正常清脏且不复活排除消息
    demo_out = demo_review_holistic({}, [], [])
    assert demo_out.unchanged is True
    for mid in (u1, u2):
        holistic.exclude_evidence(wid, mid)
    prov_demo = Provider(Settings(tmp_path), store)
    st3, _, out3 = holistic.review_with_outcome(wid, uid(), prov_demo, mem, {"provider": "demo"}, reason="manual")
    assert out3 == "applied" and not st3["dirty"]
    assert "郁金香" not in st3["user_model"] and "玉米排骨汤" not in st3["user_model"]
