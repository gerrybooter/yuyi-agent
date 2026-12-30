"""v0.7.1 第一批回归测试：共同复盘写入（P0-1）与待续尾段/分段核验/重建进度（P0-2）。

全程使用临时 SQLite、虚构对话、demo 与本地 MockTransport，0 次付费 API 调用。
"""
from __future__ import annotations

import json
from pathlib import Path
import httpx
import pytest

from yuyi.config import Settings
from yuyi.holistic import HolisticEngine, MAX_PENDING_TAIL_MESSAGES
from yuyi.memory import MemoryEngine
from yuyi.models import (
    HolisticClaim,
    HolisticEpisodeProposal,
    HolisticQuoteRef,
    HolisticReviewOutput,
)
from yuyi.provider import Provider, ProviderError
from yuyi.store import Store, uid, utcnow


def _add_msg(store: Store, wid: str, sid: str, text: str, role: str = "user", req_id: str | None = None) -> str:
    mid = uid()
    at = store.now(wid)
    with store.connect() as db:
        db.execute(
            "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
            (mid, wid, sid, role, text, at, req_id or uid()),
        )
    return mid


def _add_pair(store: Store, wid: str, sid: str, user_text: str, asst_text: str) -> tuple[str, str]:
    req = uid()
    u = _add_msg(store, wid, sid, user_text, role="user", req_id=req)
    a = _add_msg(store, wid, sid, asst_text, role="assistant", req_id=req)
    return u, a


def _claim(mid: str, quote: str, sec: str = "user_model", txt: str = "", **extra) -> dict:
    return dict(
        section=sec,
        text=txt or quote,
        quotes=[dict(message_id=mid, quote=quote)],
        **extra,
    )


def _apply(h: HolisticEngine, m: MemoryEngine, wid: str, claims=None, episodes=None, reason="auto", write_mode="standard", **kw):
    prep = h.prepare_review_inputs(wid, m)
    return h.apply_review_output(
        wid,
        prep,
        HolisticReviewOutput(claims=claims or [], episodes=episodes or [], **kw),
        reason=reason,
        memory_engine=m,
        write_mode=write_mode,
    )


# ---------------------------------------------------------------------------
# P0-1: 整栏替换遇到无效更新 / 冲突 / 缺漏不得丢掉合法认识；同批撤回不可无 ID 复活
# ---------------------------------------------------------------------------
def test_p01_replace_sections_invalid_partial_cross_conflict_empty_and_restart(tmp_path: Path):
    db_path = tmp_path / "p01_replace.sqlite3"
    s = Store(db_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P01-replace", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    m_berry = _add_msg(s, wid, sid, "我喜欢种草莓。")
    m_rel = _add_msg(s, wid, sid, "我们聊天直接一点就好。")
    st0, _, out0 = _apply(
        h, m, wid,
        [
            _claim(m_berry, "我喜欢种草莓。", sec="user_model", op="add"),
            _claim(m_rel, "我们聊天直接一点就好。", sec="relationship_model", op="add"),
        ],
    )
    assert out0 == "applied"
    berry_cid = [c["claim_id"] for c in st0["claims"] if c["section"] == "user_model"][0]
    rel_cid = [c["claim_id"] for c in st0["claims"] if c["section"] == "relationship_model"][0]
    cursor0 = st0["last_reviewed_msg_rowid"]

    m_pottery = _add_msg(s, wid, sid, "我喜欢做陶瓷。")

    # 1) 全部无效 + replace_sections=["user_model"]：必须拒绝、保留草莓、不推进游标
    st_all_bad, w1, o1 = _apply(
        h, m, wid,
        [_claim(m_pottery, "我喜欢做陶瓷。", sec="user_model", op="update", claim_id="clm_notreal")],
        replace_sections=["user_model"],
    )
    assert o1 == "rejected"
    assert [c["text"] for c in st_all_bad["claims"] if c["section"] == "user_model"] == ["我喜欢种草莓。"]
    assert st_all_bad["user_model"] == "我喜欢种草莓。"
    assert st_all_bad["last_reviewed_msg_rowid"] == cursor0
    assert any("未知或跨分栏" in x or "未知" in x for x in w1)

    # 2) 部分无效（1 条合法 add + 1 条非法 update）+ replace_sections=["user_model"]：整栏替换中止、保留原栏
    st_part_bad, w2, o2 = _apply(
        h, m, wid,
        [
            _claim(m_pottery, "我喜欢做陶瓷。", sec="user_model", op="add"),
            _claim(m_pottery, "我喜欢做陶瓷。", sec="user_model", op="update", claim_id="clm_notreal"),
        ],
        replace_sections=["user_model"],
    )
    assert o2 == "rejected"
    assert [c["text"] for c in st_part_bad["claims"] if c["section"] == "user_model"] == ["我喜欢种草莓。"]
    assert st_part_bad["last_reviewed_msg_rowid"] == cursor0
    assert w2

    # 3) 跨栏目标（用 relationship_model 的 claim_id 去更新 user_model）+ replace_sections：拒绝并保留两栏
    st_cross, _, o3 = _apply(
        h, m, wid,
        [_claim(m_pottery, "我喜欢做陶瓷。", sec="user_model", op="update", claim_id=rel_cid)],
        replace_sections=["user_model"],
    )
    assert o3 == "rejected"
    assert [c["text"] for c in st_cross["claims"] if c["section"] == "user_model"] == ["我喜欢种草莓。"]
    assert [c["text"] for c in st_cross["claims"] if c["section"] == "relationship_model"] == ["我们聊天直接一点就好。"]
    assert st_cross["last_reviewed_msg_rowid"] == cursor0

    # 4) 缺漏（replace_sections=["user_model"] 但未给出任何该栏有效条目）：不得清空原栏，清空须走 clear_sections
    st_empty_rep, w4, o4 = _apply(
        h, m, wid,
        [],
        replace_sections=["user_model"],
    )
    assert o4 == "rejected"
    assert [c["text"] for c in st_empty_rep["claims"] if c["section"] == "user_model"] == ["我喜欢种草莓。"]
    assert st_empty_rep["last_reviewed_msg_rowid"] == cursor0
    assert w4

    # 5) 同 ID 两次冲突更新（增量模式与整栏替换模式均应拦截冲突并保留原条目）
    m_tea = _add_msg(s, wid, sid, "我也喜欢泡乌龙茶。")
    for rep in ([], ["user_model"]):
        st_conf, w_conf, o_conf = _apply(
            h, m, wid,
            [
                _claim(m_pottery, "我喜欢做陶瓷。", sec="user_model", op="update", claim_id=berry_cid),
                _claim(m_tea, "我也喜欢泡乌龙茶。", sec="user_model", op="update", claim_id=berry_cid),
            ],
            replace_sections=rep,
        )
        assert o_conf == "rejected"
        assert [c["text"] for c in st_conf["claims"] if c["section"] == "user_model"] == ["我喜欢种草莓。"]
        assert st_conf["last_reviewed_msg_rowid"] == cursor0
        assert any("冲突" in x for x in w_conf)

    # 重启后核对来源、正文、游标与下一次 prior 均完好
    s2 = Store(db_path)
    h2, m2 = HolisticEngine(s2), MemoryEngine(s2)
    st_re = h2.get_state(wid)
    assert st_re["user_model"] == "我喜欢种草莓。"
    assert st_re["last_reviewed_msg_rowid"] == cursor0
    assert any(ev["message_id"] == m_berry and ev["quote"] == "我喜欢种草莓。" for ev in st_re["evidence"])
    prep_next = h2.prepare_review_inputs(wid, m2)
    assert prep_next["prior"]["user_model"] == "我喜欢种草莓。"
    assert any(c["claim_id"] == berry_cid for c in prep_next["prior"]["claims"])

    # 显式 clear_sections 仍然合法可用
    st_clr, _, o_clr = _apply(h2, m2, wid, [], clear_sections=["user_model"])
    assert o_clr == "applied"
    assert st_clr["user_model"] == ""
    assert [c["text"] for c in st_clr["claims"] if c["section"] == "relationship_model"] == ["我们聊天直接一点就好。"]


def test_p01_retract_blocks_same_batch_idless_readd_without_hurting_sibling_fact(tmp_path: Path):
    db_path = tmp_path / "p01_readd.sqlite3"
    s = Store(db_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P01-readd", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    # 同句两项独立事实
    m_both = _add_msg(s, wid, sid, "我喜欢种草莓，我也喜欢做陶瓷。")
    st0, _, _ = _apply(h, m, wid, [_claim(m_both, "我喜欢种草莓", sec="user_model", op="add")])
    old_cid = st0["claims"][0]["claim_id"]

    # 同批撤回草莓 + 无 ID 重加完全同文同源的草莓 + 同句另一独立事实陶瓷：
    # 草莓必须被拦截并保持撤回（产生告警），同句另一独立事实陶瓷必须成功保留！
    st1, warns, out1 = _apply(
        h, m, wid,
        [
            _claim(m_both, "我喜欢种草莓", sec="user_model", op="add"),
            _claim(m_both, "我也喜欢做陶瓷", sec="user_model", op="add"),
        ],
        retract_claim_ids=[old_cid],
    )
    assert out1 == "applied"
    assert any("撤回优先" in w or "重新加回" in w for w in warns)
    um_texts = [c["text"] for c in st1["claims"] if c["section"] == "user_model"]
    assert um_texts == ["我也喜欢做陶瓷"]
    assert "草莓" not in st1["user_model"]

    # 独立测试：仅撤回旧条 + 同批无 ID 重加同文同源 -> 不得换新号复活且有告警
    wid2 = s.create_workspace("P01-readd-only", "holistic")["id"]
    sid2 = s.create_session(wid2)["id"]
    m_only = _add_msg(s, wid2, sid2, "我喜欢种草莓。")
    st_a, _, _ = _apply(h, m, wid2, [_claim(m_only, "我喜欢种草莓。", sec="user_model", op="add")])
    cid_a = st_a["claims"][0]["claim_id"]
    st_b, w_b, o_b = _apply(
        h, m, wid2,
        [_claim(m_only, "我喜欢种草莓。", sec="user_model", op="add")],
        retract_claim_ids=[cid_a],
    )
    assert o_b == "applied"
    assert st_b["claims"] == []
    assert st_b["user_model"] == ""
    assert any("撤回优先" in w or "重新加回" in w for w in w_b)


# ---------------------------------------------------------------------------
# P0-2: 待续尾段校验、前部不漏处理、episode.message_ids 分段核验、长历史重建游标分离与重试上限
# ---------------------------------------------------------------------------
def test_p02_oversized_pending_tail_never_silently_drops_front_messages(tmp_path: Path):
    """8 对问答全放 pending（无经历/认识/unchanged）：不得静默丢弃前 6 条，必须保留队列并支持后续明确处理与重试上限。"""
    s = Store(tmp_path / "p02_oversized.sqlite3")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-8pairs", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    pairs = [_add_pair(s, wid, sid, f"第 {i} 轮讨论细节。", f"收到第 {i} 轮。") for i in range(8)]
    all_ids = [mid for pair in pairs for mid in pair]
    assert len(all_ids) == 16

    prep1 = h.prepare_review_inputs(wid, m)
    st1, w1, o1 = h.apply_review_output(
        wid, prep1,
        HolisticReviewOutput(pending_tail_message_ids=all_ids),
        reason="turn_interval", memory_engine=m, write_mode="candidate_a",
    )
    # 绝不能 applied 且把前 6 条标为已处理！
    assert o1 == "rejected"
    assert st1["last_reviewed_msg_rowid"] == 0
    assert st1["pending_messages"] == 16
    assert any("上限" in w or "待续" in w for w in w1)

    # 下一次取批仍完整包含前 6 条（第 0~2 对问答全部在队列中）
    prep2 = h.prepare_review_inputs(wid, m)
    assert [msg["id"] for msg in prep2["target_msgs"]] == all_ids

    # 给出明确处理结果：前 3 对整理成 1 条经历，后 5 对（10 条 <= 上限）留在 pending_tail
    front_pairs = pairs[:3]
    tail_pairs = pairs[3:]
    front_ids = [mid for p in front_pairs for mid in p]
    tail_ids = [mid for p in tail_pairs for mid in p]
    assert len(tail_ids) == MAX_PENDING_TAIL_MESSAGES

    st2, _, o2 = h.apply_review_output(
        wid, prep2,
        HolisticReviewOutput(
            episodes=[
                HolisticEpisodeProposal(
                    key="ep:front3",
                    event_id="ev:front3",
                    content="前 3 轮细节讨论汇总。",
                    message_ids=front_ids,
                    quotes=[HolisticQuoteRef(message_id=p[0], quote=f"第 {idx} 轮讨论细节。") for idx, p in enumerate(front_pairs)],
                )
            ],
            pending_tail_message_ids=tail_ids,
        ),
        reason="turn_interval", memory_engine=m, write_mode="candidate_a",
    )
    assert o2 == "applied"
    assert st2["pending_tail_message_ids"] == tail_ids
    assert st2["pending_messages"] == 10

    # 手动整理收尾后 5 对（若假接口仍把整批塞回 pending，必须拒绝且保留进度）
    prep3 = h.prepare_review_inputs(wid, m)
    assert [msg["id"] for msg in prep3["target_msgs"]] == tail_ids
    st3_bad, w3_bad, o3_bad = h.apply_review_output(
        wid, prep3,
        HolisticReviewOutput(pending_tail_message_ids=tail_ids),
        reason="manual", memory_engine=m, write_mode="candidate_a",
    )
    assert o3_bad == "rejected"
    assert st3_bad["pending_tail_message_ids"] == tail_ids
    assert w3_bad

    # 合法收尾后 5 对（例如明确 unchanged 不值得建卡）：全部 8 对都有归宿，队列归零
    st3_ok, _, o3_ok = h.apply_review_output(
        wid, prep3,
        HolisticReviewOutput(unchanged=True),
        reason="manual", memory_engine=m, write_mode="candidate_a",
    )
    assert o3_ok == "applied"
    assert st3_ok["pending_tail_message_ids"] == []
    assert st3_ok["pending_messages"] == 0


def test_p02_invalid_noncontiguous_conflicting_pending_tail_rejected_and_unchanged_allowed(tmp_path: Path):
    s = Store(tmp_path / "p02_tail.sqlite3")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-tail", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    u1, a1 = _add_pair(s, wid, sid, "今天早上去公园散步。", "天气不错。")
    # 1) 只有一对问答，pending_tail=["fake"] -> 必须拒绝并告警、进度保留
    st_f, w_f, o_f = _apply(h, m, wid, pending_tail_message_ids=["fake"], reason="turn_interval")
    assert o_f == "rejected"
    assert st_f["pending_messages"] == 2
    assert st_f["last_reviewed_msg_rowid"] == 0
    assert w_f

    # 2) 再加两对，测非连续 / 拆散成对问答 / 与已完成片段冲突的 pending_tail
    u2, a2 = _add_pair(s, wid, sid, "中午吃了番茄鸡蛋面。", "家常又暖胃。")
    u3, a3 = _add_pair(s, wid, sid, "晚上打算读一会儿书。", "祝看得开心。")

    # 非连续：[u1, a1, u3, a3] 跳过了 pair 2
    _, _, o_gap = _apply(h, m, wid, pending_tail_message_ids=[u1, a1, u3, a3], reason="turn_interval")
    assert o_gap == "rejected"

    # 拆散成对问答：只放 [a3] 或只放 [u3]
    _, _, o_half1 = _apply(h, m, wid, pending_tail_message_ids=[a3], reason="turn_interval")
    assert o_half1 == "rejected"
    _, _, o_half2 = _apply(h, m, wid, pending_tail_message_ids=[u3], reason="turn_interval")
    assert o_half2 == "rejected"

    # 与已完成片段冲突：episode 引用 u2，却把 [u2, a2, u3, a3] 放进 pending
    _, _, o_conf = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:lunch",
                content="中午吃了番茄鸡蛋面。",
                message_ids=[u2, a2],
                quotes=[HolisticQuoteRef(message_id=u2, quote="中午吃了番茄鸡蛋面。")],
            )
        ],
        pending_tail_message_ids=[u2, a2, u3, a3],
        reason="turn_interval",
    )
    assert o_conf == "rejected"
    assert h.get_state(wid)["last_reviewed_msg_rowid"] == 0

    # 允许明确合法的“不值得记”（unchanged=True 且无非法 tail）
    st_ok, _, o_ok = _apply(h, m, wid, unchanged=True, reason="turn_interval")
    assert o_ok == "applied"
    assert st_ok["pending_messages"] == 0


def test_p02_episode_message_ids_validates_order_session_pairs_and_quote_membership(tmp_path: Path):
    """核验 episode.message_ids（片段成员）与 episode.quotes（事实证据）两种关联：有序范围、同会话、成对问答、引文属于该段。"""
    s = Store(tmp_path / "p02_ep.sqlite3")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-ep", "holistic")["id"]
    sid1 = s.create_session(wid, "窗1")["id"]
    sid2 = s.create_session(wid, "窗2")["id"]

    u1, a1 = _add_pair(s, wid, sid1, "我买了把新吉他。", "木吉他还是电吉他？")
    u2, a2 = _add_pair(s, wid, sid1, "是木吉他，打算周末练指弹。", "指弹很好听。")
    u3, a3 = _add_pair(s, wid, sid2, "另一窗聊下周去爬山。", "注意防晒。")

    # 1) Codex 复现案例：第一个问答 + 不存在的 ID 作为 message_ids，唯一引文来自第二个问答 -> 必须拒绝，0 卡
    _, w1, o1 = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad1",
                content="买吉他练指弹",
                message_ids=[u1, a1, "nonexistent_id"],
                quotes=[HolisticQuoteRef(message_id=u2, quote="打算周末练指弹")],
            )
        ],
    )
    assert o1 == "rejected"
    assert m.list(wid) == []
    assert w1

    # 2) 引文不属于声明的 message_ids 范围（message_ids=[u1, a1]，quote 来自 u2）-> 拒绝
    _, _, o2 = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad2",
                content="练指弹",
                message_ids=[u1, a1],
                quotes=[HolisticQuoteRef(message_id=u2, quote="打算周末练指弹")],
            )
        ],
    )
    assert o2 == "rejected"
    assert m.list(wid) == []

    # 3) 跨会话 message_ids（sid1 + sid2 混在同一个片段）-> 拒绝
    _, _, o3 = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad3",
                content="跨窗乱拼",
                message_ids=[u2, a2, u3, a3],
                quotes=[HolisticQuoteRef(message_id=u2, quote="打算周末练指弹")],
            )
        ],
    )
    assert o3 == "rejected"

    # 4) 乱序或拆散成对问答（[a1, u1] 或 [u1] 缺 a1）-> 拒绝
    _, _, o4a = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad4a", content="乱序", message_ids=[a1, u1],
                quotes=[HolisticQuoteRef(message_id=u1, quote="我买了把新吉他。")],
            )
        ],
    )
    assert o4a == "rejected"
    _, _, o4b = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad4b", content="缺配对", message_ids=[u1],
                quotes=[HolisticQuoteRef(message_id=u1, quote="我买了把新吉他。")],
            )
        ],
    )
    assert o4b == "rejected"

    # 5) 助手原话可以出现在 message_ids 中定位上下文，但绝不能放在 quotes 证明用户偏好
    _, _, o5 = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:bad5", content="助手说指弹好听", message_ids=[u1, a1, u2, a2],
                quotes=[HolisticQuoteRef(message_id=a2, quote="指弹很好听。")],
            )
        ],
    )
    assert o5 == "rejected"

    # 6) 合法片段：同会话有序完整成对 [u1, a1, u2, a2]，用户原话 quotes 属于该段 -> 通过并区分记录
    st_ok, _, o_ok = _apply(
        h, m, wid,
        episodes=[
            HolisticEpisodeProposal(
                key="ep:guitar",
                event_id="ev:guitar",
                content="买了木吉他并打算周末练指弹。",
                message_ids=[u1, a1, u2, a2],
                quotes=[
                    HolisticQuoteRef(message_id=u1, quote="我买了把新吉他。"),
                    HolisticQuoteRef(message_id=u2, quote="是木吉他，打算周末练指弹。"),
                ],
            )
        ],
    )
    assert o_ok == "applied"
    cards = m.list(wid)
    assert len(cards) == 1
    # memory_sources 只保存经核验的用户事实证据（不含助手回复），片段成员另行记账
    srcs = s.rows("SELECT message_id FROM memory_sources WHERE memory_id=?", (cards[0]["id"],))
    assert {r["message_id"] for r in srcs} == {u1, u2}


def test_p02_mark_dirty_without_clear_stale_does_not_skip_middle_batches(tmp_path: Path):
    """25 对问答已分两批处理完，调用 mark_dirty(clear_stale=False) 重建首批 40 条后，不得跳过中间 10 条。"""
    db_path = tmp_path / "p02_rebuild.sqlite3"
    s = Store(db_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-rebuild25", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    pairs = [_add_pair(s, wid, sid, f"第 {i} 对用户提问。", f"第 {i} 对助手回答。") for i in range(25)]
    # 先分两批正常处理完 50 条
    prep_a = h.prepare_review_inputs(wid, m)
    assert len(prep_a["target_msgs"]) == 40 and prep_a["has_more_batches"] is True
    h.apply_review_output(wid, prep_a, HolisticReviewOutput(unchanged=True), memory_engine=m)
    prep_b = h.prepare_review_inputs(wid, m)
    assert len(prep_b["target_msgs"]) == 10 and prep_b["has_more_batches"] is False
    h.apply_review_output(wid, prep_b, HolisticReviewOutput(unchanged=True), memory_engine=m)
    assert h.get_state(wid)["pending_messages"] == 0

    # 调用 mark_dirty(clear_stale=False) 启动重建
    with s.connect() as db:
        h.mark_dirty(db, wid, clear_stale=False)

    # 重建首批 40 条输出 unchanged
    prep_r1 = h.prepare_review_inputs(wid, m)
    assert len(prep_r1["target_msgs"]) == 40 and prep_r1["has_more_batches"] is True
    st_r1, _, out_r1 = h.apply_review_output(wid, prep_r1, HolisticReviewOutput(unchanged=True), memory_engine=m)
    assert out_r1 == "applied"
    assert st_r1["batch_pending"] is True
    assert st_r1["pending_messages"] == 10
    need, reason = h.should_review(wid, "继续")
    assert need is True and reason == "next_batch"

    # 模拟重启并追加一条“我忘了带钥匙。”后，下一批必须包含中间 10 条 + 最新 2 条（共 12 条），绝不跳过中间 10 条！
    s2 = Store(db_path)
    h2, m2 = HolisticEngine(s2), MemoryEngine(s2)
    u_key, a_key = _add_pair(s2, wid, sid, "我忘了带钥匙。", "先检查一下包里和口袋。")
    prep_r2 = h2.prepare_review_inputs(wid, m2)
    expected_ids = [mid for p in pairs[20:] for mid in p] + [u_key, a_key]
    assert [msg["id"] for msg in prep_r2["target_msgs"]] == expected_ids

    st_r2, _, out_r2 = h2.apply_review_output(wid, prep_r2, HolisticReviewOutput(unchanged=True), memory_engine=m2)
    assert out_r2 == "applied"
    assert st_r2["batch_pending"] is False
    assert st_r2["pending_messages"] == 0
    assert h2.should_review(wid, "还有吗") == (False, "not_due") or h2.should_review(wid, "还有吗") == (False, "up_to_date")


def test_p02_api_review_protocol_finalize_hint_malformed_fields_and_retry_limit(tmp_path: Path):
    """核验 API 请求带收尾指示、缺/畸形字段不静默放行，以及连续失败受重试上限保护（不死循环、不静默前进）。"""
    s = Store(tmp_path / "p02_api.sqlite3")
    settings = Settings(tmp_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-api", "holistic")["id"]
    sid = s.create_session(wid)["id"]
    u1, a1 = _add_pair(s, wid, sid, "我最近在学陶艺。", "挺有意思的。")

    captured_requests: list[dict] = []
    responses: list[dict] = [
        # 1) 畸形 pending_tail_message_ids（非数组）-> 不得静默忽略并推进游标
        {"unchanged": False, "pending_tail_message_ids": "not_a_list", "claims": [], "episodes": []},
        # 2) 无效 section（不得静默改成 user_model）
        {"claims": [{"op": "add", "section": "bogus_section", "text": "错误栏", "quotes": [{"message_id": u1, "quote": "学陶艺"}]}]},
        # 3) 手动整理仍返回整批 pending
        {"pending_tail_message_ids": [u1, a1], "claims": [], "episodes": []},
    ]

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_requests.append(body)
        idx = min(len(captured_requests) - 1, len(responses) - 1)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(responses[idx], ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            },
        )

    prov = Provider(settings, s, transport=httpx.MockTransport(_handler))
    cfg = {
        **settings.snapshot(),
        "provider": "api",
        "base_url": "https://api.example.com/v1",
        "model": "mock-model",
        "api_key": "test-key",
        "holistic_write_mode": "candidate_a",
    }

    # 第 1 次（turn_interval）：校验 prompt 要求了 op / message_ids 且 payload 含 review_control
    st1, _, o1 = h.review_with_outcome(wid, uid(), prov, m, cfg, reason="turn_interval")
    assert o1 == "rejected"
    assert st1["last_reviewed_msg_rowid"] == 0
    sys_prompt = captured_requests[0]["messages"][0]["content"]
    user_payload = json.loads(captured_requests[0]["messages"][1]["content"])
    assert "message_ids" in sys_prompt and '"op"' in sys_prompt
    assert user_payload["review_control"]["reason"] == "turn_interval"
    assert user_payload["review_control"]["must_finalize_all"] is False

    # 第 2 次（无效 section）：必须拒绝，绝不静默塞进 user_model
    st2, _, o2 = h.review_with_outcome(wid, uid(), prov, m, cfg, reason="turn_interval")
    assert o2 == "rejected"
    assert st2["user_model"] == ""
    assert st2["last_reviewed_msg_rowid"] == 0

    # 第 3 次（manual）：API 请求必须带 must_finalize_all=True；返回整批 pending 必须拒绝且不推进游标
    st3, _, o3 = h.review_with_outcome(wid, uid(), prov, m, cfg, reason="manual")
    assert o3 == "rejected"
    assert st3["last_reviewed_msg_rowid"] == 0
    manual_payload = json.loads(captured_requests[2]["messages"][1]["content"])
    assert manual_payload["review_control"]["reason"] == "manual"
    assert manual_payload["review_control"]["must_finalize_all"] is True

    # 连续 3 次失败后达到重试上限：自动复盘停止触发（不死循环、也不静默推进游标），手动 force=True 仍可显式触发
    for _ in range(5):
        h.bump_turn(wid)
    need_auto, auto_reason = h.should_review(wid, "继续聊聊", force=False)
    assert need_auto is False and auto_reason == "retry_limit_reached"
    assert h.get_state(wid)["last_reviewed_msg_rowid"] == 0
    need_manual, manual_reason = h.should_review(wid, "继续聊聊", force=True)
    assert need_manual is True and manual_reason == "manual"


@pytest.mark.parametrize("pair_count", [0, 1, 5, 8, 20, 25, 41])
def test_p02_pair_counts_full_accounting_with_restart(tmp_path: Path, pair_count: int):
    """覆盖 0、1、5、8、20、25、41 对问答，核对每一对合法输入消息的最终处理归宿（不漏段、不跳段）。"""
    db_path = tmp_path / f"pairs_{pair_count}.sqlite3"
    s = Store(db_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace(f"P02-pairs-{pair_count}", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    all_ids: list[str] = []
    for i in range(pair_count):
        u, a = _add_pair(s, wid, sid, f"第 {i} 对日常记录。", f"收到第 {i} 对。")
        all_ids.extend([u, a])

    if pair_count == 0:
        assert h.prepare_review_inputs(wid, m) is None
        assert h.should_review(wid, "hi") == (False, "no_messages")
        return

    seen_ids: list[str] = []
    steps = 0
    while True:
        steps += 1
        assert steps <= 6  # bounded iterations
        prep = h.prepare_review_inputs(wid, m)
        assert prep is not None
        batch_ids = [msg["id"] for msg in prep["target_msgs"]]
        # 绝不拆散成对问答：批次长度在成对输入下必为偶数且首 user 末 assistant
        assert len(batch_ids) % 2 == 0
        assert prep["target_msgs"][0]["role"] == "user"
        assert prep["target_msgs"][-1]["role"] == "assistant"
        assert not (set(seen_ids) & set(batch_ids))
        seen_ids.extend(batch_ids)

        st, _, out = h.apply_review_output(
            wid, prep, HolisticReviewOutput(unchanged=True),
            reason="turn_interval", memory_engine=m, write_mode="candidate_a",
        )
        assert out == "applied"
        # 模拟批次间重启
        s = Store(db_path)
        h, m = HolisticEngine(s), MemoryEngine(s)
        if not st["batch_pending"] and st["pending_messages"] == 0:
            break

    assert seen_ids == all_ids
    assert h.get_state(wid)["pending_messages"] == 0


def test_p02_missing_fields_malformed_episode_mids_and_exclusion_late_task(tmp_path: Path):
    """补测假接口缺字段、畸形 episode.message_ids，以及多批重建中用户排除与旧任务迟到作废。"""
    s = Store(tmp_path / "p02_extra.sqlite3")
    settings = Settings(tmp_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P02-extra", "holistic")["id"]
    sid = s.create_session(wid)["id"]
    pairs = [_add_pair(s, wid, sid, f"第 {i} 轮聊天记录。", f"回复第 {i} 轮。") for i in range(5)]
    u0 = pairs[0][0]

    # 1) 假接口返回缺字段（{"unchanged": false} 无任何变更字段）与畸形 episode.message_ids（非数组）
    mock_replies = [
        {"unchanged": False},
        {
            "episodes": [{
                "key": "ep:bad_mids",
                "content": "畸形片段成员",
                "message_ids": "not_a_list",
                "quotes": [{"message_id": u0, "quote": "第 0 轮聊天记录。"}],
            }],
        },
    ]
    call_idx = {"n": 0}

    def _handler(_req: httpx.Request) -> httpx.Response:
        body = mock_replies[min(call_idx["n"], len(mock_replies) - 1)]
        call_idx["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(body, ensure_ascii=False)}}]})

    prov = Provider(settings, s, transport=httpx.MockTransport(_handler))
    cfg = {**settings.snapshot(), "provider": "api", "base_url": "https://api.example.com/v1", "model": "mock", "api_key": "k"}

    st1, _, o1 = h.review_with_outcome(wid, uid(), prov, m, cfg, reason="turn_interval")
    assert o1 == "rejected" and st1["last_reviewed_msg_rowid"] == 0
    st2, _, o2 = h.review_with_outcome(wid, uid(), prov, m, cfg, reason="turn_interval")
    assert o2 == "rejected" and st2["last_reviewed_msg_rowid"] == 0 and m.list(wid) == []

    # 2) 用户排除 + 旧任务迟到提交：必须 discarded_stale 且重启后排除来源不回流
    prep_before_excl = h.prepare_review_inputs(wid, m)
    h.exclude_evidence(wid, u0)
    _, _, late_out = h.apply_review_output(
        wid, prep_before_excl,
        HolisticReviewOutput(claims=[_claim(u0, "第 0 轮聊天记录。", op="add")]),
        check_guard=True, memory_engine=m,
    )
    assert late_out == "discarded_stale"
    prep_after_excl = h.prepare_review_inputs(wid, m)
    remaining_ids = [msg["id"] for msg in prep_after_excl["target_msgs"]]
    assert u0 not in remaining_ids and pairs[0][1] not in remaining_ids
    assert remaining_ids == [mid for p in pairs[1:] for mid in p]

