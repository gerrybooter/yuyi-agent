"""v0.6.4 回归测试：覆盖 Codex v0.7.0 要求书第一节全部 P0/P1 修复与附录 6 组边界复现。

验收清单：
1. P0：结构化分栏撤回最后一条/全部条目/同时更新另一栏/重启/再复盘均保持空栏，绝不从旧文本回填；
   未迁移旧库仍正确识别为 legacy_unstructured；区分“撤回模型归纳”与“用户排除原文”全读取路径。
2. P1：同句相似独立事实（悬疑电影/悬疑小说、两位亲属取快递）分别保留、互不覆盖、删一留一、同一事件支撑多条事实、幂等重试不重复。
3. P1：统一 add/update/keep/retract 与未知 op 语义（新增服务器分配 ID 拒撞号、更新必命中同空间同栏有效 ID、保留不得改文、撤回最高优先、冲突拒绝并记审计）。
4. 性能口径：同时测试关闭抽取与默认开启抽取路径下的特定 SQL 查询次数。
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.holistic import HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import Candidate, ChatInput, HolisticReviewOutput
from yuyi.provider import Provider
from yuyi.store import Store, uid, utcnow


def _add_msg(store: Store, wid: str, sid: str, text: str, role: str = "user") -> str:
    mid = uid()
    at = store.now(wid)
    with store.connect() as db:
        db.execute(
            "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
            (mid, wid, sid, role, text, at, uid()),
        )
    return mid


def _claim(mid: str, quote: str, sec: str = "user_model", txt: str = "", **extra) -> dict:
    return dict(
        section=sec,
        text=txt or quote,
        quotes=[dict(message_id=mid, quote=quote)],
        **extra,
    )


def _apply(h: HolisticEngine, m: MemoryEngine, wid: str, claims: list[dict], episodes=None, **kw):
    prepared = h.prepare_review_inputs(wid, m)
    return h.apply_review_output(
        wid,
        prepared,
        HolisticReviewOutput(claims=claims, episodes=episodes or [], **kw),
        memory_engine=m,
    )


# ---------------------------------------------------------------------------
# 1. P0: 结构化分栏撤回末条/全撤/并发更新另一栏/重启/再复盘/旧库迁移 + 排除原文全路径
# ---------------------------------------------------------------------------
def test_p0_retract_last_claim_stays_empty_across_sections_restart_and_rereview(tmp_path: Path):
    db_path = tmp_path / "p0.sqlite3"
    s = Store(db_path)
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P0-草莓", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(wid)["id"]

    m_berry = _add_msg(s, wid, sid, "我喜欢种草莓。")
    m_rel = _add_msg(s, wid, sid, "我们聊天直接一点就好。")
    m_self = _add_msg(s, wid, sid, "我作为 AI 会给出坦率看法。", role="assistant")
    m_rec = _add_msg(s, wid, sid, "今天去了趟植物园。")

    _apply(
        h,
        m,
        wid,
        [
            _claim(m_berry, "我喜欢种草莓。", sec="user_model"),
            _claim(m_rel, "我们聊天直接一点就好。", sec="relationship_model"),
            _claim(m_self, "我作为 AI 会给出坦率看法。", sec="self_model"),
            _claim(m_rec, "今天去了趟植物园。", sec="recent_digest"),
        ],
    )
    st0 = h.get_state(wid)
    by_sec = {c["section"]: c["claim_id"] for c in st0["claims"]}
    assert set(by_sec) == {"user_model", "relationship_model", "self_model", "recent_digest"}

    # 场景 1：撤回 user_model 最后一条“草莓”，同时更新 recent_digest 另一栏
    m_rec2 = _add_msg(s, wid, sid, "晚上买了新花盆。")
    _apply(
        h,
        m,
        wid,
        [_claim(m_rec2, "晚上买了新花盆。", sec="recent_digest", op="add")],
        retract_claim_ids=[by_sec["user_model"]],
    )
    st1 = h.get_state(wid)
    ctx1 = h.assemble_context(wid, "推荐一项周末活动", st1, [], {})
    assert st1["user_model"] == ""
    assert "草莓" not in ctx1["context"]
    assert all(ev["section"] != "user_model" for ev in st1["evidence"])
    assert "新花盆" in st1["recent_digest"]
    # 原始聊天记录仍保留（撤回模型归纳 != 删聊天记录）
    assert s.one("SELECT content FROM messages WHERE id=?", (m_berry,))["content"] == "我喜欢种草莓。"

    # 场景 2：依次撤回剩余四栏全部条目 -> 全部为空，且持久化重启、再复盘（unchanged）后均不复活
    all_remaining_ids = [c["claim_id"] for c in st1["claims"]]
    _apply(h, m, wid, [], retract_claim_ids=all_remaining_ids)

    # 模拟进程重启：重新实例化 Store / HolisticEngine
    s2 = Store(db_path)
    h2, m2 = HolisticEngine(s2), MemoryEngine(s2)
    st_restarted = h2.get_state(wid)
    assert st_restarted["claims"] == []
    assert st_restarted["user_model"] == ""
    assert st_restarted["relationship_model"] == ""
    assert st_restarted["self_model"] == ""
    assert st_restarted["recent_digest"] == ""
    assert st_restarted["evidence"] == []
    assert st_restarted["legacy_unstructured"] is False
    ctx_restarted = h2.assemble_context(wid, "推荐一项周末活动", st_restarted, [], {})
    assert "草莓" not in ctx_restarted["context"]
    assert "植物园" not in ctx_restarted["context"]

    # 下一批 prior 检查 + 再次复盘 unchanged 仍为空
    prep_next = h2.prepare_review_inputs(wid, m2)
    assert prep_next["prior"]["user_model"] == ""
    assert prep_next["prior"]["claims"] == []
    h2.apply_review_output(wid, prep_next, HolisticReviewOutput(unchanged=True), memory_engine=m2)
    assert h2.get_state(wid)["user_model"] == ""

    # 场景 3：真正未迁移的旧库纯文本记录仍准确识别为 legacy_unstructured（按栏区分）
    wid_leg = s2.create_workspace("P0-legacy", "holistic")["id"]
    sid_leg = s2.create_session(wid_leg)["id"]
    m_leg = _add_msg(s2, wid_leg, sid_leg, "我以前习惯早起跑步。")
    with s2.connect() as db:
        db.execute(
            """INSERT INTO holistic_state(
                workspace_id,user_model,relationship_model,self_model,recent_digest,
                evidence_json,claims_json,structured_sections_json,
                last_reviewed_msg_rowid,turns_since_review,dirty,version,updated_at
            ) VALUES(?,?,?,?,?,?,?,'[]',1,0,0,1,?)""",
            (
                wid_leg,
                "旧版整段：习惯早起跑步。",
                "",
                "",
                "",
                json.dumps([{"section": "user_model", "message_id": m_leg, "quote": "习惯早起跑步", "claim": "早起跑步"}], ensure_ascii=False),
                "[]",
                utcnow(),
            ),
        )
    st_leg = h2.get_state(wid_leg)
    assert st_leg["legacy_unstructured"] is True
    assert st_leg["legacy_unstructured_sections"] == ["user_model"]
    assert "习惯早起跑步" in st_leg["user_model"]


def test_p0_user_exclude_source_blocks_all_read_paths(tmp_path: Path):
    svc = create_app(tmp_path).state.service
    wid = svc.store.create_workspace("P0-excl", "holistic")["id"]
    sid = svc.store.create_session(wid)["id"]
    res1 = svc.chat(wid, sid, ChatInput(content="我周末去种了草莓苗。", request_id="excl-turn-001"))
    m_user = svc.store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user'", (wid,))["id"]
    _apply(svc.holistic, svc.memory, wid, [_claim(m_user, "我周末去种了草莓苗。", sec="user_model")])
    st_before = svc.holistic.get_state(wid)
    asm_before = svc.holistic.assemble_context(wid, "聊聊周末", st_before, [], {})
    assert "草莓" in asm_before["context"]

    # 用户显式排除原话 -> 核对所有读取路径均不再可见
    svc.holistic.exclude_evidence(wid, m_user)
    st_after = svc.holistic.get_state(wid)
    assert st_after["claims"] == []
    assert "草莓" not in st_after["user_model"]
    asm_after = svc.holistic.assemble_context(wid, "聊聊周末", st_after, [], {})
    assert "草莓" not in asm_after["context"]
    hits_search = svc.holistic.controlled_search(wid, svc.memory, ["草莓"])
    assert hits_search == []
    hits_note, rej_note = svc.holistic.resolve_note_ids(
        wid, ["N1"], allowed_note_ids={"N1"}, note_alias_map=asm_before["note_alias_map"],
    )
    assert hits_note == [] and rej_note == ["N1"]
    cards_after = svc.holistic.eligible_cards(wid, svc.memory, include_archived=True)
    assert all("草莓" not in c["content"] for c in cards_after)
    res2 = svc.chat(wid, sid, ChatInput(content="推荐个周末活动", request_id="excl-turn-002"))
    assert "草莓" not in res2["debug"]["memory_context"]
    assert res2["debug"]["context_breakdown"]["current_window"]["messages"] == 0


# ---------------------------------------------------------------------------
# 2. P1: 同句高相似度独立事实互不覆盖 + 同事件多事实 + 删一留一 + 幂等重试
# ---------------------------------------------------------------------------
def test_p1_similar_distinct_facts_never_fuzzy_overwrite_and_retry_is_idempotent(tmp_path: Path):
    s = Store(tmp_path / "p1_facts.sqlite3")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("P1-facts", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(wid)["id"]

    a, b = "我喜欢看日本悬疑电影", "我喜欢看日本悬疑小说"
    mid1 = _add_msg(s, wid, sid, f"{a}，{b}。")
    _apply(h, m, wid, [_claim(mid1, a, op="add"), _claim(mid1, b, op="add")])
    st1 = h.get_state(wid)
    texts1 = [c["text"] for c in st1["claims"]]
    assert a in texts1 and b in texts1
    assert len(st1["claims"]) == 2
    assert st1["claims"][0]["claim_id"] != st1["claims"][1]["claim_id"]

    # 同一事件/消息支撑两个独立亲属取快递事实
    p1, p2 = "我姐姐去北门取了快递", "我弟弟去南门取了快递"
    mid2 = _add_msg(s, wid, sid, f"{p1}，{p2}。")
    _apply(h, m, wid, [_claim(mid2, p1, sec="recent_digest", op="add"), _claim(mid2, p2, sec="recent_digest", op="add")])
    st2 = h.get_state(wid)
    rd_texts = [c["text"] for c in st2["claims"] if c["section"] == "recent_digest"]
    assert p1 in rd_texts and p2 in rd_texts

    # 重试完全相同的 add 批次 -> 幂等，不生成重复条目或重复证据
    _apply(h, m, wid, [_claim(mid1, a, op="add"), _claim(mid1, b, op="add")])
    st3 = h.get_state(wid)
    um_claims = [c for c in st3["claims"] if c["section"] == "user_model"]
    assert len(um_claims) == 2

    # 撤回其中一项（悬疑电影）不影响另一项（悬疑小说）
    movie_cid = [c["claim_id"] for c in um_claims if c["text"] == a][0]
    _apply(h, m, wid, [], retract_claim_ids=[movie_cid])
    st4 = h.get_state(wid)
    um_after = [c["text"] for c in st4["claims"] if c["section"] == "user_model"]
    assert um_after == [b]


# ---------------------------------------------------------------------------
# 3. P1: 严格操作语义（新增撞号 / 未知更新 / 保留改文 / 撤回又更新 / 未知 op / 跨栏）
# ---------------------------------------------------------------------------
def test_p1_strict_claim_operation_semantics_and_provider_unknown_op(tmp_path: Path):
    s = Store(tmp_path / "p1_ops.sqlite3")
    h, m = HolisticEngine(s), MemoryEngine(s)

    for case in ["错误更新", "新增撞号", "保留改文", "撤回又更新", "跨栏更新", "未知操作"]:
        w = s.create_workspace(case, "holistic")["id"]
        sid = s.create_session(w)["id"]
        mx = _add_msg(s, w, sid, "我喜欢种草莓。")
        _apply(h, m, w, [_claim(mx, "我喜欢种草莓。")])
        cid = h.get_state(w)["claims"][0]["claim_id"]
        my = _add_msg(s, w, sid, "我喜欢做陶瓷。")

        if case == "错误更新":
            st, warns, outcome = _apply(h, m, w, [_claim(my, "我喜欢做陶瓷。", op="update", claim_id="clm_notreal")])
            assert outcome == "rejected"
            assert [c["text"] for c in st["claims"]] == ["我喜欢种草莓。"]
            assert any("未知或跨分栏" in x for x in warns)
        elif case == "新增撞号":
            st, warns, outcome = _apply(h, m, w, [_claim(my, "我喜欢做陶瓷。", op="add", claim_id=cid)])
            assert outcome == "rejected"
            assert [c["text"] for c in st["claims"]] == ["我喜欢种草莓。"]
            assert any("新增撞号" in x for x in warns)
        elif case == "保留改文":
            st, warns, outcome = _apply(h, m, w, [_claim(my, "我喜欢做陶瓷。", op="keep", claim_id=cid)])
            assert outcome == "rejected"
            assert [c["text"] for c in st["claims"]] == ["我喜欢种草莓。"]
            assert any("携带改文" in x for x in warns)
        elif case == "撤回又更新":
            st, warns, outcome = _apply(
                h,
                m,
                w,
                [_claim(my, "我喜欢做陶瓷。", op="update", claim_id=cid)],
                retract_claim_ids=[cid],
            )
            assert outcome == "applied"
            assert st["claims"] == []
            assert st["user_model"] == ""
            ctx = h.assemble_context(w, "推荐周末活动", st, [], {})
            assert "草莓" not in ctx["context"] and "陶瓷" not in ctx["context"]
            assert any("撤回优先" in x for x in warns)
        elif case == "跨栏更新":
            st, warns, outcome = _apply(
                h, m, w, [_claim(my, "我喜欢做陶瓷。", sec="recent_digest", op="update", claim_id=cid)],
            )
            assert outcome == "rejected"
            assert [c["text"] for c in st["claims"]] == ["我喜欢种草莓。"]
        elif case == "未知操作":
            st, warns, outcome = _apply(
                h, m, w, [_claim(my, "我喜欢做陶瓷。", malformed_op="overwrite", claim_id=cid)],
            )
            assert outcome == "rejected"
            assert [c["text"] for c in st["claims"]] == ["我喜欢种草莓。"]
            assert any("未知操作" in x for x in warns)

    # 验证 Provider JSON 解析不会把未知 op 悄悄吞成 ""
    def _mock_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "unchanged": False,
                                    "claims": [
                                        {
                                            "section": "user_model",
                                            "op": "overwrite_all",
                                            "claim_id": "clm_abc",
                                            "text": "异常操作测试",
                                            "quotes": [{"message_id": "m1", "quote": "测试"}],
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    prov = Provider(None, s, httpx.MockTransport(_mock_handler))
    parsed = prov.review_holistic(
        "ws_dummy",
        "req_dummy",
        {"user_model": "", "relationship_model": "", "self_model": "", "recent_digest": "", "evidence": [], "claims": []},
        [{"id": "m1", "session_id": "s1", "role": "user", "content": "测试", "created_at": utcnow()}],
        [],
        {"provider": "api", "base_url": "https://api.example.com/v1", "model": "m", "api_key": "k", "json_mode": True},
    )
    assert len(parsed.claims) == 1
    assert parsed.claims[0].malformed_op == "overwrite_all"
    assert parsed.claims[0].op == ""


# ---------------------------------------------------------------------------
# 4. 性能口径：分别测关闭抽取与默认开启抽取下的特定全表消息扫描次数
# ---------------------------------------------------------------------------
def test_perf_message_scan_counts_both_skip_and_default_extract_paths(tmp_path: Path):
    svc = create_app(tmp_path).state.service
    wid = svc.store.create_workspace("Perf-both", "holistic")["id"]
    sid = svc.store.create_session(wid)["id"]
    with svc.store.connect() as db:
        for i in range(120):
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (uid(), wid, sid, "user" if i % 2 == 0 else "assistant", f"历史消息内容 {i}", utcnow(), uid()),
            )

    def _measure(text: str, *, skip_extract: bool) -> int:
        scans = []
        orig = svc.store.connect

        class _Count:
            def __init__(self, inner):
                self._i = inner

            def __enter__(self):
                cn = self._i.__enter__()
                cn.set_trace_callback(
                    lambda sql: scans.append(sql)
                    if "FROM messages WHERE workspace_id=" in sql and "ORDER BY rowid ASC" in sql
                    else None
                )
                return cn

            def __exit__(self, *a):
                return self._i.__exit__(*a)

        svc.store.connect = lambda: _Count(orig())
        try:
            svc.chat(wid, sid, ChatInput(content=text, request_id=uid()), skip_extract=skip_extract)
        finally:
            svc.store.connect = orig
        return len(scans)

    assert _measure("你好", skip_extract=True) == 1
    # 默认开启抽取路径：如实记录当前边界（不冒充全场景 1 次）
    assert _measure("你好", skip_extract=False) <= 2
    assert _measure("我有点无聊，聊点什么好？", skip_extract=False) <= 2
    assert _measure("我喜欢蓝色。", skip_extract=False) <= 3
