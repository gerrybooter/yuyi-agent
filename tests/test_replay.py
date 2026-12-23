"""Paired replay invariants. No API credentials or network are required."""
import json
from pathlib import Path

import pytest

from scripts.compare_strategies import CappedProvider, blind_text, mention_trial, prepare_conditions, run_trajectory
from yuyi.config import Settings
from yuyi.memory import CONTEXT_BYTES, MemoryEngine
from yuyi.models import Candidate
from yuyi.provider import EXTRACT_PROMPT
from yuyi.service import fit_text
from yuyi.store import Store, uid


def test_single_history_frozen_for_all_conditions(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "experiments" / "companion_trajectories.json"
    trajectory = json.loads(fixture.read_text(encoding="utf-8"))["trajectories"][0]
    store = Store(tmp_path / "snapshot.sqlite3")
    provider = CappedProvider(Settings(tmp_path), store, tmp_path / "attempts.log", 0)
    run = run_trajectory(store, provider, trajectory, {"provider": "demo", "embedding_model": ""})
    assert not run["warnings"] and provider.count == 0
    assert "白切鸡" not in EXTRACT_PROMPT
    inputs = [m for s in trajectory["sessions"] for m in s["messages"]]
    stored = store.rows("SELECT content FROM messages ORDER BY rowid")
    assert [row["content"] for row in stored] == inputs
    assert not store.rows("SELECT id FROM memories WHERE retrieval_count != 0 OR last_retrieved IS NOT NULL")
    assert not store.rows("SELECT * FROM recall_ledger")
    assert not store.rows("SELECT * FROM turns")
    for row in run["probes"]:
        by_cond = {o["condition"]: o for o in row["outputs"]}
        assert set(by_cond) == {"summary", "flat", "lifecycle", "plain"}
        assert by_cond["lifecycle"]["cards"] == by_cond["plain"]["cards"]
        assert set(row["retrieval"]["fade_ablation"]) == {"smooth", "binary"}
        for output in row["outputs"]:
            assert len(output["context"].encode()) == output["context_bytes"] <= CONTEXT_BYTES
    query = run["probes"][-1]
    choices = query["retrieval"]["fade_ablation"]
    assert choices["smooth"] == choices["binary"]  # 显式追问不应因概率淡出而丢失
    assert any(m["recalled_from_archive"] and "白切鸡" in m["source_quote"]
               for item in query["outputs"] if item["condition"] == "lifecycle" for m in item["cards"])
    run["source"] = trajectory["sessions"]
    blind = blind_text([run])
    assert all(text in blind for text in inputs)
    assert not any(t in blind for t in ("context_bytes", "lifecycle", "归档回溯", "策略", "检验是否"))


def test_call_limit_precedes_transport(tmp_path):
    provider = CappedProvider(Settings(tmp_path), Store(tmp_path / "test.sqlite3"), tmp_path / "log", 0)
    with pytest.raises(RuntimeError, match="达到上限"):
        provider.complete("w", "r", "reply", [], {"provider": "api"})
    with pytest.raises(RuntimeError, match="达到上限"):
        provider.embed("w", "r", ["hi"], {"provider": "api", "embedding_model": "model"})
    assert not (tmp_path / "log").exists()


def test_lifecycle_only_replays_preference_and_uses_no_summary(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "experiments" / "companion_trajectories.json"
    trajectory = json.loads(fixture.read_text(encoding="utf-8"))["trajectories"][1]
    store = Store(tmp_path / "lifecycle.sqlite3")
    provider = CappedProvider(Settings(tmp_path), store, tmp_path / "attempts.log", 0)
    monkeypatch.setattr(provider, "summarize", lambda *args: pytest.fail("unexpected summary"))
    run = run_trajectory(store, provider, trajectory, {"provider": "demo"}, lifecycle_only=True)
    assert [len(row["outputs"]) for row in run["probes"]] == [1, 1, 1]
    assert run["habit_steps"][1]["decisions"][0]["mode"] == "tentative"
    assert run["habit_steps"][2]["decisions"][0]["mode"] == "confirmed"
    assert "先被倾听" in run["probes"][0]["outputs"][0]["context"]


def test_summary_budget_includes_only_actual_newlines():
    assert fit_text("甲乙", 6) == "甲乙"
    assert fit_text("甲\n乙", 6) == "甲"
    assert fit_text("甲\n乙", 7) == "甲\n乙"


def test_only_mention_rule_differs_and_no_answers_enter_other_prompts(tmp_path, monkeypatch):
    fixture = Path(__file__).resolve().parents[1] / "experiments" / "mention_pairs.json"
    store = Store(tmp_path / "mention.sqlite3")
    provider = CappedProvider(Settings(tmp_path), store, tmp_path / "log", 0)
    calls = []

    def capture(wid, rid, stage, messages, config):
        assert stage == "reply" and len(messages) == 2
        assert "private reply" not in str(messages)
        calls.append(messages)
        return "private reply"

    monkeypatch.setattr(provider, "complete", capture)
    for trajectory in json.loads(fixture.read_text(encoding="utf8"))["trajectories"]:
        result = mention_trial(store, provider, trajectory, {"provider": "api"})
        for row in result["probes"]:
            a, b = row["outputs"]
            assert a["context"] == b["context"] and a["rule"] != b["rule"]
            assert a["common_prompt"] == b["common_prompt"]
            assert row["name"] not in a["common_prompt"]
            assert row["query"] not in a["context"]
    assert len(calls) == 18
    for first, second in zip(calls[::2], calls[1::2]):
        assert first[-1] == second[-1]
        assert first[0]["content"] != second[0]["content"]
    assert not store.rows("SELECT * FROM messages")


def test_unseen_library_example_uses_same_records_across_both_fade_rules(tmp_path):
    store = Store(tmp_path / "library.sqlite3")
    wid = store.create_workspace("reading", "lifecycle")["id"]
    sid = store.create_session(wid)["id"]
    message_id = uid()
    original = "今天去纸飞机书屋办了借书卡。"
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                   (message_id, wid, sid, "user", original, store.now(wid), uid()))
    engine = MemoryEngine(store)
    ids, warnings = engine.ingest(wid, message_id, [Candidate(
        content="办了借阅证。", key="reading-day", importance=0.25, evidence_quote=original,
    )], embeddings=[[1., 0.]])
    assert not warnings
    engine.maintain(wid, 7)
    _, report = prepare_conditions(engine, wid, "想再去办一张借阅证。", [1., 0.], "", "first")
    assert report["fade_ablation"]["binary"] == ids
    # 只比较同一张卡的两种筛选。后续探针不能成为来源或改写历史。
    outcomes = set()
    for seed in range(16):
        _, report = prepare_conditions(engine, wid, "想再去办一张借阅证。", [1., 0.], "", str(seed))
        outcomes.add(bool(report["fade_ablation"]["smooth"]))
    assert outcomes == {False, True}
    engine.maintain(wid, 23)
    casual, _ = prepare_conditions(engine, wid, "我今天想去办借书卡。", [0., 1.], "", "casual")
    assert not casual["lifecycle"][1]
    recall, _ = prepare_conditions(engine, wid, "你还记得我在哪里办的借书卡吗？", [0., 1.], "", "recall")
    text, cards = recall["lifecycle"]
    assert original in text and cards[0]["recalled_from_archive"]
    assert store.one("SELECT COUNT(*) AS n FROM memory_sources")["n"] == 1
    assert engine.get(wid, ids[0])["retrieval_count"] == 0
