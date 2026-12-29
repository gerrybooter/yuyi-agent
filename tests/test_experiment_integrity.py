"""Control checks on the actual pair of model inputs, not preference scores."""
import pytest

from scripts.compare_holistic import SharedBudget, run_ablation, run_strategy
from yuyi.models import HolisticLookupPlan
from yuyi.provider import Provider
from yuyi.store import uid, utcnow


def fixture():
    return {
        "sessions": [{"day": 0, "title": "first", "messages": ["喜欢周三出门骑车。"]}],
        "advance_to_day": 1,
        "probes": [
            {"id": "day", "name": "开放", "query": "周三咱们干点什么？"},
            {"id": "no", "name": "不提", "query": "给点建议", "history_mode": "no_past_mention"},
            {"id": "only", "name": "仅当前", "query": "讲讲边界", "history_mode": "current_only"},
        ],
    }


CFG = dict(provider="demo", persona_mode="v2_banter", temperature=0.7, embedding_model="",
           proactive_enabled=False, digital_life_enabled=False, sync_holistic_review=True)


@pytest.mark.parametrize("mode", ["notes", "mention"])
def test_single_variable_replay_with_live_cards_and_explicit_controls(tmp_path, mode):
    result = run_ablation(mode, fixture(), CFG, tmp_path, 41, SharedBudget(0))
    first, second = [result["runs"][label]["probes"] for label in result["conditions"]]
    for run in (first, second):
        assert run[1]["mention_policy"] == "no_past_mention"
        assert run[2]["context"] == ""
    assert result["comparisons"][0]["intervention_applied"]
    assert not result["comparisons"][2]["intervention_applied"]
    if mode == "notes":
        assert "【底层记忆卡片参考】" not in second[0]["context"]
        assert "【①" in first[0]["context"] and "【①" not in second[0]["context"]
        assert result["comparisons"][0]["prompt_equal_except_notes"]
    else:
        assert first[0]["mention_policy"] == "free"
        assert second[0]["mention_policy"] == "restrained"
        assert not result["comparisons"][1]["intervention_applied"]


def test_warning_and_lookup_failure_counted_once_for_shared_ablation(tmp_path):
    class Simulated(Provider):
        def __init__(self, settings, store, *args):
            super().__init__(settings, store)
            self.count = 0

        def decide_holistic_lookup(self, wid, rid, *args, **kwargs):
            self.log_failure(wid, rid, "holistic_lookup")
            return HolisticLookupPlan(need_lookup=False)

        def log_failure(self, wid, rid, stage):
            with self.store.connect() as db:
                db.execute("INSERT INTO llm_calls VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                           (uid(), wid, rid, stage, "api", "fake", 2, 0, 0, 0, utcnow()))

        def extract(self, wid, rid, *args, **kwargs):
            self.log_failure(wid, rid, "extract")
            return super().extract(wid, rid, *args, **kwargs)

    result = run_ablation("notes", fixture(), CFG, tmp_path, 42, SharedBudget(0),
                          provider_factory=Simulated)
    assert result["shared_summary"]["build_failed"] == 1
    assert result["shared_summary"]["lookup_failed"] == 1
    assert result["total_failed_calls"] == 2


@pytest.mark.parametrize("strategy", ["holistic", "lifecycle"])
def test_product_preserves_history_mode_and_profile_audit(tmp_path, strategy):
    f = fixture()
    f["sessions"][0]["messages"] = ["请帮我把推导一步一步讲清楚。", "你能举个例子吗？"]
    result = run_strategy(strategy, f, CFG, tmp_path, 42, SharedBudget(0))
    assert result["probes"][2]["context"] == ""
    assert result["probes"][2]["past_policy"] == "current_only"
    if strategy == "lifecycle":
        assert result["profile_snapshot"]
        assert all(x["basis"] in {"stated", "inferred", "pending", "previous"}
                   for x in result["profile_snapshot"])


def test_raw_observation_is_not_a_profile():
    from yuyi.profile import compose, observe
    raw = observe("请帮我举个例子讲讲。")
    assert raw
    with pytest.raises(ValueError, match="overview"):
        compose(raw, "推荐一本书吧")


@pytest.mark.parametrize("arguments", ["[]", "null", "not json", '{"queries":[null,2]}'])
def test_invalid_tool_payload_never_queries_memory(arguments):
    from yuyi.provider import ProviderError
    class InvalidTool(Provider):
        def complete_message(self, *args, **kwargs):
            return {"tool_calls": [{"function": {"name": "search_past_memory", "arguments": arguments}}]}
    with pytest.raises(ProviderError):
        InvalidTool(None, None).reply_with_tools("w", uid(), "回忆", [], "", [], {},
            tools=[], tool_executor=lambda *args: pytest.fail("unexpected lookup"))
