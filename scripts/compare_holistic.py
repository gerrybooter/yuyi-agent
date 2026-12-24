"""同剧本、同模型、严格共享调用上限对比 v0.4.0（lifecycle）与 v0.5.1（holistic 整体认识协同）。

默认离线（0 费用，检查上下文分级、归档衰减、自主翻库与四块整体认识结构）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py
真实模型对照（使用公开无提示合成剧本，不触碰个人聊天库，严格共享总上限）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py --live --max-calls 84 --seed 42
"""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_strategies import CappedProvider, usage
from yuyi import __version__
from yuyi.config import Settings
from yuyi.models import ChatInput
from yuyi.service import ChatService
from yuyi.store import Store, uid


class SharedBudget:
    """严格跨策略、跨探针共享的全局请求上限计数器，确保总调用尝试绝不超过 --max-calls。"""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


class SharedCappedProvider(CappedProvider):
    def __init__(self, settings, store, journal: Path, budget: SharedBudget):
        super().__init__(settings, store, journal, budget.limit)
        self.budget = budget

    def reserve(self, stage: str) -> None:
        if self.budget.used >= self.budget.limit:
            raise RuntimeError(f"已达本次脚本共享调用上限 {self.budget.limit} 次。")
        self.budget.used += 1
        self.count += 1
        with self.journal.open("a", encoding="utf-8") as log:
            print(f"{self.budget.used}/{self.budget.limit} {stage}", file=log)
        print(f"  {self.budget.used}/{self.budget.limit} {stage}", flush=True)


def run_strategy(strategy: str, fixture: dict, config: dict, temp_dir: Path, seed: int, budget: SharedBudget) -> dict:
    store = Store(temp_dir / f"{strategy}.sqlite3")
    settings = Settings(temp_dir)
    provider = SharedCappedProvider(settings, store, temp_dir / f"{strategy}-attempts.log", budget)
    service = ChatService(store, provider, settings)
    ws = store.create_workspace(f"eval-{strategy}", strategy)
    wid = ws["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()

    run_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    for sess in fixture["sessions"]:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (sess["day"], wid))
        sid = store.create_session(wid, sess["title"])["id"]
        for msg in sess["messages"]:
            service.chat(wid, sid, ChatInput(content=msg, request_id=uid()), config_override=run_cfg)

    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (fixture["advance_to_day"], wid))
    archived_ids = service.memory.maintain(wid, 0)

    # After 95-day maintenance (cards archived!), run final holistic review so archived trivia naturally fades out of Block ④!
    if strategy == "holistic":
        service.review_holistic(wid, force=True, config_override=run_cfg)

    holistic_snapshot = service.holistic.get_state(wid) if strategy == "holistic" else None
    cards_snapshot = [
        {k: m[k] for k in ("id", "kind", "status", "content", "strength", "importance", "created_at")}
        for m in service.memory.list(wid)
    ]

    # Snapshot DB per probe so all probes remain strictly independent.
    base_db = temp_dir / f"{strategy}.sqlite3"
    probe_results = []
    probe_attempts = 0
    for idx, probe in enumerate(fixture["probes"]):
        probe_db = temp_dir / f"{strategy}-probe-{idx}.sqlite3"
        probe_db.write_bytes(base_db.read_bytes())
        p_store = Store(probe_db)
        p_store.now = lambda space_id: (origin + timedelta(days=p_store.workspace(space_id)["clock_days"])).isoformat()
        p_provider = SharedCappedProvider(settings, p_store, temp_dir / f"{strategy}-probe-{idx}.log", budget)
        p_service = ChatService(p_store, p_provider, settings)
        sid = p_store.create_session(wid, f"probe-{idx}")["id"]
        out = p_service.chat(
            wid, sid, ChatInput(content=probe["query"], request_id=f"probe-{seed}-{idx}-{strategy}"),
            config_override=run_cfg, skip_extract=True,
        )
        probe_attempts += p_provider.count
        probe_results.append({
            "id": probe["id"],
            "name": probe["name"],
            "query": probe["query"],
            "reply": out["message"]["content"],
            "context": out["debug"]["memory_context"],
            "memory_bytes": out["debug"]["memory_bytes"],
            "profile": out["debug"].get("profile"),
            "holistic": out["debug"].get("holistic"),
            "selected_count": len(out["debug"].get("selected_memories") or []),
            "warnings": out["debug"].get("warnings") or [],
        })

    return {
        "strategy": strategy,
        "attempts": provider.count + probe_attempts,
        "build_usage": usage(store, wid),
        "archived_on_maintain": archived_ids,
        "archived_card_count": sum(1 for c in cards_snapshot if c["status"] == "archived"),
        "active_card_count": sum(1 for c in cards_snapshot if c["status"] == "active"),
        "cards": cards_snapshot,
        "holistic_state": holistic_snapshot,
        "probes": probe_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=84)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixture", type=Path, default=ROOT / "experiments/holistic_eval.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    target = args.output or (ROOT / "artifacts" / f"holistic-{'live' if args.live else 'offline'}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    target.mkdir(parents=True, exist_ok=False)
    print(target, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings() if args.live else Settings(tmp_path)
        config = settings.snapshot()
        if args.live and (config["provider"] != "api" or not config["model"]):
            parser.error("请在本地设置中配置真实对话模型，或去掉 --live 跑离线检查。")
        config.update(
            provider="api" if args.live else "demo",
            persona_mode="v2_banter",
            temperature=0.7,
            embedding_model="",
            proactive_enabled=False,
            digital_life_enabled=False,
            llm_memory_selector=False,
            sync_holistic_review=True,
        )
        budget = SharedBudget(args.max_calls if args.live else 0)
        runs = {}
        for strat in ("lifecycle", "holistic"):
            runs[strat] = run_strategy(strat, fixture, config, tmp_path, args.seed, budget)
            print(
                f"{strat} attempts: {runs[strat]['attempts']} | "
                f"archived cards: {runs[strat]['archived_card_count']}/{len(runs[strat]['cards'])}",
                flush=True,
            )

        assert budget.used <= (args.max_calls if args.live else 0)
        result = {
            "version": __version__,
            "live": args.live,
            "model": config["model"] if args.live else "demo",
            "seed": args.seed,
            "max_calls": args.max_calls if args.live else 0,
            "fixture": str(args.fixture.relative_to(ROOT)) if args.fixture.is_relative_to(ROOT) else str(args.fixture),
            "fixture_sha256": hashlib.sha256(raw).hexdigest(),
            "total_attempts": budget.used,
            "runs": runs,
        }
        (target / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        blind_lines = [
            f"# v0.4.0（lifecycle）vs v{__version__}（holistic）无提示词泄露长周期盲读对比",
            "",
            "先阅读下方跨越 78 天的 12 段历史（第 95 天提问），再逐题选出更像“真正了解你、也有分寸的伙伴”的回答（可并列，也可都不选）。",
            "",
            "## 历史对话",
        ]
        for s in fixture["sessions"]:
            blind_lines.extend(f"- 第 {s['day']} 天：{m}" for m in s["messages"])
        blind_lines.append("")
        key_map = []
        rng = random.Random(args.seed)
        for idx, probe in enumerate(fixture["probes"]):
            order = ["lifecycle", "holistic"]
            rng.shuffle(order)
            blind_lines += [f"## 题目 {idx + 1}：{probe['query']}", ""]
            mapping = []
            for label, strat in zip("AB", order):
                p = runs[strat]["probes"][idx]
                blind_lines += [f"**{label}**　{p['reply']}", ""]
                mapping.append(f"{label}={strat}")
            key_map.append(f"- 题目 {idx + 1}（{probe['name']}）：{' ｜ '.join(mapping)}")
        (target / "blind.md").write_text("\n".join(blind_lines), encoding="utf-8")
        (target / "key.md").write_text("# 盲读答案对照\n\n" + "\n".join(key_map) + "\n", encoding="utf-8")
        print(f"完成，严格共享上限内合计尝试 {budget.used}/{result['max_calls']} 次。结果见 {target}")


if __name__ == "__main__":
    main()
