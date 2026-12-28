"""用同一份合成历史做四路配对回放。默认离线，不改写旧报告或用户数据库。

--live 允许选择的真实接口消耗额度。每轮结果在独立目录，blind.md 用于盲读，
audit.json 包含对照标签与实际提供的上下文，禁止交给盲读者。
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yuyi import __version__
from yuyi.config import Settings
from yuyi.memory import CONTEXT_BYTES, MemoryEngine, is_explicit_recall_query, pack, pack_reply, relevance
from yuyi.persona import PERSONA_VERSIONS, MENTION_POLICIES, build_v2_messages, strip_accidental_tags
from yuyi.provider import Provider
from yuyi.service import fit_text
from yuyi.store import Store, uid

CONDITIONS = {
    "summary": "有界摘要快照",
    "flat": "无淡化检索，同样的分栏格式",
    "lifecycle": "生命周期，分栏且隐藏印象细节",
    "plain": "同一批生命周期卡，完整展示且不分栏",
}


class CappedProvider(Provider):
    """各阶段共用计数，失败的尝试也计入。只在显式 --live 时请求。"""
    def __init__(self, settings, store, journal, max_calls):
        super().__init__(settings, store)
        self.journal = journal
        self.max_calls = max_calls
        self.count = 0

    def reserve(self, stage):
        if self.count >= self.max_calls:
            raise RuntimeError(f"达到上限 {self.max_calls} 次，已停止，未发出下一次请求。")
        self.count += 1
        with self.journal.open("a", encoding="utf-8") as log:
            print(stage, file=log)
        print(f"  {self.count}/{self.max_calls} {stage}", flush=True)

    def complete(self, workspace_id, request_id, stage, messages, config, json_output=False):
        self.reserve(stage)
        return super().complete(workspace_id, request_id, stage, messages, config, json_output)

    def complete_message(self, workspace_id, request_id, stage, messages, config, *, tools=None, tool_choice=None):
        self.reserve(stage)
        return super().complete_message(workspace_id, request_id, stage, messages, config, tools=tools, tool_choice=tool_choice)

    def embed(self, workspace_id, request_id, texts, config):
        if texts and config["provider"] == "api" and config.get("embedding_model", "").strip():
            self.reserve("embed")
        return super().embed(workspace_id, request_id, texts, config)


def build_history(store, wid, engine, provider, sessions, config, *, include_summary=True):
    """每个历史原话只抽一次。没有模拟助手回复、测题、预期答案或未来话轮。"""
    warnings, habit_steps = [], []
    for spec in sessions:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (spec["day"], wid))
        sid = store.create_session(wid, spec["title"])["id"]
        recent = []
        for text in spec["messages"]:
            known = [{k: m[k] for k in ("id", "kind", "memory_key", "content", "status")}
                     for m in engine.list(wid) if m["status"] in {"active", "archived"}]
            result = provider.extract(wid, uid(), text, recent, known, config)
            mid, at = uid(), store.now(wid)
            with store.connect() as db:
                db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, wid, sid, "user", text, at, uid()))
            step = {"day": spec["day"], "model_keys": [c.key for c in result.memories if c.kind == "habit"]}
            _, rejected = engine.ingest(wid, mid, result.memories, auto_confirm=True, habit_report=step)
            habit_steps.append(step)
            warnings.extend(rejected)
            recent.append({"role": "user", "content": text})
    base = [m for m in engine.list(wid) if m["status"] == "active"]
    base.sort(key=lambda m: (m["kind"] == "habit", m["importance"], m["updated_at"]), reverse=True)
    _, bounded = pack(base, budget=18000)
    summary = fit_text(provider.summarize(wid, uid(), bounded, config)) if include_summary and bounded else ""
    for topic, episodes in engine.find_consolidation_candidates(wid):
        item = provider.consolidate(wid, uid(), topic, episodes, config)
        engine.save_consolidation(wid, topic, episodes, item)
    # 只批量嵌入历史，提问另算，不能将测题带进历史构建。
    records = [m for m in engine.list(wid) if m["status"] == "active"]
    texts = [(m["content"] + " " + m["interaction_note"]).rstrip() for m in records]
    vectors = provider.embed(wid, uid(), texts, config)
    if vectors:
        with store.connect() as db:
            db.executemany("UPDATE memories SET embedding_json=? WHERE id=? AND workspace_id=?",
                           [(json.dumps(vec), m["id"], wid) for m, vec in zip(records, vectors, strict=True)])
    return summary, warnings, habit_steps


def flat_cards(engine, wid, query, vector):
    """基础检索只忽略时间与巩固，沿用相同的相关性算法和分栏提示。"""
    records = [m for m in engine.list(wid) if m["status"] in {"active", "archived"}
               and m["kind"] in {"habit", "episode", "fact"}]
    if is_explicit_recall_query(query):
        engine.attach_recall_quotes(wid, records)
    for card in records:
        card["relevance"] = relevance(query, card, vector)
    ordered = sorted((m for m in records if m["relevance"] >= 0.13),
                     key=lambda m: m["relevance"], reverse=True)
    return pack_reply(ordered, query=query)


def plain_context(records):
    # 保持与分栏组相同的卡片集合。若任一组超预算，双方都放弃同一条末位候选。
    return "\n".join("- " + (m.get("source_quote") or m["content"]) for m in records)


def prepare_conditions(engine, wid, query, vector, summary, seed, smooth=True):
    detail = {}
    # 同一批卡、同一时点和向量，仅切换是否平滑淡出。比较检索结果，不重复请求回复模型。
    modes = {}
    for name, draw_seed in (("smooth", seed), ("binary", None)):
        selected_mode = (name == "smooth") == smooth
        modes[name] = engine.retrieve(
            wid, query, query_embedding=vector, episode_admission_seed=draw_seed,
            report=detail if selected_mode else None, for_reply=True, record_usage=False,
        )
    detail["fade_ablation"] = {name: [m["id"] for m in selection] for name, (_, selection) in modes.items()}
    context, cards = modes["smooth" if smooth else "binary"]
    while len(plain_context(cards).encode()) > CONTEXT_BYTES:
        context, cards = pack_reply(cards[:-1], query=query)
    detail["paired_count"] = len(cards)
    variants = {
        "summary": (summary, []),
        "flat": flat_cards(engine, wid, query, vector),
        "lifecycle": (context, cards),
        "plain": (plain_context(cards), cards),
    }
    return variants, detail


def usage(store, wid):
    return store.rows("""
        SELECT stage, model, COUNT(*) AS calls, SUM(success) AS succeeded,
               SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
               ROUND(SUM(latency_ms), 1) AS elapsed_ms
        FROM llm_calls WHERE workspace_id=? GROUP BY stage, model ORDER BY stage
    """, (wid,))


def run_trajectory(store, provider, traj, config, seed=42, smooth=True, *, lifecycle_only=False):
    wid = store.create_workspace(traj["id"], "lifecycle")["id"]
    engine = MemoryEngine(store)
    store.now = lambda space: (datetime(2026, 1, 1, 12) + timedelta(days=store.workspace(space)["clock_days"])).isoformat()
    summary, warnings, habit_steps = build_history(
        store, wid, engine, provider, traj["sessions"], config, include_summary=not lifecycle_only
    )
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (traj["advance_to_day"], wid))
    engine.maintain(wid)
    cards = engine.list(wid)
    history = [{"id": m["id"], "kind": m["kind"], "status": m["status"], "content": m["content"],
                "strength": m["strength"], "importance": m["importance"], "habit_mode": m["habit_mode"],
                "key": m["memory_key"]} for m in cards]
    build_cost = usage(store, wid)
    probes = traj["probes"]
    queries = [p["query"] for p in probes]
    vectors = provider.embed(wid, uid(), queries, config) or [None] * len(queries)
    results = []
    for index, (query, vector) in enumerate(zip(queries, vectors, strict=True)):
        key = f"{seed}:{traj['id']}:{index}"
        variants, report = prepare_conditions(engine, wid, query, vector, summary, key, smooth)
        order = ["lifecycle"] if lifecycle_only else list(CONDITIONS)
        random.Random(key).shuffle(order)
        outputs = []
        for label, cond in zip("ABCD"[:len(order)], order, strict=True):
            context, selected = variants[cond]
            if len(context.encode()) > CONTEXT_BYTES:
                raise ValueError("记忆提示超预算")
            rid = hashlib.sha256(f"{key}:{cond}".encode()).hexdigest()[:24]
            # 所有探针不写入消息，使用相同模型、人格和空的短期窗口。只观测长期记忆。
            reply = provider.reply(wid, rid, query, [], context, selected, config)
            meta = provider.pop_reply_meta(rid)
            cost = store.rows("""SELECT stage,input_tokens,output_tokens,latency_ms,success FROM llm_calls
                                  WHERE workspace_id=? AND request_id=? ORDER BY rowid""", (wid, rid))
            selected_info = [{k: m.get(k) for k in ("id", "kind", "relevance", "source_quote",
                             "recalled_from_archive", "admission_probability")} for m in selected]
            outputs.append({"label": label, "condition": cond, "context_bytes": len(context.encode()),
                            "cards": selected_info, "context": context, "reply": reply, "calls": cost,
                            "persona_version": meta.get("persona_version"), "rewritten": meta.get("rewritten")})
        results.append({"query": query, "name": probes[index]["name"], "retrieval": report, "outputs": outputs})
    return {"trajectory": traj["id"], "day": traj["advance_to_day"], "history": history, "warnings": warnings,
            "build_usage": build_cost, "total_usage": usage(store, wid), "habit_steps": habit_steps, "probes": results}


def mention_trial(store, provider, traj, config, seed=42):
    """对照只改一条提及规则。历史原话在读取问题前冻结，不用检索、二次改写或预期答案。"""
    wid = store.create_workspace(traj["id"], "none")["id"]
    context = "\n".join(f"第 {s['day']} 天，用户说「{t}」" for s in traj["sessions"] for t in s["messages"])
    if not context or len(context.encode()) > CONTEXT_BYTES:
        raise ValueError("配对实验要求完整且非空的背景")
    results = []
    for i, probe in enumerate(traj["probes"]):
        query = probe["query"]
        order = list(MENTION_POLICIES)
        random.Random(f"{seed}:{traj['id']}:{i}").shuffle(order)
        outputs = []
        for label, policy in zip("AB", order, strict=True):
            messages = build_v2_messages(query, [], context, mention_policy=policy)
            prompt = messages[0]["content"]
            rule = MENTION_POLICIES[policy]
            if prompt.count(rule) != 1:
                raise ValueError("无法唯一定位实验规则")
            common = prompt.replace(rule, "[policy]")
            if outputs and outputs[0]["common_prompt"] != common:
                raise ValueError("两组除提及规则外的提示不一致")
            outputs.append({"label": label, "condition": policy, "rule": rule, "common_prompt": common,
                            "context": context, "messages": messages})
        for output in outputs:
            messages = output.pop("messages")
            if config["provider"] == "api":
                raw = provider.complete(wid, uid(), "reply", messages, config)
                output["reply"] = strip_accidental_tags(raw)
        results.append({"query": query, "name": probe["name"], "outputs": outputs})
    return {"trajectory": traj["id"], "total_usage": usage(store, wid), "probes": results}


def blind_text(runs):
    lines = ["# 对话盲读", "", "每题独立。先看给定历史，再选你愿意接着聊的版本。可并列，也可都不选。", ""]
    for i, run in enumerate(runs, 1):
        lines.append(f"## 历史 {i}")
        for session in run["source"]:
            lines.extend(f"- 第 {session['day']} 天 · {text}" for text in session["messages"])
        for j, row in enumerate(run["probes"], 1):
            lines += ["", f"### {i}.{j}　{row['query']}", ""]
            for candidate in row["outputs"]:
                lines += [f"**{candidate['label']}**　{candidate['reply']}", ""]
            lines += ["我的选择 ____　哪句有依据 / 哪句多余 ____", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="只使用本机已配置的模型处理公开合成轨迹，可能产生费用")
    parser.add_argument("--study", choices=("memory", "mention", "lifecycle"), default="memory",
                        help="memory 比较四种记忆策略，mention 固定原话只比较提及规则，lifecycle 只跑生命周期")
    parser.add_argument("--max-calls", type=int, default=60, help="全部模型请求的总次数上限，包括失败尝试")
    parser.add_argument("--persona", choices=PERSONA_VERSIONS)
    parser.add_argument("--temperature", help="0 到 2 或 default")
    parser.add_argument("--episode-fade", choices=("smooth", "binary"), default="smooth")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="新的输出目录，拒绝覆盖已有报告")
    args = parser.parse_args()
    mention = args.study == "mention"
    filename = "mention_pairs.json" if mention else "companion_trajectories.json"
    raw = (ROOT / "experiments" / filename).read_bytes()
    fixture = json.loads(raw)
    mode = "live" if args.live else "offline"
    target = args.output or (ROOT / "artifacts" / f"replay-{mode}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    with tempfile.TemporaryDirectory() as temp:
        settings = Settings() if args.live else Settings(temp)
        config = settings.snapshot()
        if not args.live:
            config.update(provider="demo", embedding_model="")
        elif config["provider"] != "api" or not config.get("model"):
            parser.error("请在本地设置中配置真实对话模型，或去掉 --live。")
        if args.persona:
            config["persona_mode"] = args.persona
        if mention:
            if args.persona == "v1_calm":
                parser.error("提及规则对照仅使用固定 V2 人格")
            config.update(persona_mode="v2_banter", embedding_model="")
        if args.temperature is not None:
            value = None if args.temperature.lower() in {"none", "default", "null"} else float(args.temperature)
            if value is not None and not 0 <= value <= 2:
                parser.error("temperature 超出范围")
            config["temperature"] = value
        target.mkdir(parents=True, exist_ok=False)
        print(target, flush=True)
        store = Store(Path(temp) / "replay.sqlite3")
        provider = CappedProvider(settings, store, target / "attempts.log", args.max_calls if args.live else 0)
        meta = {"version": __version__, "mode": mode, "study": args.study, "seed": args.seed,
                "episode_fade": None if mention else args.episode_fade,
                "fixture_sha256": hashlib.sha256(raw).hexdigest(), "budget_bytes": CONTEXT_BYTES,
                "model": config["model"] if args.live else "demo", "embedding": config["embedding_model"],
                "temperature": config["temperature"], "persona": config["persona_mode"],
                "persona_version": PERSONA_VERSIONS[config["persona_mode"]],
                "conditions": MENTION_POLICIES if mention else CONDITIONS,
                "scope": "每条轨迹仅构建一次。探针只比较长期记忆，不包含连续轮次冷却、时间轴和可选模块。",
                "runs": []}
        if mention:
            meta["scope"] = "同一段原话与提问，只变动一条提及规则。独立生成首稿，不含检索和改写。"
        elif args.study == "lifecycle":
            meta["conditions"] = {"lifecycle": CONDITIONS["lifecycle"]}
        for traj in fixture["trajectories"]:
            if mention:
                run = mention_trial(store, provider, traj, config, args.seed)
            else:
                run = run_trajectory(store, provider, traj, config, args.seed, args.episode_fade == "smooth",
                                     lifecycle_only=args.study == "lifecycle")
            run["source"] = [{"day": s["day"], "messages": s["messages"]} for s in traj["sessions"]]
            meta["runs"].append(run)
            (target / "audit.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            print(traj["id"], len(run["probes"]), "个问题",
                  dict(Counter(m["status"] for m in run.get("history", []))), flush=True)
        if args.live:
            (target / "blind.md").write_text(blind_text(meta["runs"]), encoding="utf-8")
        else:
            print("规则演示只检查上下文和流程，不用规则回复评价自然度。")
        print(f"完成，尝试请求 {provider.count} 次。详见 {target / 'audit.json'}")


if __name__ == "__main__":
    main()
