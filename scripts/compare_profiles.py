"""Compare card-only, user-message summary and evidence-backed profiles on frozen histories."""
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
from yuyi.memory import CONTEXT_BYTES, pack_reply
from yuyi.models import ChatInput
from yuyi.persona import format_familiarity_context
from yuyi.profile import SELF_VOICE, compose, overview
from yuyi.service import ChatService, fit_text
from yuyi.store import Store, uid


def replay(store, provider, config, history, fixture, seed):
    service = ChatService(store, provider, provider.settings)
    wid = store.create_workspace("synthetic", "lifecycle")["id"]
    store.now = lambda w: (datetime(2026, 1, 1, 12) + timedelta(days=store.workspace(w)["clock_days"])).isoformat()
    steps = []

    def learn(text, days):
        service.memory.maintain(wid, days)
        sid = store.create_session(wid)["id"]
        turn = service.chat(wid, sid, ChatInput(content=text, request_id=uid()), config_override=config)
        steps.append({"input": text, "observations": store.rows(
            """SELECT signal, scope, explicit, quote, origin FROM profile_signals s
               JOIN messages m ON m.id=s.message_id WHERE m.session_id=?""", (sid,)),
            "warnings": turn["debug"]["warnings"]})

    for i, text in enumerate(history):
        learn(text, 0 if not i else .5)
    service.memory.maintain(wid, 16)
    live = config["provider"] == "api"
    # 对照用用户原话做一次摘要，不含助手、测试问题、后续反馈或标准答案。
    summary = "\n".join(history)
    if live:
        summary = provider.complete(wid, uid(), "summary", [
            {"role": "system", "content": "用不超过150字概括用户聊过什么以及可能的偏好。保留不确定性，不猜未提供的个人事实。"},
            {"role": "user", "content": summary},
        ], config)
    summary = fit_text(summary)

    def probe(query, conditions):
        # 读取同一份历史。每道题都独立，不经 chat 写回或强化，不使用最近对话。
        impression = compose(overview(store, wid), query)
        block = impression["context"]
        _, hits = service.memory.retrieve(wid, query, for_reply=True, record_usage=False,
                                          episode_admission_seed=str(seed))
        budget = CONTEXT_BYTES - len(block.encode()) - (2 if block else 0)
        cards, selected = pack_reply(hits, budget, query=query)
        contexts = {"cards": cards, "summary": summary, "profile": "\n\n".join(filter(None, (block, cards)))}
        common = format_familiarity_context(service.memory.interaction_profile(wid)) + "\n" + SELF_VOICE
        outputs = []
        for label, key in zip("ABC", conditions):
            context = contexts[key]
            assert len(context.encode()) <= CONTEXT_BYTES
            row = {"label": label, "condition": key, "context": context}
            if live:
                rid = uid()
                row["reply"] = provider.reply(wid, rid, query, [], context, selected if key != "summary" else [],
                                              config, familiarity_text=common)
                row["meta"] = provider.pop_reply_meta(rid)
            outputs.append(row)
        return {"query": query, "profile": impression, "shared_card_count": len(selected), "outputs": outputs}

    order = ["cards", "summary", "profile"]
    random.Random(seed).shuffle(order)
    first = probe(fixture["question"], order)
    temporary = probe(fixture["temporary"], ["profile"])
    learn(fixture["correction"], 1)
    service.memory.maintain(wid, 16)
    followup = probe(fixture["followup"], ["profile"])
    return {"history": history, "steps": steps, "first": first, "temporary": temporary,
            "followup": followup, "usage": usage(store, wid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = (ROOT / "experiments/profile_transfer.json").read_bytes()
    fixture = json.loads(raw)
    target = args.output or ROOT / "artifacts" / f"transfer-{datetime.now():%Y%m%d-%H%M%S-%f}"
    target.mkdir(parents=True, exist_ok=False)
    print(target, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings() if args.live else Settings(tmp)
        config = settings.snapshot()
        if args.live and (config["provider"] != "api" or not config["model"]):
            parser.error("本机没有配置对话模型")
        config.update(provider="api" if args.live else "demo", persona_mode="v2_banter", temperature=.7,
                      embedding_model="", proactive_enabled=False, digital_life_enabled=False, llm_memory_selector=False)
        store = Store(Path(tmp) / "synthetic.sqlite3")
        provider = CappedProvider(settings, store, target / "attempts.log", args.max_calls if args.live else 0)
        result = {"version": __version__, "live": args.live, "model": config["model"] if args.live else "demo",
                  "temperature": config["temperature"], "seed": args.seed, "fixture": hashlib.sha256(raw).hexdigest(),
                  "summary_mode": "LLM" if args.live else "raw user text (offline only)", "runs": []}
        blind = ["# 第一次跨话题推荐", "仅比较首个独立问题。按自己愿意继续聊的程度选择，可并列。"]
        for i, history in enumerate(fixture["histories"]):
            run = replay(store, provider, config, history, fixture, args.seed + i)
            result["runs"].append(run)
            result["attempts"] = provider.count
            (target / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(i + 1, [run[k]["profile"]["reason"] for k in ("first", "temporary", "followup")], flush=True)
            if args.live:
                blind += [f"## 历史 {i+1}", *history, run["first"]["query"]]
                blind += [f"**{o['label']}**　{o['reply']}" for o in run["first"]["outputs"]]
                (target / "blind.md").write_text("\n\n".join(blind), encoding="utf-8")


if __name__ == "__main__":
    main()
