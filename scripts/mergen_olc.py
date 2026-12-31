"""Run Mergen's own tool-call cases against the MLX server and against Ollama.

    ~/Desktop/mergen/venv/bin/python -B mergen_olc.py mlx|ollama [--n 24] [--dusunme] [--yeni-sira] [--hafiza]

--yeni-sira sends the memory after the tools. --hafiza measures turns after a remembered fact changed.

Mergen's files are only read. Its keys are blanked before anything loads .env, tools that leave
this Mac are removed, databases are in memory, and the shared inference queue is a private one.
"""

import argparse, asyncio, json, os, statistics, sys, tempfile
from pathlib import Path

MERGEN = Path.home() / "Desktop/mergen"
OUT = Path(__file__).resolve().parent / "results/mergen"
ENGINES = {
    "mlx": ("mlx", "http://127.0.0.1:8090/v1", "gemma-4-12B-NVFP4"),
    "ollama": ("ollama", "http://127.0.0.1:11434/v1", "gemma4:12b-mlx"),
}
LOCAL = {
    "current_time", "calculator", "unit_convert", "remember", "forget", "add_note", "find_notes",
    "set_timer", "set_reminder", "list_alarms", "read_file", "write_file", "load_skill",
}  # fmt: skip


def quiet_env():
    """Existing variables win over .env, so an empty one keeps the real key out of this process."""
    for line in (MERGEN / ".env").read_text().splitlines():
        name = line.partition("=")[0].strip()
        if name.isidentifier():
            os.environ[name] = ""
    os.environ.update(CRAWLER_ENABLED="0", PROVIDER="mlx", MODEL_NAME="-", DISABLE_TELEMETRY="1")


def pick(cases, n):
    """The same n cases every time, spread over tools and levels."""
    cases = [c for c in cases if c.tool is None or c.tool in LOCAL]
    groups = {}
    for c in cases:
        groups.setdefault((c.tool or "", c.level), []).append(c)
    out, i = [], 0
    while len(out) < min(n, len(cases)):
        out += [g[i] for _, g in sorted(groups.items()) if i < len(g)]
        i += 1
    return out[:n]


async def memory_turns(ev, config, a):
    """First-token time of each turn of one chat, with and without a new fact before the turn."""
    from core.agent import Agent
    from core.alarms import Alarms
    from core.llm import LLMClient, ModelSlot
    from core.memory import MemoryStore, UserMemory
    from core.notes import NoteStore

    questions = ["Gökkuşağı neden oluşur?", "Bir haftada kaç gün var?", "Deniz neden tuzlu?", "Ay neden parlar?",
                 "Kediler neden mırlar?", "Kar nasıl oluşur?", "Yapraklar neden sararır?", "Rüzgar nasıl oluşur?"]
    rows = []
    for r in range(a.tur):
        llm, store, traces = LLMClient(config), MemoryStore(":memory:"), []
        tracer = type("T", (), dict(record_turn=lambda _, t: traces.append(t), record_compaction=lambda _, t: None))()
        for fact in ev.BACKGROUND_FACTS:
            store.add(fact, "user")
        web = ev.web_tools()
        tools = ev.ToolRegistry(ev.core_tools(ModelSlot(config), NoteStore(":memory:"), Alarms(":memory:"), store, web, Path(tempfile.mkdtemp())))
        agent = Agent(llm, tools, system_prompt=ev.system_prompt(web), memory=UserMemory(store, llm),
                      skills=ev.load_skills(web, strict=True), tracer=tracer, approve=ev.allow)
        await agent.ask("Merhaba")
        for i, q in enumerate(questions):
            # A number no earlier chat used, so nothing after the fact can come from an old cache.
            if changed := i % 2 == 0:
                store.add(f"The user's shelf {a.ek or 'x'}-{r}-{i} holds {os.getpid() + i} stamps.", "user")
            await agent.ask(q + " Tek cümleyle yanıtla.")
            c = traces[-1].model_calls[0]
            rows.append(dict(tur=r, i=i, changed=changed, ttft=c.ttft, prompt=c.prompt_tokens, cached=c.cached_tokens, s=traces[-1].duration))
            print(rows[-1], flush=True)
        await agent.aclose()
        await llm.aclose()
    for changed in (True, False):
        g = [x for x in rows if x["changed"] == changed]
        print("hafıza değişti" if changed else "hafıza aynı", len(g), "ilk token medyanı", round(statistics.median(x["ttft"] for x in g), 2),
              "yeniden okunan token medyanı", statistics.median(x["prompt"] - x["cached"] for x in g))
    return rows


async def main(a):
    quiet_env()
    os.chdir(MERGEN)
    sys.path.insert(0, str(MERGEN))
    import evals.tool_calls as ev
    from core.agent import ToolRegistry
    from core.llm import LLMConfig
    from core.llm.admission import shared_gate

    shared_gate.root = Path(tempfile.mkdtemp(prefix="bilig-gate-"))
    removed = set()

    def registry(tools, *r, **k):
        tools = list(tools)
        removed.update(t.name for t in tools if t.name not in LOCAL)
        return ToolRegistry([t for t in tools if t.name in LOCAL], *r, **k)

    ev.ToolRegistry = registry
    # Skills that bring tools could reach the real calendar, the screen or the network.
    all_skills = ev.load_skills
    ev.load_skills = lambda *r, **k: type(s := all_skills(*r, **k))(x for x in s if not x.tools)

    async def allow(call, tool):
        return getattr(tool, "name", None) in LOCAL

    ev.allow = allow
    traces, plain = [], ev.score

    def score(case, trace, files=None):
        traces.append(trace)
        return plain(case, trace, files)

    ev.score = score
    provider, url, model = ENGINES[a.motor]
    model = a.model or model
    extra = dict(think=True, max_tokens=1024) if a.dusunme else dict(think=False)
    a.cikti.mkdir(parents=True, exist_ok=True)
    config = LLMConfig(model=model, provider=provider, base_url=url, context_window=16384, memory_after_tools=a.yeni_sira, **extra)
    if a.hafiza:
        rows = await memory_turns(ev, config, a)
        (a.cikti / f"{a.motor}-hafiza{a.ek}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    cases = pick(ev.load_cases(), a.n)
    scores = await ev.run(config, cases, 1, None, 10.0)
    ev.summarize(scores, a.motor, 10.0)
    rows = []
    for s, t in zip(scores, traces):
        calls = [vars(c) if hasattr(c, "__dict__") else {k: getattr(c, k) for k in c.__slots__} for c in t.model_calls]
        rows.append(dict(prompt=s.case.prompt, tool=s.case.tool, level=s.case.level, tool_ok=s.tool_ok, args_ok=s.args_ok,
                         malformed=s.malformed, outcome=s.outcome, s=round(s.duration, 2), called=s.called, calls=calls))
    name = f"{a.motor}{'-dusunme' if a.dusunme else ''}{a.ek}.json"
    (a.cikti / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    print("çıkarılan araçlar:", sorted(removed))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("motor", choices=ENGINES)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--dusunme", action="store_true")
    p.add_argument("--model", help="Varsayılan yerine bu model")
    p.add_argument("--cikti", type=Path, default=OUT, help="Kayıt klasörü")
    p.add_argument("--yeni-sira", action="store_true")
    p.add_argument("--hafiza", action="store_true")
    p.add_argument("--tur", type=int, default=2)
    p.add_argument("--ek", default="")
    a = p.parse_args()
    a.cikti = a.cikti.resolve()  # main() changes to Mergen's folder
    asyncio.run(main(a))
