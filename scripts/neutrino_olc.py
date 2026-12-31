"""The standard test for Neutrino-2, which only runs on its maker's own Metal engine, not on MLX.

    .venv/bin/python -B neutrino_olc.py [--adim kontrol motor belge sunucu mergen] [--dusunme]

The tasks, scoring and Mergen script are the ones every other model gets. Only the engine differs: Fermion's
server runs from .venv-fermion, offline, and macOS blocks every connection that leaves this Mac.
"""

import argparse, datetime, http.client, json, os, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import sunucu_olc
from bench import append, mem, run_task, shell
from cases import TOOLS, belge2, case, suite
from scoring import read, score
from standart import BASE, MERGEN, OUT, summarize, table

NAME, PORT = "Neutrino-2", 8090
HOME = BASE / ".run/fermion"
WEIGHTS = BASE / "models" / NAME / "neutrino-2-mac.weights"
STEPS = ["kontrol", "motor", "belge", "sunucu", "mergen"]
SMOKE = ("agent-4", "schema-0", "schema-2", "long-4096-0", "long-4096-1")


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    try:
        c.request("GET", path)
        return json.load(c.getresponse())
    finally:
        c.close()


class Server:
    """One fresh engine. The prompt cache on disk is emptied, so nothing is left from an earlier step."""

    def __init__(self, log, think=False):
        try:
            get("/health")
        except OSError:
            pass
        else:
            sys.exit(f"{PORT} portunda bir sunucu açık. İki model belleğe sığmaz.")
        cache = HOME / "onbellek"
        shutil.rmtree(cache, ignore_errors=True)
        env = dict(os.environ, HF_HUB_OFFLINE="1", FERMION_NO_UPDATE_CHECK="1", FERMION_NO_PREFIX_AUTOWARM="1",
                   FERMION_HOME=str(HOME), COLLIDER_PREFIX_CACHE_DIR=str(cache))  # fmt: skip
        command = ["sandbox-exec", "-f", str(HOME / "yerel.sb"), str(BASE / ".venv-fermion/bin/fermion"), "serve", "neutrino-2",
                   "--port", str(PORT), "--no-spec", "--effort", "medium" if think else "none"]  # fmt: skip
        env["FERMION_NEUTRINO2_MODEL"] = str(WEIGHTS)
        start = time.perf_counter()
        self.log = log.open("a")
        self.process = subprocess.Popen(command, cwd=HOME, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        while True:
            try:
                self.info = get("/health")
                break
            except (OSError, ValueError):
                if self.process.poll() is not None or time.perf_counter() - start > 180:
                    self.stop()
                    sys.exit(f"Fermion sunucusu başlamadı. Kayıt: {log}")
                time.sleep(0.2)
        self.load_ms = round((time.perf_counter() - start) * 1000, 2)
        self.peak = 0
        self.sample()

    def sample(self):
        s = get("/api/status")
        self.peak = max(self.peak, s["resident_gb"] * 1e9, s["phys_footprint_gb"] * 2**30)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


def chat(_, t, history):
    messages = []
    for m in history:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"], ensure_ascii=False))) for c in m["tool_calls"]]
            call = m["tool_calls"][0]["id"]
        if m["role"] == "tool":
            m.update(tool_call_id=call, name=m.pop("tool_name"))
        messages.append(m)
    cap = t.get("cap") or (1024 if t["group"] == "coding" else 128)
    data = dict(messages=messages, temperature=0, seed=42, max_tokens=cap, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False))  # fmt: skip
    if t["group"] == "agent":
        data["tools"] = TOOLS
    if "format" in t:
        data["response_format"] = dict(type="json_schema", json_schema=dict(name="yanit", schema=t["format"]))
    start = time.perf_counter()
    now = lambda: round((time.perf_counter() - start) * 1000, 2)
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    text, thinking, calls, first, tool, usage, stats, reason = "", "", [], None, None, {}, {}, None
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(data, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{r.status} {r.read().decode()[:300]}")
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            x = json.loads(line[6:])
            if "error" in x:
                raise RuntimeError(x["error"])
            usage = x.get("usage") or usage
            for choice in x.get("choices", []):
                d = choice["delta"]
                text += d.get("content") or ""
                thinking += d.get("reasoning_content") or ""
                for k in d.get("tool_calls") or []:
                    try:
                        arguments = json.loads(k["function"]["arguments"])
                    except ValueError:  # cut off by max_tokens
                        arguments = {}
                    calls.append(dict(type="function", id=k["id"], function=dict(name=k["function"]["name"], arguments=arguments)))
                first = first or (now() if text.strip() else None)
                tool = tool or (now() if calls else None)
                reason = choice.get("finish_reason") or reason
            stats = x.get("fermion_stats") or stats
    finally:
        c.close()
    n = usage["completion_tokens"]
    return dict(
        ms=now(), first=first, tool=tool, text=text.strip() if calls else text, calls=calls, thinking=len(thinking),
        prompt_eval_count=usage["prompt_tokens"], prompt_eval_cached_count=usage["prompt_tokens_details"]["cached_tokens"],
        prompt_eval_duration=round(stats["prefill_s"] * 1e9), eval_count=n,
        eval_duration=round(n / stats["decode_tok_s"] * 1e9) if stats.get("decode_tok_s") else None, done_reason=reason, stats=stats,
    )  # fmt: skip


def motor(folder, server, smoke=False):
    tests = [t for t in suite() if not smoke or t["id"] in SMOKE]
    if not smoke:
        tests = [case("repeat", i, "Sadece 1'den 30'a kadar tam sayıları virgülle ayırarak yaz.") for i in range(5)] + tests
    file, revision, before = folder / "raw.jsonl", (WEIGHTS.parent / "SURUM").read_text().strip(), mem()
    folder.mkdir(parents=True, exist_ok=True)
    file.unlink(missing_ok=True)
    append(folder / "sessions.jsonl", dict(start=str(datetime.datetime.now()), version="fermion-research " + server.info["version"],
           power=shell("pmset", "-g", "batt"), mem=before, server=server.info, digest=revision))  # fmt: skip
    stats = [before]
    for t in [case("cold", 0, "Sadece TAMAM yaz.")] + tests:
        row = dict(model=NAME, digest=revision, id=t["id"], group=t["group"], ctx=t.get("ctx", 4096))
        row["steps"] = steps = run_task(None, t, chat)
        if t["group"] == "cold":
            row["loaded"] = [dict(size=WEIGHTS.stat().st_size)]
            steps[0]["ms"] += server.load_ms
        stats.append(mem())
        row["mem"] = stats[-1]
        if stats[-1]["pressure"] >= 4:
            sys.exit("Kritik bellek baskısı")
        server.sample()
        append(file, row)
        z = steps[0]
        print(t["id"], round(z["ms"]), z["prompt_eval_count"], z["prompt_eval_cached_count"], z["text"][:45].replace("\n", " "), z["calls"], flush=True)
    append(folder / "memory.jsonl", dict(model=NAME, start=before, end=mem(), mlx_peak=server.peak,
           peak_pressure=max(s["pressure"] for s in stats), peak_swap=max(s["swap"] for s in stats)))  # fmt: skip


def belge(folder, server):
    from belge import answer
    from verify_belge import passed

    args, rows = SimpleNamespace(baglam=8192, yanit=512), []
    for i, (kind, q, patterns, reference) in enumerate(belge2.QUESTIONS):
        r = answer(SimpleNamespace(chat=chat), belge2.DOCUMENT, q, args)
        ok = passed(r["text"], patterns) and not r["cut"]
        rows.append(dict(id=i + 1, kind=kind, question=q, reference=reference, ok=ok, **r))
        print(i + 1, "✓" if ok else "✗", kind, "|", reference, "|", r["text"].replace("\n", " ")[:230], "|", r["calcs"], f"{r['ms']:.0f} ms", flush=True)
    server.sample()
    out = dict(model=NAME, set="yeni", answers=rows, peak_bytes=server.peak, mem=mem())
    (folder / f"hesap-yeni-{NAME}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


def call(folder, name, *command):
    start = time.perf_counter()
    with (folder / f"{name}.log").open("w") as log:
        code = subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{name}: {'tamam' if not code else 'hata'} · {time.perf_counter() - start:.0f} sn", flush=True)
    if code:
        sys.exit(f"{name}.log dosyasına bak")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adim", nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--dusunme", action="store_true", help="Yalnızca Mergen, düşünme açık")
    p.add_argument("--ozet", action="store_true")
    a = p.parse_args()
    folder = OUT / (NAME + ("-dusunme" if a.dusunme else ""))
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "adimlar.json"
    done = json.loads(state.read_text()) if state.exists() else {}
    for step in [] if a.ozet else [s for s in STEPS if s in a.adim and (s == "mergen" or not a.dusunme)]:
        start = time.perf_counter()
        server = Server(folder / "sunucu-gunlugu.log", a.dusunme)
        try:
            if step == "kontrol":
                check = folder.with_name(folder.name + "-kontrol")
                motor(check, server, smoke=True)
                rows = [r for r in read(check / "raw.jsonl") if r["group"] != "cold"]
                right = sum(score(r, {})["score"] for r in rows)
                print(f"kontrol: {right:.0f}/{len(rows)} doğru", flush=True)
                if not right:
                    sys.exit("Model temel kontrolden geçmedi.")
            elif step == "sunucu":
                # Not a separate process: chat() above also reads a tool call that max_tokens cut in half.
                sunucu_olc.main("sunucu", NAME, chat, ["repeat", "fast", "agent", "coding", "long", "talk", "write"], folder)
            elif step == "mergen":
                script = [str(MERGEN), "-B", "mergen_olc.py", "mlx", "--model", NAME, "--cikti", str(folder)]
                think = ["--dusunme"] if a.dusunme else []
                for i in "12":
                    call(folder, f"mergen-{i}", *script, *think, "--n", "118", f"--ek=-{i}")
                    if think:
                        (folder / f"mlx-dusunme-{i}.json").rename(folder / f"mlx-{i}.json")
                call(folder, "mergen-hafiza", *script, *think, "--hafiza")
            else:
                dict(motor=motor, belge=belge)[step](folder, server)
        finally:
            server.stop()
        done[step] = "tamam, düşünme açık (diğer adımlar düşünme açık çalıştırılmadı)" if a.dusunme else "tamam"
        state.write_text(json.dumps(done, ensure_ascii=False, indent=1))
        print(f"{step}: tamam · {time.perf_counter() - start:.0f} sn", flush=True)
    result = summarize(NAME, folder)
    (folder / "ozet.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    notes = "\n".join(f"- {k}: {v}" for k, v in done.items())
    (folder / "OZET.md").write_text(f"# {folder.name}\n\nSürüm: `{(WEIGHTS.parent / 'SURUM').read_text().strip()}`\n\n{notes}\n\n{table([result])}")
    print(table([result]))


if __name__ == "__main__":
    main()
