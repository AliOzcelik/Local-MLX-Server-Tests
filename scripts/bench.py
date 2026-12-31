"""Local, sequential Ollama benchmark. No pulls, generated code execution or real tools."""

import argparse, datetime, http.client, json, re, subprocess, time, threading
from pathlib import Path
from cases import MODELS, TOOLS, case, suite

BASE = Path(__file__).resolve().parent


def api(path, data=None):
    c = http.client.HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        c.request(
            "GET" if data is None else "POST",
            "/api/" + path,
            json.dumps(data, ensure_ascii=False).encode() if data is not None else None,
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(str(r.status) + " " + r.read().decode()[:500])
        if path == "chat":
            for line in r:
                if line.strip():
                    yield json.loads(line)
        else:
            yield json.load(r)
    finally:
        c.close()


def get(*args):
    return next(api(*args))


def shell(*args):
    return subprocess.check_output(args, text=True).strip()


def mem():
    swap, pressure = shell(
        "sysctl", "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level"
    ).splitlines()
    return dict(swap=float(re.search(r"used =\s*([0-9.]+)M", swap)[1]), pressure=int(pressure))


def loaded():
    return [
        {k: m.get(k) for k in ("name", "size", "size_vram", "context_length", "digest")}
        for m in get("ps")["models"]
    ]


def chat(model, t, history):
    opts = dict(
        temperature=0,
        seed=42,
        num_predict=1024 if t["group"] == "coding" else 128,
        num_ctx=t.get("ctx", 4096),
    )
    data = dict(model=model, messages=history, options=opts, stream=True, think=False, keep_alive="3m")
    if t["group"] == "agent":
        data["tools"] = TOOLS
    if "format" in t:
        data["format"] = t["format"]
    start = time.perf_counter()
    text = ""
    calls = []
    first = tool = None
    thinking = 0
    last = {}
    for r in api("chat", data):
        if r.get("error"):
            raise RuntimeError(r["error"])
        msg = r.get("message", {})
        text += msg.get("content", "")
        thinking += len(msg.get("thinking", ""))
        calls.extend(msg.get("tool_calls", []))
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        if first is None and text.strip():
            first = elapsed
        if tool is None and calls:
            tool = elapsed
        if r.get("done"):
            last = r
    if not last:
        raise RuntimeError("Eksik akış")
    return dict(
        ms=round((time.perf_counter() - start) * 1000, 2),
        first=first,
        tool=tool,
        text=text,
        calls=calls,
        thinking=thinking,
        **{
            k: last.get(k)
            for k in (
                "prompt_eval_count",
                "prompt_eval_cached_count",
                "prompt_eval_duration",
                "eval_count",
                "eval_duration",
                "load_duration",
                "done_reason",
            )
        }
    )


def run_task(model, t, request=chat):
    msgs = [dict(role=r, content=c) for r, c in t.get("history", [])]
    if t.get("system"):
        msgs.insert(0, dict(role="system", content=t["system"]))
    msgs.append(dict(role="user", content=t["prompt"]))
    steps = [request(model, t, msgs)]
    if t["group"] == "agent" and t["expected"] == ["pil", "sicaklik"]:
        calls = steps[0]["calls"]
        if (
            len(calls) == 1
            and calls[0].get("function", {}).get("name") == "pil"
            and calls[0]["function"].get("arguments") == {"cihaz": "samruk"}
        ):
            msgs.extend(
                [
                    dict(role="assistant", content=steps[0]["text"], tool_calls=calls),
                    dict(role="tool", tool_name="pil", content='{"pil":18}'),
                ]
            )
            steps.append(request(model, t, msgs))
    return steps


def sample(stop, series):
    while not stop.wait(1):
        try:
            x = mem()
            x["rss_kib"] = sum(
                int(s.split()[0])
                for s in shell("ps", "-axo", "rss=,comm=").splitlines()
                if "llama-server" in s.lower()
                or "ollama" in s.lower()
                and ("runner" in s.lower() or s.lower().endswith("ollama"))
            )
            series.append(x)
        except Exception:
            pass


def append(file, obj):
    with file.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--run", default=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--groups", nargs="+", choices=sorted({t["group"] for t in suite()}))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        p.error("run")
    out = BASE / "results" / args.run
    out.mkdir(exist_ok=True, parents=True)
    file = out / "raw.jsonl"
    prior = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
    done = {(x["model"], x["id"]) for x in prior if "error" not in x}
    tags = {m["name"]: m["digest"] for m in get("tags")["models"]}
    if any(x["model"] in args.models and tags.get(x["model"]) != x["digest"] for x in prior):
        p.error("Model değişmiş. Yeni bir --run adı kullan.")
    if args.smoke and prior:
        p.error("Doğrulama için boş bir --run dizini kullan.")
    tests = list(suite())
    if args.groups:
        tests = [t for t in tests if t["group"] in args.groups]
    if args.smoke:
        tests = [
            t
            for t in tests
            if t["id"] in ("fast-0", "agent-4", "schema-0", "long-4096-0", "long-8192-0")
        ]
    else:
        tests[0:0] = list(
            case("repeat", i, "Sadece 1'den 30'a kadar tam sayıları virgülle ayırarak yaz.")
            for i in range(5)
        )
    append(
        out / "sessions.jsonl",
        dict(
            start=str(datetime.datetime.now()),
            version=get("version"),
            power=shell("pmset", "-g", "batt"),
            mem=mem(),
            args=vars(args),
        ),
    )
    print(out, flush=True)
    for model in args.models:
        pending = [t for t in tests if (model, t["id"]) not in done]
        if not pending:
            continue
        if model not in tags:
            print("Yerel etiket bulunamadı", model)
            continue
        if loaded():
            raise SystemExit("Önceden yüklenmiş model var. Başka oturuma müdahale edilmedi.")
        baseline = mem()
        if baseline["pressure"] >= 4:
            raise SystemExit("Kritik bellek baskısı")
        print(model, baseline, flush=True)
        samples = []
        stop = threading.Event()
        th = threading.Thread(target=sample, args=(stop, samples), daemon=True)
        th.start()
        nerr = 0
        ctx = 0
        try:
            warm = case("cold", 0, "Sadece TAMAM yaz.", ctx=pending[0].get("ctx", 4096))
            for t in [warm] + pending:
                if samples and samples[-1]["pressure"] >= 4:
                    for _ in range(12):
                        if mem()["pressure"] < 4:
                            break
                        time.sleep(1)
                    else:
                        break
                if (
                    t.get("ctx", 4096) > ctx
                    and t.get("ctx", 4096) > 4096
                    and mem()["pressure"] > 1
                    and mem()["swap"] > baseline["swap"] + 1024
                ):
                    print("Bellek baskısı", model)
                    break
                row = dict(
                    model=model, digest=tags[model], id=t["id"], group=t["group"], ctx=t.get("ctx", 4096)
                )
                mark = len(samples)
                try:
                    row["steps"] = run_task(model, t)
                    if ctx != row["ctx"] or t["group"] == "long":
                        row["loaded"] = loaded()
                        ctx = row["ctx"]
                    nerr = 0
                except Exception as e:
                    row["error"] = str(e)
                    nerr += 1
                ss = samples[mark:] or samples[-1:]
                if ss:
                    row["mem"] = dict(
                        swap=ss[-1]["swap"],
                        pressure=max(s["pressure"] for s in ss),
                        rss_kib=max(s["rss_kib"] for s in ss),
                    )
                append(file, row)
                z = row.get("steps", [{}])[0]
                print(
                    t["id"],
                    z.get("ms"),
                    z.get("prompt_eval_count"),
                    z.get("eval_count"),
                    row.get("error", z.get("text", "")[:40]),
                    flush=True,
                )
                if nerr >= 3:
                    break
        finally:
            stop.set()
            th.join()
            if any(m["name"] == model for m in loaded()):
                get("generate", dict(model=model, keep_alive=0, stream=False))
                for i in range(60):
                    if not loaded():
                        break
                    time.sleep(0.5)
            time.sleep(2)
            append(
                out / "memory.jsonl",
                dict(
                    model=model,
                    start=baseline,
                    end=mem(),
                    peak_rss_kib=max([s["rss_kib"] for s in samples] or [0]),
                    peak_pressure=max([s["pressure"] for s in samples] or [0]),
                    peak_swap=max([s["swap"] for s in samples] or [0]),
                ),
            )


if __name__ == "__main__":
    main()
