"""Adapter for llama-server's local OpenAI-compatible streaming endpoint."""

import copy, http.client, json, socket, subprocess, time
from pathlib import Path
from contextlib import contextmanager

TAG = "gemma4:12b-it-qat"
LABEL = TAG + " · llama.cpp"


def gguf():
    root = Path.home() / ".ollama/models"
    manifest = json.loads((root / "manifests/registry.ollama.ai/library/gemma4/12b-it-qat").read_text())
    layer = next(l for l in manifest["layers"] if l["mediaType"] == "application/vnd.ollama.image.model")
    path = root / "blobs" / layer["digest"].replace(":", "-")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF" or path.stat().st_size != layer["size"]:
            raise ValueError("GGUF")
    return path, layer["digest"]


@contextmanager
def server(folder):
    path, digest = gguf()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        "llama-server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        str(path),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        "8192",
        "-b",
        "1024",
        "-ub",
        "512",
        "-np",
        "1",
        "--reasoning",
        "off",
        "--jinja",
        "--offline",
        "--no-webui",
        "--alias",
        "bilig",
    ]
    with (folder / "llama-server.log").open("a") as log:
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            while time.perf_counter() - start < 90:
                if proc.poll() is not None:
                    raise RuntimeError("llama-server açılamadı. llama-server.log dosyasını kontrol et.")
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    c.close()
                time.sleep(0.25)
            else:
                raise TimeoutError("llama-server")
            yield port, digest, round(1000 * (time.perf_counter() - start), 2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def chat(port, t, history):
    messages = copy.deepcopy(history)
    for m in messages:
        for tc in m.get("tool_calls", []):
            tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"])
            tc["type"] = "function"
        if m["role"] == "tool":
            m["tool_call_id"] = messages[-2]["tool_calls"][0]["id"]
    data = dict(
        model="bilig",
        messages=messages,
        seed=42,
        temperature=0,
        stream=True,
        max_tokens=1024 if t["group"] == "coding" else 128,
        cache_prompt=True,
    )
    if t["group"] == "agent":
        from cases import TOOLS

        data["tools"] = TOOLS
    if "format" in t:
        data["response_format"] = dict(
            type="json_schema", json_schema=dict(name="result", strict=True, schema=t["format"])
        )
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    start = time.perf_counter()
    text = ""
    calls = {}
    first = tool = reason = None
    timings = {}
    thinking = 0
    try:
        c.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(data, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        resp = c.getresponse()
        if resp.status != 200:
            raise RuntimeError(resp.read().decode()[:500])
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            part = json.loads(line[5:])
            if "error" in part:
                raise RuntimeError(str(part["error"]))
            if part.get("timings"):
                timings = part["timings"]
            for choice in part.get("choices", []):
                msg = choice.get("delta", {})
                text += msg.get("content") or ""
                thinking += len(msg.get("reasoning_content") or "")
                elapsed = round(1000 * (time.perf_counter() - start), 2)
                if first is None and text.strip():
                    first = elapsed
                for tc in msg.get("tool_calls", []):
                    entry = calls.setdefault(
                        tc.get("index", 0), dict(id="", function=dict(name="", arguments=""))
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    for k in ("name", "arguments"):
                        entry["function"][k] += tc.get("function", {}).get(k) or ""
                    tool = elapsed
                reason = choice.get("finish_reason") or reason
    finally:
        c.close()
    for tc in calls.values():
        f = tc["function"]
        try:
            f["arguments"] = json.loads(f["arguments"])
        except ValueError:
            pass
    if not reason:
        raise RuntimeError("Eksik akış")
    return dict(
        ms=round(1000 * (time.perf_counter() - start), 2),
        first=first,
        tool=tool,
        text=text,
        calls=list(calls.values()),
        thinking=thinking,
        prompt_eval_count=timings.get("prompt_n", 0) + timings.get("cache_n", 0),
        prompt_eval_cached_count=timings.get("cache_n"),
        prompt_eval_duration=timings.get("prompt_ms", 0) * 1e6,
        eval_count=timings.get("predicted_n"),
        eval_duration=timings.get("predicted_ms", 0) * 1e6,
        load_duration=0,
        done_reason=reason,
    )


def main():
    import argparse, datetime, threading, re
    from bench import BASE, loaded, mem, sample, run_task, append, shell
    from cases import suite, case

    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    args = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        p.error("run")
    folder = BASE / "results" / args.run
    folder.mkdir(parents=True, exist_ok=True)
    if loaded() or mem()["pressure"] > 1:
        raise SystemExit("Başka model yüklü veya bellek baskısı var.")
    baseline = mem()
    tests = (
        [case("cold", 0, "Sadece TAMAM yaz.")]
        + [
            case("repeat", i, "Sadece 1'den 30'a kadar tam sayıları virgülle ayırarak yaz.")
            for i in range(5)
        ]
        + list(suite())
    )
    samples = []
    stop = threading.Event()
    th = threading.Thread(target=sample, args=(stop, samples), daemon=True)
    th.start()
    try:
        with server(folder) as (port, digest, startup):
            append(
                folder / "sessions.jsonl",
                dict(
                    start=str(datetime.datetime.now()),
                    version="llama.cpp " + shell_version(),
                    power=shell("pmset", "-g", "batt"),
                    mem=baseline,
                    startup_ms=startup,
                ),
            )
            for t in tests:
                if mem()["pressure"] >= 4:
                    time.sleep(5)
                    if mem()["pressure"] >= 4:
                        break
                row = dict(model=LABEL, digest=digest, id=t["id"], group=t["group"], ctx=8192)
                try:
                    row["steps"] = run_task(port, t, chat)
                    if t["group"] == "cold":
                        row["steps"][0]["ms"] += startup
                        row["steps"][0]["load_duration"] = startup * 1e6
                        if row["steps"][0]["first"] is not None:
                            row["steps"][0]["first"] += startup
                except Exception as exc:
                    row["error"] = str(exc)
                if samples:
                    row["mem"] = samples[-1]
                append(folder / "raw.jsonl", row)
                print(t["id"], row.get("error", row.get("steps", [{}])[0].get("ms")), flush=True)
                if t["group"] == "cold" and "error" in row:
                    break
    finally:
        stop.set()
        th.join()
        time.sleep(2)
        if samples:
            append(
                folder / "memory.jsonl",
                dict(
                    model=LABEL,
                    start=baseline,
                    end=mem(),
                    peak_rss_kib=max(s["rss_kib"] for s in samples),
                    peak_pressure=max(s["pressure"] for s in samples),
                    peak_swap=max(s["swap"] for s in samples),
                ),
            )


def shell_version():
    return (
        Path(subprocess.check_output(["which", "llama-server"], text=True).strip())
        .resolve()
        .parent.parent.name
    )


if __name__ == "__main__":
    main()
