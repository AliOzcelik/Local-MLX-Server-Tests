"""Offline text inference through mlx-lm, plus the shared Bilig benchmark adapter."""

import os

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import argparse, copy, datetime, gc, json, re, threading, time
from contextlib import nullcontext
from pathlib import Path
from importlib.metadata import version
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.generate import maybe_quantize_kv_cache, wired_limit
from bench import BASE, run_task, mem, append, shell
from cases import suite, TOOLS, case
from fetch_mlx import ROOT
from nvfp4_scale import attach


def schema_data(tok):
    from lmformatenforcer import TokenEnforcerTokenizerData

    tk = tok.backend_tokenizer
    vocab = tk.get_vocab()
    specials = set(tok.all_special_ids) | set(tok.eos_token_ids)
    tokens = []
    space = tk.encode("a", add_special_tokens=False).ids[-1:]
    for idx in vocab.values():
        if idx in specials:
            continue
        raw = tk.decode([idx], skip_special_tokens=False)
        if not raw or "\ufffd" in raw:
            continue
        text = tk.decode(space + [idx], skip_special_tokens=False)[1:]
        if text:
            tokens.append((idx, text, len(text) > len(raw)))
    return TokenEnforcerTokenizerData(
        tokens,
        lambda ids: tk.decode(ids, skip_special_tokens=False),
        list(tok.eos_token_ids),
        False,
        max(vocab.values()) + 1,
    )


def schema_processor(data, schema):
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer

    enforcer = TokenEnforcer(data, JsonSchemaParser(schema))

    def constrain(ids, logits):
        allowed = enforcer.get_allowed_tokens(ids.tolist()).allowed_tokens
        idx = mx.array(allowed, dtype=mx.int32)
        masked = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        masked[:, idx] = logits[:, idx]
        return masked

    return constrain


def parse_calls(tok, text):
    calls = []
    begin, end = tok.tool_call_start, tok.tool_call_end
    if begin and begin in text:
        for segment in text.split(begin)[1:]:
            content = segment.split(end)[0].strip()
            try:
                items = tok.tool_parser(content, TOOLS)
            except (TypeError, ValueError, KeyError, IndexError):
                items = {"name": "<parse-error>", "arguments": {}}
            for x in items if isinstance(items, list) else [items]:
                calls.append(dict(type="function", id=f"call_{len(calls)}", function=x))
        text = text.partition(begin)[0].strip()
    return text, calls


class Native:
    def __init__(self, path, step=2048, kv=None, cache=False):
        self.path = path
        self.step = step
        self.kv = kv
        self.cache = cache
        self.wired = True
        self.prefix = None
        self.grammar = None
        self.schema_ms = 0
        self.model, self.tok = load(str(path))
        attach(self.model, path)
        mx.eval(self.model.parameters())
        mx.synchronize()
        self.weights = mx.get_active_memory()

    def encode(self, hist, tools=False):
        if hist[-1]["role"] == "tool" and hist[-2].get("tool_calls"):
            hist = copy.deepcopy(hist)
            hist[-1].update(tool_call_id=hist[-2]["tool_calls"][0]["id"], name=hist[-1]["tool_name"])
        return list(
            self.tok.apply_chat_template(
                hist, add_generation_prompt=True, enable_thinking=False, tools=TOOLS if tools else None
            )
        )

    def cached(self, t, ids):
        # Snapshot only the invariant document, never a previous question or answer.
        if not self.cache or t["group"] != "long":
            self.prefix = None
            return None, 0
        if self.prefix is not None:
            saved, blocks = self.prefix
            if ids[: len(saved)] == saved:
                return copy.deepcopy(blocks), len(saved)
            self.prefix = None
        doc = t["prompt"].partition("\nSorgu:")[0]
        prefix = self.encode([dict(role="user", content=doc)])
        length = 0
        for a, b in zip(ids, prefix):
            if a != b:
                break
            length += 1
        if length < 16 or length >= len(ids):
            return None, 0
        blocks = make_prompt_cache(self.model)
        for i in range(0, length, self.step):
            x = mx.array(ids[i : min(length, i + self.step)])
            self.model(x[None], cache=blocks)
            maybe_quantize_kv_cache(blocks, 0, 64, self.kv)
            mx.eval([b.state for b in blocks])
            if self.wired:
                mx.clear_cache()
        self.prefix = (ids[:length], blocks)
        return copy.deepcopy(blocks), length

    def chat(self, _, t, hist):
        # mlx-lm only pins memory inside stream_generate. Cover our prefix pass too,
        # otherwise macOS can page the weights out while the document is processed.
        with wired_limit(self.model) if self.wired else nullcontext():
            return self.answer(t, hist)

    def answer(self, t, hist):
        start = time.perf_counter()

        def ms():
            return round((time.perf_counter() - start) * 1000, 2)

        ids = self.encode(hist, t["group"] == "agent")
        cap = t.get("cap") or (1024 if t["group"] == "coding" else 128)
        stream = t.get("stream")
        if len(ids) + cap > t.get("ctx", 4096):
            raise ValueError("Girdi + yanıt bağlamı aşıyor")
        hit = self.prefix is not None and ids[: len(self.prefix[0])] == self.prefix[0]
        cache, offset = self.cached(t, ids)
        cached = offset if hit else 0
        if cache is None:
            cache = make_prompt_cache(self.model)
        processors = None
        if "format" in t:
            if self.grammar is None:
                self.grammar = schema_data(self.tok)
                self.schema_ms = ms()
                start = time.perf_counter()
            processors = [schema_processor(self.grammar, t["format"])]
        text = ""
        first = tool = first_token = None
        # mlx-lm greedy sampling is the default. No hidden chain of thought requested.
        for r in stream_generate(
            self.model,
            self.tok,
            ids[offset:],
            max_tokens=cap,
            prefill_step_size=self.step,
            prompt_cache=cache,
            kv_bits=self.kv,
            quantized_kv_start=0,
            logits_processors=processors,
        ):
            if first_token is None:
                first_token = ms()
            text += r.text
            if stream:
                stream(r.text)
            if first is None and text.strip():
                first = ms()
            if tool is None and self.tok.tool_call_end and self.tok.tool_call_end in text:
                tool = ms()
        raw = text
        text, calls = parse_calls(self.tok, text) if t["group"] == "agent" else (text, [])
        if calls and not text:
            first = None
        if calls and tool is None:
            tool = ms()
        return dict(
            ms=ms(),
            first=first,
            tool=tool,
            text=text,
            raw=raw if raw != text else None,
            calls=calls,
            thinking=0,
            prompt_eval_count=len(ids),
            prompt_eval_cached_count=cached,
            prompt_eval_duration=round(first_token * 1e6),
            eval_count=r.generation_tokens,
            eval_duration=round(r.generation_tokens / max(r.generation_tps, 0.001) * 1e9),
            load_duration=0,
            done_reason=r.finish_reason,
            kv_bytes=sum(b.nbytes for b in cache),
            peak_bytes=mx.get_peak_memory(),
        )


def monitor(stop, stats):
    while not stop.wait(1):
        stats.append(mem())


def run(args):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("Metal GPU gerekli")
    if not re.fullmatch("[A-Za-z0-9_-]+(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)?", args.run):
        raise ValueError("run")
    path = ROOT / args.model
    revision = (path / "REVISION").read_text().strip()
    folder = BASE / "results" / args.run
    folder.mkdir(exist_ok=True, parents=True)
    mx.random.seed(42)
    baseline = mem()
    if baseline["pressure"] >= 4:
        raise RuntimeError("Kritik bellek baskısı")
    label = "Native " + args.model.replace("Qwen3.5-", "Qwen ").replace("gemma-4-", "Gemma ").replace(
        "-it-", " "
    ).replace("-", " ")
    if args.step <= 0:
        raise ValueError("step")
    if args.kv and args.model.startswith("gemma"):
        raise ValueError("Bu mlx-lm sürümü Gemma kayan pencereli KV katmanlarını sıkıştıramıyor.")
    if args.tune and (args.cache or args.kv or args.step != 2048):
        raise ValueError("Ayar taraması için yalnızca --tune kullan.")
    if args.smoke and args.run == "native":
        raise ValueError("Doğrulama için ayrı bir --run seç.")
    if args.kv:
        label += f" KV{args.kv}"
    if args.step != 2048:
        label += f" P{args.step}"
    if args.cache:
        label += " +prefix +wired"
    tests = list(suite())
    if args.smoke:
        tests = [
            t
            for t in tests
            if t["id"] in ("agent-4", "schema-0", "schema-2", "long-4096-0", "long-4096-1")
        ]
    else:
        tests = [
            case("repeat", i, "Sadece 1'den 30'a kadar tam sayıları virgülle ayırarak yaz.")
            for i in range(5)
        ] + tests
    file = folder / "raw.jsonl"
    done = set()
    if file.exists():
        for x in map(json.loads, file.read_text().splitlines()):
            if x["model"] == label:
                if x["digest"] != revision:
                    raise ValueError("Model sürümü değişti")
                if "error" not in x:
                    done.add(x["id"])
    tests = [t for t in tests if t["id"] not in done]
    if not tests and not args.tune:
        return
    header = dict(
        start=str(datetime.datetime.now()),
        version="MLX-LM " + version("mlx-lm"),
        mlx=version("mlx"),
        args=vars(args),
        power=shell("pmset", "-g", "batt"),
        mem=baseline,
        device=mx.device_info(),
        digest=revision,
    )
    append(folder / "sessions.jsonl", header)
    stats = []
    stop = threading.Event()
    th = threading.Thread(target=monitor, args=(stop, stats), daemon=True)
    th.start()
    print(label, baseline, flush=True)
    start = time.perf_counter()
    engine = Native(path, args.step, args.kv, args.cache)
    load_ms = round(1000 * (time.perf_counter() - start), 2)
    print(
        "load",
        load_ms,
        "tool parser",
        engine.tok.tool_call_start,
        "weight bytes",
        engine.weights,
        flush=True,
    )
    try:
        if args.tune:
            from tune_mlx import tune

            tune(engine, folder, label, args.tune)
            return
        for t in [case("cold", 0, "Sadece TAMAM yaz.")] + tests:
            if stats and stats[-1]["pressure"] >= 4:
                for _ in range(10):
                    if mem()["pressure"] < 4:
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError("Kritik bellek baskısı")
            row = dict(
                model=label, digest=revision, id=t["id"], group=t["group"], ctx=t.get("ctx", 4096)
            )
            if t["group"] == "cold":
                row["loaded"] = [{"size": engine.weights}]
            steps = run_task(None, t, engine.chat)
            z = steps[0]
            if t["group"] == "cold":
                z["load_duration"] = round(load_ms * 1e6)
                z["ms"] += load_ms
                if z["first"] is not None:
                    z["first"] += load_ms
            row["steps"] = steps
            if stats:
                row["mem"] = stats[-1]
            append(file, row)
            if t["id"] == "schema-4":
                engine.grammar = None
                gc.collect()
                mx.clear_cache()
            print(
                t["id"],
                round(z["ms"]),
                z["prompt_eval_count"],
                z["prompt_eval_cached_count"],
                z["text"][:45],
                z["calls"],
                flush=True,
            )
    finally:
        peak = mx.get_peak_memory()
        setup = engine.schema_ms
        del engine
        gc.collect()
        mx.clear_cache()
        stop.set()
        th.join()
        time.sleep(1)
        append(
            folder / "memory.jsonl",
            dict(
                model=label,
                start=baseline,
                end=mem(),
                mlx_peak=peak,
                schema_setup_ms=setup,
                peak_pressure=max([s["pressure"] for s in stats] or [0]),
                peak_swap=max([s["swap"] for s in stats] or [0]),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=[p.parent.name for p in ROOT.glob("*/REVISION")])
    p.add_argument("--run", default="native")
    p.add_argument("--step", type=int, choices=[256, 512, 1024, 2048], default=2048)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--kv", type=int, choices=[4, 8])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tune", nargs="?", const="settings", choices=["settings", "wired"])
    run(p.parse_args())
