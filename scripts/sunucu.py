"""Local OpenAI-compatible MLX server with the settings measured in this project.

baslat / durdur / durum manage a background process. calistir is that process.
"""

import argparse, copy, json, os, re, signal, subprocess, sys, time, urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
STATE = BASE / ".run/sunucu.json"
LOG = BASE / ".run/sunucu.log"
DEFAULT, FAST = "gemma-4-12B-NVFP4", "gemma-4-E4B-mixed"
STEP = 512
CACHE_BYTES = 1_500_000_000
DRAFTS = dict.fromkeys(  # Used when the folder is there.
    ["gemma-4-12B-NVFP4", "gemma-4-12B-it-5bit", "gemma-4-12B-it-6bit", "gemma-4-12B-it-OptiQ-4bit"], "gemma-4-12B-it-assistant"
)
SPLIT_FROM = 512  # Tokens before the last line that make a separate cache entry worthwhile.


def local_models():
    return sorted(p.parent.name for p in MODELS.glob("*/REVISION"))


def resolve(name):
    """Accept only models that are already on disk, so a wrong name never starts a download."""
    folder = MODELS / Path(name).name
    if not (folder / "REVISION").exists():
        raise ValueError(f"Bilinmeyen model: {name}. Yerel modeller: {', '.join(local_models())}")
    return str(folder)


def split_at(prompt, start, prefix, least=SPLIT_FROM):
    """Index where prompt stops matching prefix, or None when the shared part is too short."""
    n = next((i for i, (a, b) in enumerate(zip(prompt, prefix)) if a != b), min(len(prompt), len(prefix)))
    return n if n - start >= least and n < len(prompt) else None


BARE = re.compile(r"""([{,]\s*\w+:)\s*(?!<\|"\|>|["{\[\d-]|(?:true|false|null)\s*[,}])'?(.*?)'?(?=,\s*\w+:|}$)""", re.S)


def quote_bare(call):
    """Gemma sometimes leaves the quotes off a text argument: call:read_file{path:a.csv}."""
    return BARE.sub(lambda m: f'{m[1]}<|"|>{m[2].strip()}<|"|>', call.strip())


def forgiving(parser):
    """Parse as mlx-lm does. Only a call it rejects is repaired and tried once more."""

    def parse(text, tools=None):
        try:
            return parser(text, tools)
        except ValueError:
            return parser(quote_bare(text), tools)

    return parse


def serve(args):
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import gc, logging
    import mlx.core as mx
    import mlx_lm.server as srv
    from mlx_lm.generate import GenerationResponse, maybe_quantize_kv_cache, wired_limit
    from mlx_lm.models.cache import KVCache, RotatingKVCache
    from nvfp4_scale import attach
    from taslak import Drafter
    from tahmin import BLOCK, COPY_BLOCK, HISTORY, PromptCache, SlidingCache, can_rewind, generate, rewindable

    plain_load = srv.load

    def load(path, *a, **k):
        result = plain_load(path, *a, **k)
        attach(result[0], Path(path))
        if result[1]._tool_parser and "gemma" in Path(path).name:
            result[1]._tool_parser = forgiving(result[1]._tool_parser)
        return result

    class Provider(srv.ModelProvider):
        drafter, ready, packing = None, False, None

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path != "default_model":
                # Resolve first. The parent drops the current model before it finds out a name is wrong.
                model_path = resolve(model_path)
            return super().load(model_path, adapter_path, draft_model_path)

        def reset(self):
            super().reset()
            self.drafter, self.ready, self.packing = None, False, None

        def _load(self, model_path, adapter_path=None, draft_model_path=None):
            super()._load(model_path, adapter_path, draft_model_path)
            folder = MODELS / DRAFTS.get(Path(model_path).name, "-")
            if (folder / "SOURCE").exists() and not args.tahminsiz:
                if Path(model_path).name == DEFAULT and not adapter_path:
                    from verify_ops import install_when_idle

                    self.packing = install_when_idle(self.model, metal=True)
                    self.pack_seconds = 0.0
                self.drafter = Drafter(self.model, folder, bits=4)
            self.ready = True

    class Idle(Exception):
        pass

    class Stopped(Exception):
        pass

    class Tap:
        """Pass the reply through and remember its context, to notice a client that left."""

        def __init__(self, queue):
            self.queue, self.ctx = queue, None

        def put(self, x):
            if isinstance(x, srv.GenerationContext):
                self.ctx = x
            self.queue.put(x)

    plain_stream = srv.stream_generate

    class Generator(srv.ResponseGenerator):
        used = 0.0

        def _is_batchable(self, _):
            return False  # One request at a time, see stream() below.

        def _serve_single(self, request, stream):
            self.greedy = request[2].sampling.temperature == 0
            self.tap, srv.stream_generate = Tap(request[0]), self.stream
            super()._serve_single((self.tap, *request[1:]), stream)
            self.used = time.monotonic()

        def stream(self, model, tokenizer, prompt, stream, prompt_cache, max_tokens, sampler, prefill_step_size, **k):
            """Prefill with a cache entry per segment, then generate with prompt lookup where possible."""
            full, segments = self.parts
            cache, done, embedded = prompt_cache, len(full) - len(prompt), k["input_embeddings"] is not None
            simple = all(type(c) in (KVCache, RotatingKVCache, SlidingCache) for c in cache)
            lookup = not (args.tahminsiz or embedded or k["logits_processors"] or k["kv_bits"]) and simple
            if lookup:
                cache[:] = rewindable(cache)
                if done == len(full):
                    # The whole prompt is cached. Take one token back, the model needs input.
                    for c in cache:
                        c.trim(1)
                    done -= 1
            with mx.stream(stream), wired_limit(model, [stream]):
                ends = [sum(map(len, segments[: i + 1])) for i in range(len(segments))]
                # Places later prompts may branch off from. The final cache can be rewound to the
                # recent ones, so a copy is only made just before one gets out of reach.
                marks = sorted({n for n in [self.system, *ends] if 0 < n < len(full)})

                def save(ahead):
                    while marks and cache[0].offset + ahead - marks[0] > HISTORY:
                        n, back = marks.pop(0), cache[0].offset
                        if not self.prompt_cache.has(key, full[:n]) and can_rewind(cache, back - n):
                            snapshot = copy.deepcopy(cache)
                            for c in snapshot:
                                c.trim(back - n)
                            self.prompt_cache.insert_cache(key, full[:n], snapshot)

                key = self.model_provider.model_key
                for stop in [len(full) - 1] if lookup else [min(n, len(full) - 1) for n in ends]:
                    if embedded or stop <= done:
                        continue
                    while done < stop:
                        n = min(STEP, stop - done)
                        if lookup:
                            save(n)
                        model(mx.array(full[done : done + n])[None], cache=cache)
                        maybe_quantize_kv_cache(cache, k["quantized_kv_start"], k["kv_group_size"], k["kv_bits"])
                        mx.eval([c.state for c in cache])
                        mx.clear_cache()
                        done += n
                        self.tap.put((done, len(full)))
                        if self.tap.ctx._should_stop:
                            raise Stopped("client left")
                    if not lookup and stop < len(full) - 1:
                        self.prompt_cache.insert_cache(key, full[:done], copy.deepcopy(cache))
                if not lookup:
                    rest = prompt if embedded else full[done:]
                    yield from plain_stream(
                        model, tokenizer, rest, max_tokens, stream=stream, prompt_cache=cache, sampler=sampler, prefill_step_size=STEP, **k
                    )
                    return
                detokenizer, start, stats = tokenizer.detokenizer, time.perf_counter(), {}
                # Wider passes change the number of random draws in sampled requests.
                wide = self.greedy and self.model_provider.drafter is not None and max_tokens >= COPY_BLOCK
                for n, (token, logprobs) in enumerate(
                    generate(
                        model,
                        full[done:],
                        cache,
                        max_tokens,
                        sampler,
                        context=full,
                        stats=stats,
                        drafter=self.model_provider.drafter,
                        wide_copy=wide,
                    ),
                    1,
                ):
                    save(COPY_BLOCK if wide else BLOCK)
                    reason = "stop" if token in tokenizer.eos_token_ids else "length" if n == max_tokens else None
                    if reason != "stop":
                        detokenizer.add_token(token)
                    if reason:
                        detokenizer.finalize()
                        logging.info(f"{n} tokens in {time.perf_counter() - start:.2f} s, {stats}")
                    tps = n / (time.perf_counter() - start)
                    yield GenerationResponse(
                        detokenizer.last_segment, token, logprobs, False, len(prompt), 0.0, n, tps, 0.0, reason
                    )
                    if reason:
                        return

        def _next_request(self, timeout=None):
            request = super()._next_request(timeout)
            # A timeout is only passed while nothing is being generated.
            if request is not None or timeout is None:
                self.used = time.monotonic()
            elif args.bosta and time.monotonic() - self.used > args.bosta * 60:
                raise Idle
            elif self.model_provider.packing is not None and self.requests.empty():
                # Repack between requests on the generation thread. A busy
                # server keeps using the original layers until a quiet period.
                provider = self.model_provider
                start = time.perf_counter()
                try:
                    next(provider.packing)
                except StopIteration as done:
                    provider.packing = None
                    if done.value:
                        mx.clear_cache()
                        logging.info("Packed Gemma projections in %.3f s of idle time", provider.pack_seconds)
                except (ValueError, RuntimeError, MemoryError):
                    # Original projections stay usable if packing cannot finish.
                    provider.packing = None
                    logging.exception("Skipping projection packing")
                finally:
                    provider.pack_seconds += time.perf_counter() - start
            return request

        def _run_generate(self):
            try:
                while not self._stop:
                    self.used = time.monotonic()
                    try:
                        self._generate()
                        return
                    except Idle:
                        pass
                    self.model_provider.reset()
                    self.prompt_cache.trim_to(n_sequences=0)
                    gc.collect()
                    mx.clear_cache()
                    logging.info(f"Idle, model released. MLX active {mx.get_active_memory() / 2**30:.2f} GiB")
                    while not self._stop and self.requests.empty():
                        time.sleep(0.05)
            except Exception as e:
                logging.exception(f"generation thread died: {e}")
                self._generation_failed = True

        def _tokenize(self, tokenizer, request, a):
            last = request.messages[-1] if request.request_type == "chat" else {}
            text = last.get("content") if last.get("role") == "user" else None
            prompt, segments, types, state, vision = super()._tokenize(tokenizer, request, a)
            # Gemma's sliding-window cache cannot be rewound, so a long text followed by a new
            # question only hits the cache if the text itself was stored as its own segment.
            if isinstance(text, str) and "\n" in text.strip() and "user" in types and len(prompt) > SPLIT_FROM:
                i = types.index("user")
                start = sum(map(len, segments[:i]))
                extra = dict(self.model_provider.cli_args.chat_template_args)
                extra.update(a.chat_template_kwargs or {})
                head = request.messages[:-1] + [{**last, "content": text.rstrip().rpartition("\n")[0]}]
                prefix = tokenizer.apply_chat_template(
                    head, add_generation_prompt=True, tools=request.tools, tokenize=True, **extra
                )
                at = split_at(prompt, start, prefix)
                if at and at < start + len(segments[i]):
                    segments[i : i + 1] = [prompt[start:at], prompt[at : start + len(segments[i])]]
                    types[i : i + 1] = ["user", "user"]
            self.parts, self.system = (prompt[:], segments), 0
            first = request.messages[:1] if request.request_type == "chat" else []
            if vision is None and first and first[0]["role"] == "system":
                # Where the fixed instructions and tools end, also when a tool result comes last.
                extra = dict(self.model_provider.cli_args.chat_template_args)
                extra.update(a.chat_template_kwargs or {})
                fixed = tokenizer.apply_chat_template(
                    first + [{"role": "user", "content": ""}],
                    add_generation_prompt=False,
                    tools=request.tools,
                    tokenize=True,
                    **extra,
                )
                self.system = split_at(prompt, 0, fixed, 1) or 0
            return prompt, segments, types, state, vision

    def reply(handler, data):
        handler._set_completion_headers(200)
        handler.end_headers()
        handler.wfile.write(json.dumps(data).encode())
        handler.wfile.flush()

    def models(self):
        reply(self, {"object": "list", "data": [dict(id=m, object="model", created=self.created) for m in local_models()]})

    def health(self):
        g = self.response_generator
        key = g.model_provider.model_key
        path = g.model_provider._model_map.get(key[0], key[0]) if key else None
        reply(
            self,
            dict(
                status="ok" if g.is_healthy else "unavailable",
                model=Path(path).name if path and g.model_provider.ready else None,
                active_gib=round(mx.get_active_memory() / 2**30, 2),
                cache_gib=round(g.prompt_cache.nbytes / 2**30, 2) if g.is_healthy else None,
            ),
        )

    srv.LRUPromptCache = lambda size: PromptCache(size, CACHE_BYTES)
    srv.load, srv.ModelProvider, srv.ResponseGenerator = load, Provider, Generator
    srv.APIHandler.handle_models_request, srv.APIHandler.handle_health_check = models, health
    sys.argv = [
        "mlx_lm.server",
        *("--model", resolve(args.model), "--host", "127.0.0.1", "--port", str(args.port)),
        *("--prefill-step-size", str(STEP), "--prompt-cache-size", "12", "--prompt-cache-bytes", str(CACHE_BYTES)),
        # One person, 16 GB: serve requests one after another instead of batching them.
        *("--decode-concurrency", "1", "--prompt-concurrency", "1", "--max-tokens", "1024"),
        *("--chat-template-args", '{"enable_thinking": false}'),
        *("--allowed-origins", "http://localhost,http://127.0.0.1"),
    ]
    srv.main()


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def running():
    """The recorded process, only if that pid is still our server."""
    try:
        state = json.loads(STATE.read_text())
        command = subprocess.run(["ps", "-o", "command=", "-p", str(state["pid"])], capture_output=True, text=True).stdout
    except (OSError, ValueError, KeyError):
        return None
    return state if "sunucu.py calistir" in command else None


def start(args):
    if state := running():
        sys.exit(f"Sunucu zaten çalışıyor (port {state['port']}). Değiştirmek için önce durdur.")
    from bench import mem

    resolve(args.model)
    if mem()["pressure"] >= 4:
        sys.exit("Sistem kritik bellek baskısı bildiriyor. Birkaç uygulamayı kapatıp yeniden dene.")
    if health(args.port):
        sys.exit(f"{args.port} portunu başka bir sunucu kullanıyor. --port ile başka bir port seç.")
    STATE.parent.mkdir(exist_ok=True)
    command = [sys.executable, "sunucu.py", "calistir", "--model", args.model, "--port", str(args.port), "--bosta", str(args.bosta)]
    command += ["--tahminsiz"] * args.tahminsiz
    with LOG.open("w") as log:
        process = subprocess.Popen(command, cwd=BASE, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    STATE.write_text(json.dumps(dict(pid=process.pid, port=args.port)))
    for _ in range(240):
        if process.poll() is not None:
            STATE.unlink(missing_ok=True)
            sys.exit("Sunucu başlamadı:\n" + "\n".join(LOG.read_text().splitlines()[-8:]))
        if (h := health(args.port)) and h["model"]:
            print(f"Hazır: {h['model']} · http://127.0.0.1:{args.port}/v1")
            return
        time.sleep(0.25)
    sys.exit(f"Model 60 saniyede yüklenmedi. Kayıt: {LOG}")


def stop(_):
    state = running()
    if not state:
        STATE.unlink(missing_ok=True)
        print("Çalışan sunucu yok.")
        return
    os.kill(state["pid"], signal.SIGTERM)
    for _ in range(50):
        if not running():
            break
        time.sleep(0.1)
    else:
        sys.exit("Sunucu kapanmadı.")
    STATE.unlink(missing_ok=True)
    print("Sunucu durduruldu.")


def status(_):
    state = running()
    h = state and health(state["port"])
    if not h:
        print("Sunucu yanıt vermiyor." if state else "Sunucu kapalı.")
        return
    model = h["model"] or "yok (boşta, ilk istekte yüklenir)"
    print(f"http://127.0.0.1:{state['port']}/v1 · bellekteki model: {model}")
    print(f"MLX belleği {h['active_gib']} GiB, bunun önbelleği {h['cache_gib']} GiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="bilig sunucu")
    sub = p.add_subparsers(dest="command", required=True)
    for name, f in [("baslat", start), ("calistir", serve), ("durdur", stop), ("durum", status)]:
        s = sub.add_parser(name)
        s.set_defaults(run=f)
        if f in (start, serve):
            s.add_argument("--model", default=DEFAULT, help="models/ altındaki klasör adı")
            s.add_argument("--hizli", action="store_const", const=FAST, dest="model", help="Gemma E4B")
            s.add_argument("--port", type=int, default=8090)
            s.add_argument("--tahminsiz", action="store_true", help="Tahminli üretimi kapat (ölçüm için)")
            s.add_argument("--bosta", type=float, default=15, help="Bu kadar dakika istek gelmezse modeli bellekten çıkar. 0: hiç")
    args = p.parse_args()
    try:
        args.run(args)
    except ValueError as e:
        sys.exit(str(e))
