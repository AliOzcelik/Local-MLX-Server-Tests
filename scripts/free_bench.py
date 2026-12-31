"""Paired free-writing benchmark. Reuse prefill, alternate order and compare token IDs."""

import argparse, copy, json, time
import mlx.core as mx
from tahmin_olc import TASKS, Native, ROOT, wired_limit, make_prompt_cache
from taslak import Drafter, held, STOP, COST, DRAFT_COST
from tahmin import generate, rewindable
from mlx_lm.sample_utils import make_sampler

TASKS = dict(
    TASKS,
    longstory=("Yağmur, deniz, şehir, saat, liman, sokak, kuş, ağaç, ev, gökyüzü. " * 55)
    + "\nBu sözcüklerden esinlenerek kısa bir öykü yaz.",
    story="Karlı bir gecede son trenini kaçıran bir piyanist hakkında özgün bir öykü yaz.",
    scene="Write a vivid scene at a desert railway station just before a storm. Use dialogue.",
    essay="Explain to a teenager how we can estimate the age of a tree without cutting it down.",
    dialog="İki kardeş eski bir harita buluyor. Aralarında geçen doğal bir konuşma yaz.",
    advice="Give a new manager a short practical lesson about listening, with a concrete example.",
    garden="Bir apartman balkonunda küçük bir sebze bahçesi kurmayı adım adım anlat.",
)


class Trial(Drafter):
    def reference(self, token, at, cache, count):
        """The uncompiled implementation used before this experiment."""
        hidden = self.seen["hidden"][:, at : at + 1]
        shared = {t: held(cache[i]) for t, i in self.last.items()}
        out, chance, expected, best, keep = [], 1.0, 1.0, 1.0, 0
        for n in range(1, count + 1):
            embedded = self.text.embed_tokens(mx.array([[token]])) * self.text.embed_scale
            logits, hidden = self.net(mx.concatenate([embedded, hidden], axis=-1), shared, cache[0].offset)
            logits = logits[0, -1].astype(mx.float32)
            pick = mx.argmax(logits)
            sure = mx.exp(logits[pick] - mx.logsumexp(logits))
            mx.eval(pick, sure, hidden)
            token = pick.item()
            out.append(token)
            chance *= sure.item()
            expected += chance
            # Tokens gained per unit of time if the pass verified exactly these guesses.
            rate = expected / (COST.get(n + 1, COST[8]) + n * DRAFT_COST)
            if rate > best:
                best, keep = rate, n
            if chance < STOP:
                break
        return out[:keep]

    def step(self, token, hidden, shared, offset):
        x = self.text.embed_tokens(token) * self.text.embed_scale
        logits, h = self.net(mx.concatenate([x, hidden], axis=-1), shared, offset)
        logits = logits[0, -1].astype(mx.float32)
        pick = mx.argmax(logits)
        if self.variant in ("softmax", "both"):
            sure = mx.softmax(logits)[pick]
        else:
            sure = mx.exp(logits[pick] - mx.logsumexp(logits))
        return pick, sure, h

    def experiment(self, token, at, cache, count):
        h = self.seen["hidden"][:, at : at + 1]
        shared = {t: held(cache[i]) for t, i in self.last.items()}
        offset = cache[0].offset
        step = self.step
        if self.variant in ("compile", "both"):
            step = self.compiled if self.variant == "compile" else self.both
            offset = mx.array(offset)
        out, chance, expected, best, keep = [], 1.0, 1.0, 1.0, 0
        for n in range(1, count + 1):
            pick, sure, h = step(mx.array([[token]]), h, shared, offset)
            if self.variant == "position":
                offset += 1
            mx.eval(pick, sure, h)
            token = pick.item()
            out.append(token)
            chance *= sure.item()
            expected += chance
            rate = expected / (COST.get(n + 1, COST[8]) + n * DRAFT_COST)
            if rate > best:
                best, keep = rate, n
            if self.variant == "prune" and n == 1 and chance < 0.64:
                break
            if self.variant == "extend" and n in (2, 3) and chance > 0.13:
                continue
            if chance < STOP:
                break
        if self.variant == "spare" and keep >= 2:
            keep = len(out)
        if self.variant == "first" and out:
            keep = max(1, keep)
        return out[:keep]

    def draft(self, *a):
        if self.variant == "profile":
            # Measure both versions on exactly the same verifier state.
            # The first call may pay for lazy arrays, so reverse the order.
            pair = [("base", self.reference), ("compiled", super().draft)]
            times, guesses = {}, {}
            for label, method in pair[:: -1 if self.calls % 2 else 1]:
                start = time.perf_counter()
                guesses[label] = method(*a)
                times[label] = time.perf_counter() - start
            if guesses["base"] != guesses["compiled"]:
                raise AssertionError(f"draft mismatch at call {self.calls}")
            self.calls += 1
            self.choices.append(times)
            self.seconds += sum(times.values())
            return guesses["base"]
        start = time.perf_counter()
        if self.variant == "base":
            result = self.reference(*a)
        elif self.variant == "compiled":
            result = super().draft(*a)
        else:
            result = self.experiment(*a)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        self.choices.append(result)
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "variants",
        nargs="+",
        choices=[
            "base",
            "softmax",
            "compile",
            "first",
            "prune",
            "extend",
            "position",
            "both",
            "three",
            "profile",
            "spare",
            "compiled",
        ],
    )
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["story", "anlat", "scene", "ingilizce"])
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--temp", type=float, default=0.0)
    a = p.parse_args()
    if a.cap < 1 or a.rounds < 1 or a.temp < 0 or len(set(a.variants)) != len(a.variants):
        p.error("choose distinct variants and positive cap and rounds, with nonnegative temperature")
    if "profile" in a.variants and len(a.variants) > 1:
        p.error("profile times both drafts per step and cannot be used for throughput comparisons")
    sampler = make_sampler(temp=a.temp) if a.temp else None
    mx.set_cache_limit(256 * 1024**2)
    engine = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    d = Trial(engine.model, ROOT / "gemma-4-12B-it-assistant", 4)
    d.compiled = mx.compile(d.step, shapeless=True)
    d.both = mx.compile(lambda *args: d.step(*args), shapeless=True)
    eos = set(engine.tok.eos_token_ids)

    def run(v, limit):
        cache = rewindable(copy.deepcopy(base))
        d.seconds, d.calls, d.variant = 0.0, 0, v
        d.choices = []
        stats, tokens = {}, []
        if a.temp:
            mx.random.seed(123 + i)
        mx.synchronize()
        start = time.perf_counter()
        for t, _ in generate(
            engine.model,
            ids[-1:],
            cache,
            limit,
            context=ids,
            stats=stats,
            drafter=d,
            sampler=sampler,
            wide_copy=not a.temp,
            pad_from=4 if v == "three" else 3,
        ):
            tokens.append(t)
            if t in eos:
                break
        mx.synchronize()
        elapsed = time.perf_counter() - start
        if v == "profile":
            return dict(task=name, variant=v, context=len(ids), calls=d.calls, step_times=d.choices)
        return dict(
            task=name,
            variant=v,
            temp=a.temp,
            cap=limit,
            tokens=tokens,
            seconds=elapsed,
            tps=round(len(tokens) / elapsed, 3),
            draft_s=d.seconds,
            calls=d.calls,
            proposals=d.choices,
            **stats,
        )

    with wired_limit(engine.model):
        for i, name in enumerate(a.tasks):
            ids = engine.encode([dict(role="user", content=TASKS[name])])
            base = make_prompt_cache(engine.model)
            for j in range(0, len(ids) - 1, 512):
                engine.model(mx.array(ids[j : min(len(ids) - 1, j + 512)])[None], cache=base)
                mx.eval([c.state for c in base])
                if len(ids) > 512:
                    mx.clear_cache()
            if not i:
                for v in a.variants:
                    run(v, 12)
            for r in range(a.rounds):
                batch = [run(v, a.cap) for v in a.variants[:: -1 if (i + r) % 2 else 1]]
                if a.variants == ["profile"]:
                    print(json.dumps(dict(batch[0], trial=r)), flush=True)
                    continue
                ref = next(x["tokens"] for x in batch if x["variant"] == a.variants[0])
                for row in batch:
                    print(json.dumps(dict(row, trial=r, same=ref == row["tokens"])), flush=True)


if __name__ == "__main__":
    main()
