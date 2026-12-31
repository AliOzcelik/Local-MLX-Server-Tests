"""Compare speculative decoders on identical prefills, alternating order each round."""

import argparse, copy, json, time
import tahmin, taslak
from tahmin_olc import CODE, NOTE, TASKS, Native, ROOT, mx, wired_limit, make_prompt_cache
from taslak import Drafter, held, COST, DRAFT_COST, STOP


def paired(self, token, at, cache, count):
    hidden = self.seen["hidden"][:, at : at + 1]
    shared = {t: held(cache[i]) for t, i in self.last.items()}
    out, chance, expected, best, keep = [], 1.0, 1.0, 1.0, 0
    x = mx.array([[token]])
    while len(out) < count:
        pairs = []
        for _ in range(min(2, count - len(out))):
            embedded = self.text.embed_tokens(x) * self.text.embed_scale
            logits, hidden = self.net(mx.concatenate([embedded, hidden], axis=-1), shared, cache[0].offset)
            logits = logits[0, -1].astype(mx.float32)
            pick = mx.argmax(logits)
            sure = mx.exp(logits[pick] - mx.logsumexp(logits))
            pairs.append((pick, sure))
            x = pick.reshape(1, 1).astype(mx.int32)
        mx.eval(pairs, hidden)
        for pick, sure in pairs:
            out.append(pick.item())
            chance *= sure.item()
            expected += chance
            n = len(out)
            rate = expected / (COST.get(n + 1, COST[8]) + n * DRAFT_COST)
            if rate > best:
                best, keep = rate, n
            if chance < STOP:
                return out[:keep]
    return out[:keep]


TASKS = dict(
    TASKS,
    table="\n".join(f"| {i} | Depot {i*3} | {i*134} kg |" for i in range(1, 13))
    + "\nRepeat the table verbatim, with no explanation.",
    english="Replace only the word 'station' with 'market'. Output only the revised text.\n"
    "Before sunrise, the last van leaves the station. The river is still quiet, and the only light comes from a small house on the hill. "
    "A child is waiting outside the station with a blue coat, a bag of apples and an open book. Nobody else is in sight.",
    python=CODE
    + "\nReturn the entire code unchanged, except add a comment in English before each function. No explanation.",
    edit=CODE + "\nYalnızca toplam değişkenini tutar olarak yeniden adlandır. Tüm kodu yaz.",
    quote=NOTE + "\nBu metni aynen tekrarla.",
    correct=NOTE + "\nAnkara yerine Bursa, İzmir yerine Konya yaz. Sadece düzeltilmiş metni ver.",
)


class Longer(tahmin.Lookup):
    """Try 15 guesses only after a fully matched seven-token copy."""

    def guess(self, count):
        previous = getattr(self, "previous", [])
        n = len(previous)
        long = n >= 7 and self.tokens[-n - 1 : -1] == previous
        self.previous = super().guess(15 if long else count)
        return self.previous


class Adaptive(tahmin.Lookup):
    def __init__(self, tokens):
        super().__init__(tokens, (8,))

    def guess(self, count):
        match = super().guess(15)
        return match if len(match) == 15 else match[:count]


class Stretch(tahmin.Lookup):
    width = 16
    history = 8

    def guess(self, count):
        h = self.history
        match = super().guess(self.width - 1)
        at = self.seen.get(tuple(self.tokens[-4:]), 0)
        if len(match) == self.width - 1 and at >= h and self.tokens[-h:] == self.tokens[at - h : at]:
            return match
        return match[:count]


class SourceOnly(tahmin.CopyLookup):
    def __init__(self, tokens):
        super().__init__(tokens)
        self.end = len(tokens)

    def guess(self, count):
        at = self.seen.get(tuple(self.tokens[-4:]))
        if at is not None and at + 31 > self.end:
            return original_lookup.guess(self, count)
        return super().guess(count)


original_lookup = tahmin.Lookup


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "variants",
        nargs="+",
        choices="base pair short long two five copy draft adaptive stretch stretch12 stretch24 stretch32 guard wide source".split(),
    )
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["anlat", "mektup", "json", "duzenleme"])
    p.add_argument("--cap", type=int, default=80)
    p.add_argument("--rounds", type=int, default=1)
    a = p.parse_args()
    if a.cap < 1 or a.rounds < 1:
        p.error("cap and rounds must be positive")
    if len(set(a.variants)) != len(a.variants):
        p.error("each variant must be unique")
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    d = Drafter(e.model, ROOT / "gemma-4-12B-it-assistant", 4)
    eos = set(e.tok.eos_token_ids)

    def run(v, limit):
        d.draft = (paired if v == "pair" else Drafter.draft).__get__(d)
        taslak.STOP = {"short": 0.6, "long": 0.2}.get(v, STOP)
        sizes = {"five": (5,), "two": (4, 3, 2), "draft": ()}.get(v)
        tahmin.Lookup = Longer if v == "copy" else original_lookup
        if v.startswith("stretch"):
            Stretch.width = int(v[7:] or 16)
            Stretch.history = 8
            tahmin.Lookup = Stretch
        if v == "guard":
            Stretch.width, Stretch.history = 32, 16
            tahmin.Lookup = Stretch
        if v == "source":
            tahmin.Lookup = SourceOnly
        if v == "adaptive":
            tahmin.Lookup = Adaptive
        if sizes is not None:
            tahmin.Lookup = lambda t: original_lookup(t, sizes)
        stats, tokens = {}, []
        cache = tahmin.rewindable(copy.deepcopy(base))
        mx.synchronize()
        start = time.perf_counter()
        for t, _ in tahmin.generate(
            e.model, ids[-1:], cache, limit, context=ids, stats=stats, drafter=d, wide_copy=v == "wide"
        ):
            tokens.append(t)
            if t in eos:
                break
        mx.synchronize()
        elapsed = time.perf_counter() - start
        return dict(
            variant=v,
            task=name,
            cap=limit,
            seconds=elapsed,
            tps=round(len(tokens) / elapsed, 3),
            tokens=tokens,
            **stats,
        )

    with wired_limit(e.model):
        for i, name in enumerate(a.tasks):
            ids = e.encode([dict(role="user", content=TASKS[name])])
            base = make_prompt_cache(e.model)
            for j in range(0, len(ids) - 1, 512):
                e.model(mx.array(ids[j : min(len(ids) - 1, j + 512)])[None], cache=base)
                mx.eval([c.state for c in base])
                mx.clear_cache()
            if not i:
                for v in a.variants:
                    run(v, 12)
            ref = None
            for r in range(a.rounds):
                batch = []
                for v in a.variants[:: -1 if (i + r) % 2 else 1]:
                    row = run(v, a.cap)
                    if v == a.variants[0]:
                        ref = row["tokens"]
                    batch.append(row)
                for row in batch:
                    print(json.dumps(dict(row, trial=r, same=ref == row["tokens"])), flush=True)


if __name__ == "__main__":
    main()
