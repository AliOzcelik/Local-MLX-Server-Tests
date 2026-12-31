"""Prompt-lookup speculative decoding for one request at a time.

The next tokens are guessed from an earlier occurrence of the same words in the context and
verified by the model in a single pass. A guess is kept only when the model picks the same token,
so the text is what the model would have written anyway.
"""

import copy

import mlx.core as mx
from mlx_lm.models.cache import LRUPromptCache, RotatingKVCache

BLOCK = 8  # Tokens per verified pass. On NVFP4, 8 cost less than 4 or 5.
COPY_BLOCK = 32  # Only for long verbatim continuations, including the input token.
DEPTH = 7  # Most tokens the draft model guesses per pass.
HISTORY = 512  # Tokens kept behind the sliding window, so that a cache can go back this far.
QUIET = 8  # Tokens without a match before passes are overlapped again.


class SlidingCache(RotatingKVCache):
    """Sliding window in temporal order that keeps HISTORY older tokens, so it can be rewound."""

    spare = 256

    @classmethod
    def wrap(cls, old):
        new = cls(old.max_size)
        if old.keys is not None:
            new.offset = old.offset
            new.keys, new.values = old._temporal_order(old.keys), old._temporal_order(old.values)
            new._idx = new.keys.shape[2]
        return new

    def update_and_fetch(self, keys, values):
        n, past = keys.shape[2], min(self._idx, self.max_size - 1)
        keep = min(self._idx, self.max_size - 1 + HISTORY)
        if self.keys is None or self._idx + n > self.keys.shape[2]:

            def grow(old, x):
                room = mx.zeros((*x.shape[:2], n + self.spare, x.shape[3]), x.dtype)
                return room if old is None else mx.concatenate([old[..., self._idx - keep : self._idx, :], room], axis=2)

            self.keys, self.values = grow(self.keys, keys), grow(self.values, values)
            self._idx = keep
        self.keys[..., self._idx : self._idx + n, :] = keys
        self.values[..., self._idx : self._idx + n, :] = values
        self._idx += n
        self.offset += n
        window = slice(self._idx - n - past, self._idx)
        return self.keys[..., window, :], self.values[..., window, :]

    def can_rewind(self, n):
        """Whether the window would still be complete after taking n tokens back."""
        return n <= self._idx and self._idx - n >= min(self.max_size - 1, self.offset - n)

    def compact(self):
        """Give back the spare room and anything older than HISTORY."""
        keep = min(self._idx, self.max_size - 1 + HISTORY)
        window = slice(self._idx - keep, self._idx)
        self.keys, self.values = mx.contiguous(self.keys[..., window, :]), mx.contiguous(self.values[..., window, :])
        self._idx = keep

    def is_trimmable(self):
        # For the prompt cache: far rewinds are only safe while nothing has left the window.
        return self.offset < self.max_size and self._idx == self.offset


def rewindable(cache):
    return [SlidingCache.wrap(c) if type(c) is RotatingKVCache else c for c in cache]


def can_rewind(cache, n):
    return all(c.can_rewind(n) if isinstance(c, SlidingCache) else c.is_trimmable() for c in cache)


class PromptCache(LRUPromptCache):
    """One entry serves every position it can be rewound to, and the least recently used goes first.

    The library stores each position separately and evicts by insertion order. On Gemma 12B an entry
    is several hundred MB, so a single conversation would fill the cache.
    """

    def fetch_nearest_cache(self, model, tokens):
        found = self._trie.search(model, tokens)
        for key in (found.shorter, found.longer, found.exact):
            for entries in self._lru._lrus.values() if key is not None else ():
                if (model, key) in entries:
                    entries.remove((model, key))
                    # Copy: an exact match is the caller's own list, which grows with the reply.
                    entries.append((model, key[:]))
        if found.exact is None and found.longer is not None:
            to = min(len(tokens) - 1, found.common_prefix)
            back = len(found.longer) - to
            entry = self._trie.get(model, found.longer).prompt_cache
            if to > len(found.shorter or []) and can_rewind(entry, back):
                cache = copy.deepcopy(entry)
                for c in cache:
                    c.trim(back)
                return cache, tokens[to:]
        return super().fetch_nearest_cache(model, tokens)

    def has(self, model, tokens):
        return self._trie.search(model, tokens).exact is not None

    def insert_cache(self, model, tokens, prompt_cache, **_):
        if any(isinstance(c, SlidingCache) for c in prompt_cache):
            # A verified pass can leave the cache a few tokens ahead of or behind the reply.
            held = prompt_cache[0].offset
            for c in prompt_cache if held > len(tokens) else ():
                c.trim(held - len(tokens))
            tokens = tokens[:held]
            for c in prompt_cache:
                if isinstance(c, SlidingCache):
                    c.compact()
            mx.eval([c.state for c in prompt_cache])
            node = self._trie._trie.get(model, {})
            for n, token in enumerate(tokens):
                covered = "__value__" in node and can_rewind(prompt_cache, len(tokens) - n)
                node = node.get(token)
                if covered:
                    self._drop(model, tokens[:n])
                if node is None:
                    break
        super().insert_cache(model, tokens, prompt_cache)

    def _drop(self, model, tokens):
        entry = self._trie.pop(model, tokens)
        self._lru.remove(model, tokens)
        self._n_bytes -= entry.nbytes
        self._n_bytes_by_type[entry.cache_type] -= entry.nbytes


class Lookup:
    """Most recent earlier position of every n-gram, longest first."""

    def __init__(self, tokens, sizes=(4, 3)):
        self.tokens, self.sizes, self.seen = [], sizes, {}
        self.extend(tokens)

    def extend(self, tokens):
        for t in tokens:
            # Index the n-gram that ended before t. The current ending is never its own match.
            for n in self.sizes:
                if len(self.tokens) >= n:
                    self.seen[tuple(self.tokens[-n:])] = len(self.tokens)
            self.tokens.append(t)

    def guess(self, count):
        for n in self.sizes:
            at = self.seen.get(tuple(self.tokens[-n:]))
            if at is not None:
                return self.tokens[at : at + count]
        return []


class CopyLookup(Lookup):
    """Use a wider verification pass only inside an established copy run."""

    history = 8

    def guess(self, count):
        # Use the same location as the ordinary four-token lookup. Never widen
        # a three-token fallback or a short tail into a partially filled pass.
        at = self.seen.get(tuple(self.tokens[-4:]))
        if (
            at is not None
            and at >= self.history
            and at + COPY_BLOCK - 1 <= len(self.tokens)
            and self.tokens[at - self.history : at] == self.tokens[-self.history :]
        ):
            return self.tokens[at : at + COPY_BLOCK - 1]
        return super().guess(count)


def generate(
    model, prompt, cache, max_tokens, sampler=None, context=None, stats=None, block=BLOCK, drafter=None, depth=DEPTH,
    wide_copy=False,
    pad_from=3,
    pad_to=None,
    raw_greedy=False,
):
    """Yield (token, logprobs). prompt is what the cache does not hold yet, context the full prompt.

    Guesses come from the context first, then from drafter (see taslak.py) if there is one.
    pad_from and pad_to control padding in benchmarks. raw_greedy skips
    normalization for the benchmark and returns None instead of logprobs.
    The caller stops on end tokens. The cache may run ahead by one verification block
    or miss the last token: compare its offset with the tokens that were used.
    """
    if raw_greedy and sampler is not None:
        raise ValueError("raw_greedy is only for the default greedy sampler")
    padding = block if pad_to is None else pad_to
    lookup_type = CopyLookup if wide_copy else Lookup
    lookup = lookup_type(context if context is not None else prompt)
    stats = {} if stats is None else stats
    stats.update(passes=0, guessed=0, kept=0, drafted=0, draft_kept=0)
    sampler = sampler or (lambda x: mx.argmax(x, axis=-1))

    def forward(x, n):
        """Run x and pick after its first n tokens, or after the last one for n = 0."""
        logits = model(x[None], cache=cache)[0]
        logits = logits[:n] if n else logits[-1:]
        logprobs = logits if raw_greedy else logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        stats["passes"] += 1
        return sampler(logprobs), logprobs

    picks, logprobs = forward(mx.array(prompt), 0)
    draft, extra, made, quiet, at = [], 0, 0, 0, len(prompt) - 1
    misses, hits, shadow, small = 0, 0, None, False
    while True:
        # Without recent matches, start the next pass before reading this one, as mlx-lm does.
        idle = not drafter and not draft and quiet >= QUIET and made + 1 < max_tokens
        ahead = forward(picks, 1) if idle else None
        mx.async_eval(picks, logprobs, *(ahead or ()))
        tokens, kept = picks.tolist(), 0
        while kept < len(draft) and draft[kept] == tokens[kept]:
            kept += 1
        for c in cache if len(draft) + extra > kept else ():
            c.trim(len(draft) + extra - kept)
        stats["drafted" if small else "guessed"] += len(draft)
        stats["draft_kept" if small else "kept"] += kept
        for k in range(kept + 1):
            yield tokens[k], None if raw_greedy else logprobs[k]
            made += 1
            if made >= max_tokens:
                return
        lookup.extend(tokens[: kept + 1])
        if draft and not small:
            misses = 0 if kept else misses + 1
            hits = 0
        if misses >= 2:
            # Guesses keep failing (a counted list, say). Only watch them until two in a row are right.
            hits = hits + 1 if shadow == tokens[0] else 0
            misses = 0 if hits >= 2 else misses
        draft, small, extra = lookup.guess(block - 1), False, 0
        shadow = draft[0] if draft else None
        if misses >= 2:
            draft = []
        quiet = 0 if draft else quiet + kept + 1
        if ahead:
            # That pass already holds the token just read. Any guess starts one token later.
            (picks, logprobs), draft = ahead, []
            continue
        if drafter and not draft:
            draft, small = drafter.draft(tokens[kept], at if made == 1 else kept, cache, depth), True
        n = len(draft) + 1
        # A full block is cheaper to verify than 3 to 7 tokens, so fill it up with anything.
        extra = padding - n if pad_from <= n < padding else 0
        x = mx.concatenate([mx.array([tokens[kept]]), mx.array(draft, dtype=mx.int32), mx.zeros(extra, mx.int32)])
        picks, logprobs = forward(x, n)
