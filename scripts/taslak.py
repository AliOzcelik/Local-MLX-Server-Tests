"""Google's Gemma 4 draft model (gemma-4-*-it-assistant) on top of an mlx-lm Gemma 4.

Four small layers without a KV cache of their own. They read the keys and values of the big
model's last sliding and last full layer, plus its last hidden state, and guess a few tokens ahead.
"""

import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.gemma4_text import DecoderLayer, ModelArgs

# Time of one verified pass by its number of tokens, relative to a single token, and of one guess.
# Gemma 12B NVFP4 on an M2 Pro. 6 to 8 tokens cost the same, 4 and 5 cost more and are filled up to 8.
COST = {2: 1.2, 3: 1.46, 8: 1.55}
DRAFT_COST = 0.06
STOP = 0.4  # Give up on longer guesses below this chance of all being right.


class Net(nn.Module):
    def __init__(self, args, backbone):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.pre_projection = nn.Linear(2 * backbone, args.hidden_size, bias=False)
        self.post_projection = nn.Linear(args.hidden_size, backbone, bias=False)

    def __call__(self, x, shared, offset):
        h = self.pre_projection(x)
        for layer in self.layers:
            h, *_ = layer(h, shared_kv=shared[layer.layer_type], offset=offset)
        h = self.norm(h)
        return self.embed_tokens.as_linear(h), self.post_projection(h)


def held(cache):
    """Keys and values the cache holds now, without adding any."""
    if hasattr(cache, "max_size"):
        window = slice(max(0, cache._idx - cache.max_size + 1), cache._idx)
    else:
        window = slice(0, cache.offset)
    return cache.keys[..., window, :], cache.values[..., window, :]


def compile_prediction(net, embed, scale):
    # Keep the offset and KV tensors as inputs. The same compiled graph
    # can then handle growing prompts without capturing one request.

    def predict(token, hidden, shared, offset):
        embedded = embed(token) * scale
        logits, hidden = net(mx.concatenate([embedded, hidden], axis=-1), shared, offset)
        logits = logits[0, -1].astype(mx.float32)
        pick = mx.argmax(logits)
        return pick, mx.exp(logits[pick] - mx.logsumexp(logits)), hidden

    return mx.compile(predict, shapeless=True)


class Drafter:
    def __init__(self, model, path, bits=None):
        config = json.loads((Path(path) / "config.json").read_text())
        args = ModelArgs.from_dict(config["text_config"])
        self.text = getattr(model, "language_model", model).model
        if config["backbone_hidden_size"] != self.text.config.hidden_size:
            raise ValueError("Taslak model bu modele ait değil")
        self.net = Net(args, config["backbone_hidden_size"])
        weights = mx.load(str(Path(path) / "model.safetensors"))
        self.net.load_weights([(k.removeprefix("model."), v) for k, v in weights.items()], strict=True)
        if bits:
            nn.quantize(self.net, group_size=64, bits=bits)
        mx.eval(self.net.parameters())
        self.predict = compile_prediction(self.net, self.text.embed_tokens, self.text.embed_scale)
        types = self.text.config.layer_types
        self.last = {t: len(types) - 1 - types[::-1].index(t) for t in set(types)}
        seen, plain = {}, type(self.text)

        class Watched(plain):
            def __call__(self, *a, **k):
                seen["hidden"] = plain.__call__(self, *a, **k)
                return seen["hidden"]

        self.text.__class__, self.seen = Watched, seen

    def draft(self, token, at, cache, count):
        """Guess up to count tokens after token, only as many as are worth verifying.

        at is the index of the position before token in the last pass.
        """
        hidden = self.seen["hidden"][:, at : at + 1]
        shared = {t: held(cache[i]) for t, i in self.last.items()}
        out, chance, expected, best, keep = [], 1.0, 1.0, 1.0, 0
        offset = mx.array(cache[0].offset)
        for n in range(1, count + 1):
            pick, sure, hidden = self.predict(mx.array([[token]]), hidden, shared, offset)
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
