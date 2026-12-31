"""Offline tests. These do not contact Ollama or load any model."""

import contextlib, io, os, tempfile
from pathlib import Path
from unittest import mock
from belge import Printer, answer, read_document, task, visible
from hesap import compute, hide, note, requests, turkish
from sunucu import quote_bare, resolve, split_at
from types import SimpleNamespace
import unittest
from bench import run_task
from scoring import TASKS, score, conforms, shape
from check_code import check
from cases import suite


def step(text="", name=None):
    calls = [] if not name else [dict(function=dict(name=name, arguments={"cihaz": "samruk"}))]
    return dict(
        text=text,
        calls=calls,
        first=20 if text else None,
        tool=15 if calls else None,
        ms=40,
        prompt_eval_count=70,
        prompt_eval_cached_count=5,
        done_reason="stop",
    )


def scored(i, *steps):
    return score(dict(id=i, steps=steps), {})


class Tests(unittest.TestCase):
    def test_set(self):
        self.assertEqual(len(TASKS), 45)
        self.assertEqual(len(TASKS), len(list(suite())))
        for t in TASKS.values():
            if t["group"] == "long":
                for value in t["expected"].split(","):
                    if value != "YOK":
                        self.assertIn("=" + value, t["prompt"])

    def test_tool(self):
        calls = iter([step(name="pil"), step(name="sicaklik")])
        history = []

        def fake(_, t, msgs):
            history.append(msgs[-1]["role"])
            return next(calls)

        steps = run_task(None, TASKS["agent-4"], fake)
        self.assertEqual(history, ["user", "tool"])
        self.assertEqual(scored("agent-4", *steps)["ms"], 80)
        self.assertTrue(scored("agent-4", *steps)["score"])
        self.assertTrue(scored("agent-2", step(name="pil"))["extra"])
        self.assertFalse(scored("agent-1", step(name="sıcaklik"))["score"])
        s = step(name="pil")
        s["calls"] += step(name="sicaklik")["calls"]
        self.assertTrue(scored("agent-4", s)["extra"])

    def test_answer(self):
        self.assertTrue(scored("fast-4", step("Çarşamba."))["score"])
        self.assertFalse(scored("fast-4", step("Çarşamba ya da cuma"))["score"])
        x = step("48")
        x["done_reason"] = "length"
        self.assertFalse(scored("fast-3", x)["score"])
        self.assertIsNone(scored("turkish-1", step("metin"))["score"])

    def test_json(self):
        self.assertTrue(scored("schema-4", step('{"Ali":5,"Ece":0}'))["score"])
        self.assertFalse(scored("schema-4", step('{"Ali":5,"Ece":false}'))["schema"])
        self.assertFalse(scored("json-4", step('{"Ali":5,"Ece":1,"Ece":0}'))["valid"])
        self.assertFalse(scored("json-4", step('{"Ali":5,"Ece":0,"x":0}'))["schema"])
        self.assertTrue(conforms(0, shape(None)))

    def test_nested(self):
        self.assertTrue(check(TASKS["coding-1"], "sum(x for x in set(x for x in xs if x % 2 == 0))"))

    def test_expressions(self):
        for i, q in enumerate(
            [
                "min(100,max(0,x))",
                "sum({n for n in xs if n%2==0})",
                "Math.ceil(n/60)",
                "xs.length ? Math.max(...xs)-Math.min(...xs) : 0",
                '" ".join(s.split()[::-1])',
            ]
        ):
            self.assertTrue(check(TASKS[f"coding-{i}"], q), q)
        for i, q in [
            (0, "xs"),
            (0, "print(x)"),
            (1, "sum(xs)"),
            (2, "Math.ceil(xs/60)"),
            (3, "Math.max(...xs)-Math.min(...xs)"),
            (4, "s[::-1]"),
        ]:
            self.assertFalse(check(TASKS[f"coding-{i}"], q), q)


class Belge(unittest.TestCase):
    def test_channel_blocks_hidden(self):
        self.assertEqual(visible("<|channel>thought\n<channel|>Yanıt"), "Yanıt")
        self.assertEqual(visible("<|channel>thought\nyarım"), "")
        self.assertEqual(visible("a < b"), "a < b")

    def test_streaming_prints_once(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            p = Printer()
            for piece in ["<|channel>", "thought\n", "<channel|>", "Pil ", "%18"]:
                p(piece)
        self.assertEqual(out.getvalue(), "Pil %18")

    def test_document(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, BILIG_CWD=d):
            Path(d, "a.txt").write_text("Türkçe metin", encoding="utf-8")
            self.assertEqual(read_document("a.txt"), "Türkçe metin")
            Path(d, "b.pdf").write_bytes(b"%PDF\xff\x00")
            Path(d, "c.txt").write_text("  ")
            for bad in ["b.pdf", "c.txt", "yok.txt", "."]:
                with self.assertRaises(ValueError):
                    read_document(bad)


class Hesap(unittest.TestCase):
    def test_compute(self):
        for q, a in [
            ("48.500 + 17.200 + 22000 + 6300", "94.000"),
            ("sure(02:40, 03:25) + sure(21.15, 22.45)", "135"),
            ("süre(22:40, 01:15)", "155"),
            ("(1.250,50 - 0,5) / 4", "312,5"),
            ("0.125 * 8", "1"),
            ("10 / 3", "3,3333"),
            ("5 - 12", "-7"),
        ]:
            self.assertEqual(turkish(compute(q)), a, q)
        for q in ["__import__('os')", "9**9", "1//2", "1/0", "a+1", "", "sure(25:00, 26:00)", "sure(02:40, 03:25) + sure(21:15, 21:15)", "1 +", "9" * 501]:
            with self.assertRaises(ValueError):
                compute(q)

    def test_midnight_is_announced(self):
        self.assertIn("ertesi gün", note("sure(03:25, 02:40)"))
        self.assertEqual(note("sure(02:40, 03:25) + 5"), "")

    def test_lines(self):
        self.assertEqual(requests("Bakıyorum\n**HESAP: 6 + 5** \nHESAP: 2*3 = 7"), ["6 + 5", "2*3"])
        self.assertEqual(hide("HES"), "")
        self.assertEqual(hide("Tamam\nHESAP: 6"), "Tamam\n")
        self.assertEqual(hide("Hesap yok"), "Hesap yok")

    def test_answer_loop(self):
        replies = iter(["HESAP: 6 + 5", "Toplam 11 sensör var."])
        seen = []

        def chat(_, t, hist):
            seen.append([h["content"] for h in hist])
            text = next(replies)
            if t["stream"]:
                t["stream"](text)
            return dict(text=text, ms=1, done_reason="stop", prompt_eval_cached_count=0)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            r = answer(SimpleNamespace(chat=chat), "belge", "Kaç?", SimpleNamespace(baglam=8192, yanit=9), True)
        self.assertEqual((r["text"], r["calcs"], out.getvalue()), ("Toplam 11 sensör var.", ["6 + 5 = 11"], r["text"]))
        self.assertIn("6 + 5 = 11", seen[1][2])
        # Names instead of numbers must be sent back, not treated as "no arithmetic".
        seen.clear()
        replies = iter(["HESAP: B sayısı + D sayısı", "HESAP: 6 + 5", "Toplam 11."])
        with contextlib.redirect_stdout(io.StringIO()):
            r = answer(SimpleNamespace(chat=chat), "belge", "Kaç?", SimpleNamespace(baglam=8192, yanit=9), True)
        self.assertEqual((r["text"], r["calcs"]), ("Toplam 11.", ["6 + 5 = 11"]))
        self.assertIn("belgedeki sayılarla", seen[1][2])
        # Without arithmetic, the second request must be the untouched plain prompt.
        seen.clear()
        replies = iter(["HESAP: YOK", "Depoda."])
        with contextlib.redirect_stdout(io.StringIO()):
            r = answer(SimpleNamespace(chat=chat), "belge", "Nerede?", SimpleNamespace(baglam=8192, yanit=9), True)
        self.assertEqual((r["text"], r["calcs"]), ("Depoda.", []))
        self.assertEqual(seen[1], [task("belge", "Nerede?", SimpleNamespace(baglam=8192, yanit=9))["prompt"]])


class Sunucu(unittest.TestCase):
    def test_split(self):
        doc = list(range(600))
        self.assertEqual(split_at(doc + [1, 2], 10, doc + [9]), 600)
        self.assertIsNone(split_at(doc[:100] + [1], 0, doc[:100] + [9]))
        self.assertIsNone(split_at(doc, 0, doc + [9]))

    def test_unquoted_tool_argument_is_repaired(self):
        q = '<|"|>'
        for call, fixed in [
            ("call:read_file{path:butce.csv}", f"call:read_file{{path:{q}butce.csv{q}}}"),
            ("call:read_file{path:'a b.csv'}", f"call:read_file{{path:{q}a b.csv{q}}}"),
            ("call:t{n:5,label:çay, demli,on:true}", f"call:t{{n:5,label:{q}çay, demli{q},on:true}}"),
        ]:
            self.assertEqual(quote_bare(call), fixed)
        for fine in [f"call:t{{a:{q}x{q},n:-2,l:[1],o:{{b:1}},z:null}}", "call:t{}"]:
            self.assertEqual(quote_bare(fine), fine)

    def test_unknown_model_is_refused(self):
        for name in ["mlx-community/yok", "..", ""]:
            with self.assertRaises(ValueError):
                resolve(name)


class Tahmin(unittest.TestCase):
    def test_nvfp4_metal_uses_exact_eight_row_scores(self):
        try:
            import mlx.core as mx
            from nvfp4_metal import eligible, MetalLinear, project
            from nvfp4_scale import ScaledLinear
        except ImportError:
            self.skipTest("mlx yok")
        if mx.device_info().get("device_name") != "Apple M2 Pro":
            self.skipTest("M2 Pro only")
        mx.random.seed(91)
        layer = ScaledLinear(3840, 2048, bias=False, mode="nvfp4")
        layer.global_scale = mx.array(73.125)
        self.assertTrue(eligible(layer))
        x = mx.random.normal((1, 8, 3840)).astype(mx.bfloat16)
        expected = layer(x)
        mx.eval(expected)
        layer.__class__ = MetalLinear
        with mock.patch("nvfp4_metal.project", wraps=project) as kernel:
            self.assertTrue(mx.array_equal(layer(x), expected).item())
            for other in (x[:, :2], x.astype(mx.float32), x.reshape(2, 4, -1)):
                self.assertTrue(mx.array_equal(layer(other), ScaledLinear.__call__(layer, other)).item())
            self.assertEqual(kernel.call_count, 1)
        small = ScaledLinear(3840, 512, bias=False, mode="nvfp4")
        small.global_scale = layer.global_scale
        self.assertFalse(eligible(small))

    def test_packed_nvfp4_rows_and_outputs(self):
        try:
            import mlx.core as mx
            from nvfp4_scale import ScaledLinear
            from verify_ops import join
        except ImportError:
            self.skipTest("mlx yok")
        mx.random.seed(11)
        layers = [ScaledLinear(256, 256, bias=False, mode="nvfp4") for _ in range(2)]
        for layer in layers:
            layer.global_scale = mx.array(2688.0)
        x = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
        reference = mx.concatenate([p(x) for p in layers], axis=-1)
        mx.eval(reference)
        packed = join(*layers)
        self.assertTrue(mx.array_equal(reference, packed(x)).item())
        self.assertTrue(mx.array_equal(reference, mx.concatenate([p(x) for p in layers], axis=-1)).item())
        for key in ("weight", "scales"):
            self.assertTrue(mx.array_equal(packed[key], mx.concatenate([p[key] for p in layers])).item())
        layers[1].global_scale = mx.array(1344.0)
        with self.assertRaises(ValueError):
            join(*layers)

    def test_wide_attention_keeps_original_projection_path(self):
        try:
            from verify_ops import PairedAttention, Attention
        except ImportError:
            self.skipTest("mlx yok")
        with mock.patch.object(Attention, "__call__", return_value="original"):
            obj = PairedAttention.__new__(PairedAttention)
            obj.has_kv = True
            for width in (3, 8, 32, 512):
                x = SimpleNamespace(shape=(1, width, 3840))
                self.assertEqual(PairedAttention.__call__(obj, x), "original")

    def test_guess_follows_the_latest_match(self):
        try:
            from tahmin import Lookup
        except ImportError:
            self.skipTest("mlx yok")
        x = Lookup([1, 2, 3, 4, 5, 6, 9, 2, 3, 4])
        self.assertEqual(x.guess(2), [5, 6])
        x.extend([7, 2, 3, 4])
        self.assertEqual(x.guess(3), [7, 2, 3])
        self.assertEqual(Lookup([1, 2, 3, 4]).guess(3), [])

    def test_wide_lookup_requires_a_long_match_and_full_continuation(self):
        try:
            from tahmin import CopyLookup
        except ImportError:
            self.skipTest("mlx yok")
        source = list(range(50))
        self.assertEqual(CopyLookup(source + source[:8]).guess(7), source[8:39])
        for suffix in (source[:7], source[30:40], [99] + source[1:8]):
            self.assertEqual(CopyLookup(source + suffix).guess(7), source[suffix[-1]+1:suffix[-1]+8])

    def test_wide_copy_rejects_wrong_tokens_and_rewinds(self):
        try:
            import mlx.core as mx
            from tahmin import generate
        except ImportError:
            self.skipTest("mlx yok")

        class Cache:
            offset = 0

            def trim(self, n):
                self.offset -= n

        prompt = list(range(50)) + list(range(7))
        expected = list(range(7, 49))
        expected[10] = 63
        widths = []

        def model(x, cache):
            c = cache[0]
            n = x.shape[1]
            widths.append(n)
            start = c.offset
            c.offset += n
            ids = mx.array((expected + [0] * 32)[start:c.offset])
            return (mx.arange(64) == ids[:, None]).astype(mx.float32)[None]

        out = list(generate(model, prompt[-1:], [Cache()], len(expected), context=prompt, wide_copy=True))
        self.assertIn(32, widths)
        self.assertEqual([t for t, _ in out], expected)

    def test_compiled_prediction_uses_current_cache_and_position(self):
        try:
            import mlx.core as mx
            from taslak import compile_prediction
        except ImportError:
            self.skipTest("mlx yok")

        def net(x, shared, offset):
            k, v = shared["full"]
            return x, x + k.sum() + v.sum() + offset

        predict = compile_prediction(net, lambda t: t[..., None].astype(mx.float32), 2.0)
        for length, position, token in [(3, 7, 1), (5, 16, 4), (3, 19, 0)]:
            shared = {"full": (mx.ones((length,)), mx.full((length,), 2.0))}
            pick, confidence, state = predict(mx.array([[token]]), mx.array([[[3.0]]]), shared, mx.array(position))
            expected = mx.array([2.0 * token, 3.0])
            self.assertEqual(pick.item(), mx.argmax(expected).item())
            self.assertAlmostEqual(confidence.item(), mx.max(mx.softmax(expected)).item(), places=5)
            self.assertEqual(state.flatten().tolist(), (expected + length * 3 + position).tolist())

    def test_drafter_does_not_change_the_text(self):
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import make_prompt_cache
            from mlx_lm.models.gemma4_text import Model, ModelArgs
            from tahmin import generate, rewindable
        except ImportError:
            self.skipTest("mlx yok")
        mx.random.seed(1)
        kinds = ["sliding_attention"] * 3 + ["full_attention"]
        args = dict(num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=4, head_dim=16, global_head_dim=16)
        args |= dict(vocab_size=40, vocab_size_per_layer_input=40, num_kv_shared_layers=0, hidden_size_per_layer_input=0)
        model = Model(ModelArgs(**args, sliding_window=16, layer_types=kinds, use_double_wide_mlp=False))
        prompt = [1, 2, 3, 4, 5]

        def text(drafter):
            cache, stats = rewindable(make_prompt_cache(model)), {}
            return [t for t, _ in generate(model, prompt, cache, 60, stats=stats, drafter=drafter)], stats

        plain, _ = text(None)

        class Oracle:
            """Right for the first guesses, wrong afterwards, with a varying length."""

            def draft(self, token, at, cache, count):
                n = cache[0].offset - len(prompt) + 1
                return plain[n : n + n % 4] + [39] * (n % 3)

        same, stats = text(Oracle())
        self.assertEqual(same, plain)
        self.assertGreater(stats["draft_kept"], 0)
        self.assertGreater(stats["drafted"], stats["draft_kept"])

    def test_suppressed_tokens_are_never_picked(self):
        try:
            import mlx.core as mx, mlx.nn as nn
            from nvfp4_scale import forbid
        except ImportError:
            self.skipTest("mlx yok")

        class Fake(nn.Module):
            def __call__(self, x):
                return mx.array([[[1.0, 9.0, 2.0, 8.0]]])

        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "generation_config.json").write_text('{"suppress_tokens": [1, 3]}')
            model = Fake()
            forbid(model, Path(folder))
            self.assertEqual(mx.argmax(model(None), -1).item(), 2)

    def test_prompt_cache_survives_a_growing_key(self):
        try:
            from tahmin import PromptCache
        except ImportError:
            self.skipTest("mlx yok")
        entry = lambda: [SimpleNamespace(nbytes=1, offset=0, is_trimmable=lambda: False)]
        c = PromptCache(2)
        c.insert_cache("m", [1, 2, 3], entry())
        asked = [1, 2, 3]
        c.fetch_nearest_cache("m", asked)
        asked.append(9)
        for i in range(5):
            c.insert_cache("m", [7, i], entry())
        self.assertEqual(len(c), 2)

    def test_sliding_cache_can_take_tokens_back(self):
        try:
            import copy, random
            import mlx.core as mx
            import tahmin
        except ImportError:
            self.skipTest("mlx yok")
        self.addCleanup(setattr, tahmin, "HISTORY", tahmin.HISTORY)
        tahmin.HISTORY = 12
        row = lambda a, b: mx.arange(a, b, dtype=mx.float32).reshape(1, 1, -1, 1)
        c, n, pick = tahmin.SlidingCache(16), 0, random.Random(1)
        c.spare = 8
        for turn in range(200):
            step = pick.choice([1, 1, 5, 8, 40])
            k, _ = c.update_and_fetch(row(n, n + step), row(n, n + step))
            self.assertEqual(k.flatten().tolist(), list(range(max(0, n - 15), n + step)))
            n += step
            if turn < 20:  # Nothing has been taken back yet, so the whole history is there.
                self.assertTrue(c.can_rewind(min(n, 12)))
            if turn % 7 == 0:
                c.compact()
                self.assertLessEqual(c.keys.shape[2], 27)
            back = pick.randint(0, 14)
            if turn >= 20 and c.can_rewind(back):
                c.trim(back)
                n -= back
            self.assertEqual(c.offset, n)

    def test_one_entry_serves_earlier_positions(self):
        try:
            import mlx.core as mx
            import tahmin
        except ImportError:
            self.skipTest("mlx yok")
        self.addCleanup(setattr, tahmin, "HISTORY", tahmin.HISTORY)
        tahmin.HISTORY = 12

        def filled(n):
            c = tahmin.SlidingCache(16)
            row = mx.arange(n, dtype=mx.float32).reshape(1, 1, -1, 1)
            c.update_and_fetch(row, row)
            return [c]

        cache, system = tahmin.PromptCache(9), list(range(40))
        cache.insert_cache("m", system, filled(40))
        cache.insert_cache("m", system + [100] * 10, filled(50))
        self.assertEqual(len(cache), 1)  # The longer one covers the shorter one.
        got, rest = cache.fetch_nearest_cache("m", system + [200, 201])
        self.assertEqual((got[0].offset, rest), (40, [200, 201]))
        keys, _ = got[0].update_and_fetch(mx.zeros((1, 1, 1, 1)), mx.zeros((1, 1, 1, 1)))
        self.assertEqual(keys.flatten().tolist()[:-1], list(range(25, 40)))
        cache.insert_cache("m", system + [100] * 30, filled(70))
        self.assertEqual(len(cache), 2)  # Too far apart, both stay.
        self.assertEqual(cache.fetch_nearest_cache("m", system + [100] * 2)[1], [100])
        self.assertEqual(cache.fetch_nearest_cache("m", [7, 7])[0], None)


if __name__ == "__main__":
    unittest.main()
