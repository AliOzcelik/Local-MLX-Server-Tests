"""Scoring for the fixed v1 set. No fuzzy matching for JSON or tool argument values."""

from cases import suite, shape
from check_code import check
from pathlib import Path
import hashlib, json, re, math, unicodedata

TASKS = {t["id"]: t for t in suite()}


def norm(x):
    s = unicodedata.normalize("NFC", x).strip().strip("*`'\" .!\n").replace("İ", "i").lower()
    return re.sub(r"\s*,\s*", ",", " ".join(s.split()))


def conforms(x, s):
    kind = s["type"]
    if isinstance(kind, list):
        return any(conforms(x, {"type": k}) for k in kind)
    if kind == "object":
        return (
            type(x) == dict
            and x.keys() == s["properties"].keys()
            and all(conforms(x[k], v) for k, v in s["properties"].items())
        )
    if kind == "array":
        return type(x) == list and all(conforms(v, s["items"]) for v in x)
    if kind == "number":
        return type(x) in (int, float) and math.isfinite(x)
    return type(x) == {"integer": int, "null": type(None), "string": str, "boolean": bool}[kind]


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def key(r):
    return hashlib.sha256((r["id"] + "\n" + r["steps"][0]["text"]).encode()).hexdigest()[:10]


def score(r, ratings):
    t = TASKS[r["id"]]
    kind = t["group"]
    expected = t["expected"]
    if "error" in r:
        return dict(score=0, ms=None, first=None, error=r["error"])
    steps = r["steps"]
    first = steps[0]
    text = first["text"].strip()
    cut = any(s["done_reason"] == "length" for s in steps)
    d = dict(
        ms=round(sum(s["ms"] for s in steps), 2),
        first=first["first"],
        tool=first["tool"],
        cut=cut,
        tokens=first["prompt_eval_count"],
        cached=first["prompt_eval_cached_count"],
    )
    if kind == "agent":
        calls = [
            (c["function"]["name"], c["function"].get("arguments")) for s in steps for c in s["calls"]
        ]
        if expected == ["ask"]:
            ok = (
                not calls
                and bool(re.search("cihaz|hangi|adını|ismini|sensör", norm(text)))
                and ("?" in text or "belirt" in text)
            )
        elif expected == ["none"]:
            ok = not calls and norm(text) == "merhaba"
        else:
            ok = calls == [(a, {"cihaz": "samruk"}) for a in expected] and len(steps) == len(expected)
        d["extra"] = bool(
            calls
            and (
                expected in [["ask"], ["none"]]
                or len(calls) > len(expected)
                or any(
                    i >= len(expected) or n != expected[i] or a != {"cihaz": "samruk"}
                    for i, (n, a) in enumerate(calls)
                )
                or len(first["calls"]) > 1
            )
        )
    elif kind in ("json", "schema"):
        try:
            x = json.loads(
                text,
                object_pairs_hook=unique,
                parse_constant=lambda _: (_ for _ in ()).throw(ValueError()),
            )
            d.update(valid=True, schema=conforms(x, shape(expected)))
            ok = d["schema"] and x == expected
        except (ValueError, OverflowError):
            d.update(valid=False, schema=False)
            ok = False
        d["unfenced"] = bool(ok and not cut)
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
        if fence and not cut:
            try:
                value = json.loads(fence[1], object_pairs_hook=unique)
                d["unfenced"] = conforms(value, shape(expected)) and value == expected
            except (ValueError, OverflowError):
                pass
    elif kind == "coding":
        ok = check(t, text)
        d["without_return"] = not cut and (ok or (text.startswith("return ") and check(t, text[7:])))
    elif kind == "turkish":
        d["key"] = key(r)
        v = ratings.get(key(r))
        if v is None:
            return dict(d, score=None)
        ok = v / 2
    else:
        ok = norm(text) == norm(expected)
    d["score"] = 0 if cut else float(ok)
    return d


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def review(path):
    ratings = json.loads((path / "ratings.json").read_text()) if (path / "ratings.json").exists() else {}
    items = {key(r): r for r in read(path / "raw.jsonl") if r["group"] == "turkish" and "steps" in r}
    for h in sorted(items):
        if h not in ratings:
            r = items[h]
            print(h, r["id"], r["steps"][0]["text"].replace("\n", " ")[:520])


if __name__ == "__main__":
    import sys

    review(Path(sys.argv[1]))
