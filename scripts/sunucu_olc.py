"""Send the same requests to the MLX server and to Ollama, measured by the same client-side clock."""

import argparse, http.client, json, time
from pathlib import Path
from statistics import median
from bench import BASE, append, chat as ollama_chat, get, mem, run_task
from cases import TOOLS, case, suite
from scoring import TASKS, score

PORT = 8090


def mlx_chat(model, t, history):
    messages = []
    for m in history:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                for c in m["tool_calls"]
            ]
            call = m["tool_calls"][0]["id"]
        if m["role"] == "tool":
            m.update(tool_call_id=call, name=m.pop("tool_name"))
        messages.append(m)
    data = dict(
        messages=messages,
        temperature=0,
        max_tokens=t.get("cap") or (1024 if t["group"] == "coding" else 128),
        stream=True,
        stream_options=dict(include_usage=True),
    )
    if t["group"] == "agent" or t.get("tools"):
        data["tools"] = TOOLS
    start = time.perf_counter()
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    text, calls, first, tool, usage, reason = "", [], None, None, {}, None
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(data, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{r.status} {r.read().decode()[:300]}")
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            x = json.loads(line[6:])
            usage = x.get("usage") or usage
            for choice in x.get("choices", []):
                d = choice.get("delta", {})
                text += d.get("content") or ""
                for k in d.get("tool_calls") or []:
                    f = k["function"]
                    calls.append(dict(type="function", id=k["id"], function=dict(name=f["name"], arguments=json.loads(f["arguments"]))))
                now = round((time.perf_counter() - start) * 1000, 2)
                first = first or (now if text.strip() else None)
                tool = tool or (now if calls else None)
                reason = choice.get("finish_reason") or reason
    finally:
        c.close()
    return dict(
        ms=round((time.perf_counter() - start) * 1000, 2),
        first=first,
        tool=tool,
        text=text,
        calls=calls,
        thinking=0,
        prompt_eval_count=usage.get("prompt_tokens"),
        prompt_eval_cached_count=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        eval_count=usage.get("completion_tokens"),
        done_reason=reason,
    )


NOTE = "Yalnızca sonucu yaz, açıklama ekleme."
CODE = "\n".join(
    f"def oku_{x}(yol):\n    with open(yol, encoding='utf-8') as dosya:\n        satirlar = dosya.read().splitlines()\n    return [s.strip() for s in satirlar if s.startswith('{x}')]\n"
    for x in ["isim", "tarih", "tutar"]
)
# Replies that repeat much of the request, and two that do not.
WRITE = {
    "kod-duzenle": f"{CODE}\n'yol' parametresinin adını her yerde 'dosya_yolu' yap ve kodun tamamını yaz. {NOTE}",
    "metin-duzelt": f"Yazım hatalarını düzelt, başka hiçbir şeyi değiştirme. {NOTE}\nToplantı yarin sabah saat onda başlıyacak. Ayşe bütçe raporunu sunacak, Mehmet ise yeni sunucunun kurulum planını anlatacak. Herkez kendi notlarını önceden gönderirse toplantı daha kısa sürer. Geçen haftaki kararların durumu da gözden geçirilecek.",
    "json-cikar": f"Oda bilgilerini oda, hedef, lamba alanlı bir JSON listesi yap. {NOTE}\nOda 1: hedef 19 derece, lamba açık. Oda 2: hedef 20 derece, lamba kapalı. Oda 3: hedef 21 derece, lamba açık. Oda 4: hedef 22 derece, lamba açık. Oda 5: hedef 18 derece, lamba kapalı.",
    "anlat": "Gökyüzünün neden mavi göründüğünü bir paragrafta anlat.",
    "mektup": "Komşuma gürültü için kısa ve nazik bir not yaz.",
}


def writing(model, request):
    rows = []
    for name, q in WRITE.items():
        s = request(model, dict(group="write", ctx=8192, cap=200), [dict(role="user", content=q)])
        rows.append(dict(id=name, group="write", ok=bool(s["text"]), steps=[s]))
        print(f"   {name:13} {s['ms']:6.0f} ms · {s['eval_count']} token · {s['eval_count'] / (s['ms'] - (s['first'] or 0)) * 1000:.1f} tok/s", flush=True)
    return rows


# A growing conversation behind a long, fixed system prompt. This is how an assistant is used daily.
HOUSE = "\n".join(f"- Oda {i}: hedef {18 + i % 7} derece, lamba {'açık' if i % 3 else 'kapalı'}, son bakım {i % 28 + 1} Mart." for i in range(1, 61))
SYSTEM = "Ev asistanısın. Kısa ve Türkçe yanıt ver. Güncel kayıtlar:\n" + HOUSE
TURNS = [
    ("Oda 7'nin hedef sıcaklığı kaç?", "18"),
    ("Peki oda 12'nin?", "23"),
    ("Oda 9'un lambası açık mı, kapalı mı?", "kapalı"),
    ("Oda 40'ın son bakımı ne zaman yapıldı?", "13 Mart"),
    ("Sana ilk sorduğum oda hangisiydi?", "7"),
    ("Oda 33'ün hedef sıcaklığı kaç?", "23"),
]


def conversation(model, request):
    history, rows = [dict(role="system", content=SYSTEM)], []
    for i, (q, expected) in enumerate(TURNS):
        history.append(dict(role="user", content=q))
        s = request(model, dict(group="talk", ctx=8192), history)
        history.append(dict(role="assistant", content=s["text"]))
        rows.append(dict(id=f"talk-{i}", group="talk", ok=expected in s["text"], steps=[s]))
    return rows


def main(name, model, request, groups, folder):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (name + ".jsonl")
    file.unlink(missing_ok=True)
    print(name, mem(), flush=True)
    run_task(model, case("cold", 0, "Sadece TAMAM yaz.", ctx=8192), request)
    tasks = [case("repeat", i, "Sadece 1'den 30'a kadar tam sayıları virgülle ayırarak yaz.") for i in range(3)]
    tasks = [t for t in tasks + list(suite()) if t["group"] in groups and t.get("ctx") != 4096]
    rows = []
    for t in tasks:
        # One context size for all, otherwise Ollama reloads the model between groups.
        t["ctx"] = 8192
        row = dict(id=t["id"], group=t["group"], steps=run_task(model, t, request))
        row["ok"] = score(row, {})["score"] == 1 if t["id"] in TASKS else True
        rows.append(row)
    if "talk" in groups:
        rows += conversation(model, request)
    if "write" in groups:
        rows += writing(model, request)
    for r in rows:
        append(file, r)
    for g in dict.fromkeys(r["group"] for r in rows):
        x = [r for r in rows if r["group"] == g]
        ms = [sum(s["ms"] for s in r["steps"]) for r in x]
        cached = [s["prompt_eval_cached_count"] for r in x for s in r["steps"]]
        print(f"{g:7} doğru {sum(r['ok'] for r in x)}/{len(x)} · ilk {ms[0]:.0f} · sonraki medyan {median(ms[1:]):.0f} ms · önbellek {cached}", flush=True)
        for r in x:
            if not r["ok"]:
                print("   ✗", r["id"], repr(r["steps"][-1]["text"][:120]), r["steps"][-1]["calls"])
    print("bitti", mem())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ad")
    p.add_argument("--ollama", help="Ollama modeli. Verilmezse MLX sunucusu ölçülür.")
    p.add_argument("--groups", nargs="+", default=["repeat", "fast", "agent", "coding", "long", "talk", "write"])
    p.add_argument("--cikti", type=Path, default=BASE / "results/sunucu", help="Kayıt klasörü")
    a = p.parse_args()
    main(a.ad, a.ollama, ollama_chat if a.ollama else mlx_chat, a.groups, a.cikti)
