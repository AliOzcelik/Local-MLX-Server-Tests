"""Ask several questions about one local text file. The document is processed only once."""

import argparse, os, re, sys, time
from pathlib import Path
from hesap import compute, hide, note, requests, turkish

MODELS = {False: "gemma-4-12B-NVFP4", True: "gemma-4-E4B-mixed"}
RULES = "Aşağıdaki belgeye göre yanıt ver. Belgede olmayan bilgiyi uydurma, belgede yoksa bunu söyle.\n\n"
# Asked in a separate step. Mixing this into the main prompt made plain lookups less accurate.
CALC = (
    "\n\nBu soruyu henüz yanıtlama. Yanıt için toplama, çıkarma, çarpma, bölme veya süre hesabı gerekiyor mu? "
    "Gerekiyorsa belgedeki sayılarla yalnızca işlemi yaz, sonucu yazma. Sayıların adını değil kendisini yaz. Örnekler:\n"
    "İki depoda toplam kaç koli var? → HESAP: 40 + 25\n"
    "Birinci depoda ikinciden kaç fazla koli var? → HESAP: 40 - 25\n"
    "Geçen aydan kalan para ne kadar? → HESAP: 1250,5 - 300\n"
    "Toplantı kaç dakika sürdü? → HESAP: sure(09:50, 11:05)\n"
    "İki toplantı toplam kaç dakika sürdü? → HESAP: sure(09:50, 11:05) + sure(13:10, 14:00)\n"
    "Depo nerede? → HESAP: YOK\n"
    "sure(başlangıç, bitiş) aradaki dakikayı verir, içine yalnızca iki saat yaz. "
    "Hesap gerekmiyorsa veya gereken sayı belgede yoksa yalnızca HESAP: YOK yaz."
)


def read_document(name):
    # The launcher changes directory, so resolve against where the user typed the command.
    path = Path(os.environ.get("BILIG_CWD", ".")) / Path(name).expanduser()
    if not path.is_file():
        raise ValueError(f"Dosya bulunamadı: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise ValueError("Yalnızca UTF-8 düz metin okunur (txt, md, csv, json, kod). PDF ve Word desteklenmez.")
    if not text.strip():
        raise ValueError("Dosya boş.")
    return text


def visible(text):
    """Drop Gemma's channel blocks, including one that is still being generated."""
    text = re.sub(r"<\|channel>.*?<channel\|>\s*", "", text, flags=re.S)
    return text.partition("<|channel>")[0]


class Printer:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.text = self.shown = ""

    def __call__(self, piece):
        self.text += piece
        now = hide(visible(self.text))
        if self.enabled:
            print(now[len(self.shown) :], end="", flush=True)
        self.shown = now


def task(doc, question, args, stream=None):
    # Native.cached() stores everything before "\nSorgu:" and copies it for each question.
    return dict(
        group="long",
        prompt=RULES + doc + "\nSorgu: " + question,
        ctx=args.baglam,
        cap=args.yanit,
        stream=stream,
    )


def answer(engine, doc, question, args, stream=False, rounds=3):
    """Ask which arithmetic is needed, compute it here, then answer.

    Without arithmetic the question goes through the unchanged plain prompt.
    """
    printer = Printer(stream)
    calcs, steps, ms = [], [], 0
    plain = task(doc, question, args, printer)
    plan = dict(task(doc, question + CALC, args), cap=min(160, args.yanit))
    hist = [dict(role="user", content=plan["prompt"])]
    r = engine.chat(None, plan, hist)
    ms += r["ms"]
    steps.append(r["text"])
    # Skip "YOK" and a bare number. Words with an operator go on, so the model is asked for the numbers.
    wanted = [e for e in requests(visible(r["text"])) if re.search(r"\S\s*[-+*/×÷−]\s*\S|s[üu]re\(", e)]
    if not wanted:
        hist = [dict(role="user", content=plain["prompt"])]
        r = engine.chat(None, plain, hist)
        ms += r["ms"]
        steps.append(r["text"])
    for _ in range(rounds):
        if not wanted:
            break
        results, failed = [], False
        for expression in wanted:
            try:
                results.append(f"{expression} = {turkish(compute(expression))}{note(expression)}")
                calcs.append(results[-1])
            except ValueError:
                failed = True
                results.append(f"{expression} hesaplanamadı.")
        follow = (
            "İşlemi belgedeki sayılarla yeniden yaz. Yalnızca HESAP satırı yaz, kelime ve tarih kullanma. "
            "sure içine yalnızca başlangıç ve bitiş saatini yaz. Örnekler: HESAP: 12 + 30 veya HESAP: sure(09:50, 11:05)"
            if failed
            else f"Şimdi soruyu bu sonuçla kısaca yanıtla: {question} "
            "Başka hesap gerekiyorsa yalnızca yeni HESAP satırını yaz."
        )
        hist += [
            dict(role="assistant", content="\n".join("HESAP: " + e for e in wanted)),
            dict(role="user", content="Sonuç:\n" + "\n".join(results) + "\n" + follow),
        ]
        printer.reset()
        r = engine.chat(None, plain, hist)
        ms += r["ms"]
        steps.append(r["text"])
        wanted = requests(visible(r["text"]))
    text = hide(visible(r["text"]).strip() + "\n").strip()
    if not text:
        text = "Hesap kurulamadı. Soruyu daha küçük parçalara böl veya gereken sayıları tek tek sor."
        printer.reset()
        printer(text)
    return dict(
        text=text,
        ms=ms,
        calcs=calcs,
        steps=steps,
        cut=r["done_reason"] == "length",
        cached=r["prompt_eval_cached_count"],
    )


def main():
    p = argparse.ArgumentParser(prog="bilig belge", description="Bir metin dosyasına art arda soru sor.")
    p.add_argument("dosya")
    p.add_argument("soru", nargs="*", help="Verilmezse sorular tek tek sorulur.")
    p.add_argument("--hizli", action="store_true", help="Daha hızlı Gemma E4B (daha çok bellek kullanır)")
    p.add_argument("--baglam", type=int, default=8192, help="Belge, soru ve yanıt için toplam token sınırı")
    p.add_argument("--yanit", type=int, default=512, help="En uzun yanıt (token)")
    args = p.parse_args()
    doc = read_document(args.dosya)

    from bench import mem
    from native_mlx import Native, ROOT, wired_limit

    path = ROOT / MODELS[args.hizli]
    if not (path / "REVISION").exists():
        raise ValueError(f"Yerel model bulunamadı: {path.name}. README'deki MLX-LM adımlarına bak.")
    if mem()["pressure"] >= 4:
        raise ValueError("Sistem kritik bellek baskısı bildiriyor. Birkaç uygulamayı kapatıp yeniden dene.")
    start = time.perf_counter()
    print(f"{path.name} yükleniyor…", file=sys.stderr)
    engine = Native(path, step=512, cache=True)
    t = task(doc, "", args)
    ids = engine.encode([dict(role="user", content=t["prompt"])])
    if len(ids) + args.yanit > args.baglam:
        raise ValueError(
            f"Belge {len(ids)} token. {args.yanit} token yanıtla birlikte {args.baglam} sınırını aşıyor. "
            "Belgeyi böl veya --baglam değerini artır (bellek kullanımı da artar)."
        )
    print(f"Belge işleniyor ({len(ids)} token)…", file=sys.stderr)
    with wired_limit(engine.model):
        engine.cached(t, ids)
    print(f"Hazır, {time.perf_counter() - start:.1f} sn.", file=sys.stderr)

    def ask(question):
        try:
            r = answer(engine, doc, question, args, stream=True)
        except ValueError as e:
            print(e, file=sys.stderr)
            return False
        print(flush=True)
        for c in r["calcs"]:
            print(f"[hesap: {c}]", file=sys.stderr)
        cut = " · yanıt sınırda kesildi, --yanit ile artır" if r["cut"] else ""
        print(f"[{r['ms'] / 1000:.1f} sn{cut}]", file=sys.stderr)
        return True

    if args.soru:
        return 0 if ask(" ".join(args.soru)) else 1
    if sys.stdin.isatty():
        import readline  # noqa: F401  (line editing and history)

        print("Her soru ayrı yanıtlanır. Çıkmak için boş satır veya Ctrl-D.", file=sys.stderr)
    while True:
        try:
            question = input("\n› " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if not question:
            break
        ask(question)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValueError as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        sys.exit(130)
