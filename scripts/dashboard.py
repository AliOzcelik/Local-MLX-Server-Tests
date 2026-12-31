"""Single file, offline results browser. Model responses are always rendered as text."""

import json
from pathlib import Path
from html import escape
from scoring import TASKS

GROUPS = [
    ("fast", "Hız"),
    ("quality", "Kalite"),
    ("balance", "Dengeli"),
    ("turkish", "Türkçe"),
    ("agent", "Mergen"),
    ("schema", "JSON"),
    ("coding", "Kod"),
    ("long-8192", "Bağlam"),
]
SECTIONS = {k: i for i, (k, _) in enumerate(GROUPS, 1)}
SECTIONS.update(json=6, **{"long-4096": 8})
SHELL = """<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bilig · Yerel model denemeleri</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#102e42;font:16px/1.48 -apple-system,BlinkMacSystemFont,'Helvetica Neue',sans-serif;background:#fff}
main{margin:0 auto;max-width:1230px;padding:0 4vw 70px}
header,.line{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
header{padding:21px 0;border-bottom:1px solid #d8e3ed}
strong{font-size:26px;letter-spacing:-1px}
strong:before{content:"";display:inline-block;width:18px;height:18px;background:repeating-linear-gradient(90deg,#1752ac 0 4px,transparent 4px 7px);transform:skewX(-14deg);margin-right:9px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(30px,4vw,48px);line-height:1.1;letter-spacing:-.045em;margin:34px 0 9px}
.leader{color:#075f55;font-weight:600;margin:4px 0}h2{font-size:27px;letter-spacing:-.03em;margin-top:29px}h3{font-size:19px;margin:1.2em 0 .4em}
p{margin:.5em 0 1em;max-width:79ch;color:#425b6d}
small,.legend{color:#445f74;font-size:14px}
.pan{overflow:auto;padding:3px 0;scrollbar-width:thin}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;text-align:right;white-space:nowrap}
th,td{padding:10px 12px;border-bottom:1px solid #dfe7ef}
th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:white;z-index:1;font-weight:600}
th,th:first-child{color:#39546c;background:#eff5fc;font-weight:570}
tr:hover td{background:#f6f9fc}
td:first-child{padding-left:10px}
.over td,.over th{padding:6px 5px;text-align:center}
.over td:first-child,.over th:first-child{text-align:left;padding-left:10px}
button,select{font:inherit;color:inherit;border:0;background:none;cursor:pointer}
button:focus-visible,select:focus-visible{outline:3px solid #2053a3}
button.cell{display:inline-flex;align-items:center;gap:6px;padding:5px;border-radius:4px}
button.cell:hover{background:#deebfb}
.cell b{font-size:13px;min-width:18px;font-weight:550}
i{display:inline-block;width:7px;height:15px;border-radius:2px;background:#dce4eb}
i.y{background:#087866}i.h{background:linear-gradient(0deg,#087866 50%,#dce4eb 50%)}i.n{background:#cf744b}
.bars{display:inline-flex;gap:2px}
.legend{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0 26px}
nav{display:flex;flex-wrap:wrap;gap:3px;padding:6px;background:#eff5fc;border-radius:9px}
nav button{flex:auto;padding:8px 9px;font-size:15px;font-weight:550;border-radius:6px}
nav button[aria-pressed=true]{background:#123d69;color:white}
nav button:hover:not([aria-pressed=true]){background:#dbe9f9}
a{color:#1752ac}select{border:1px solid #bdd1e3;padding:9px 12px;background:white;border-radius:6px}
#inspect{border-left:4px solid #1752ac;background:#f2f7fb;padding:19px 22px;margin-top:24px}
#inspect h3{margin:0}pre{font:14px/1.55 Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:270px;overflow:auto}
#answer{color:#123d69;font-size:15px}
details{margin:14px 0}summary{cursor:pointer;color:#1752ac}
footer{margin-top:32px;border-top:1px solid #d8e3ed;padding-top:19px}
@media(max-width:680px){main{padding:0 15px 40px}header{gap:2px}small{font-size:12px}p{font-size:15px}th,td{font-size:13px;padding:9px 7px}td:first-child,th:first-child{max-width:132px;white-space:normal}nav button{font-size:14px}#inspect{padding:14px}select{max-width:100%}}
</style>
<main><header><strong>Bilig</strong><small>M2 Pro · 16 GB · Yerel ölçüm</small></header>
<h1>Model karşılaştırması</h1>
<p>Her çizgi bir görevi gösterir. Bir hücre seçerek soruları, yanıtları ve süreleri inceleyebilirsin.</p>
<div id="filter" hidden><label>Tabloda göster &nbsp; <select id="subset"><option value="all">Tüm ölçümler</option><option value="native">Yalnızca MLX-LM</option><option value="old">Önceki tur</option></select></label>
<p id="scope"></p></div>
<div class="pan"><table class="over">@MATRIX@</table></div>
<div class="legend"><i class="y"></i> Doğru <i class="h"></i> Kısmi <i class="n"></i> Hatalı <i></i> Eksik <span>· Türkçe ve dengeli 10, diğerleri 5 puan. JSON şemalı, bağlam uzun tablo. Süreler ms.</span></div>
<nav id="tabs" aria-label="Kategoriler">@TABS@</nav>
@SECTIONS@
<div id="inspect"><div class="line"><h3>Yanıt incelemesi</h3><select aria-label="Model" id="model"></select><select aria-label="Görev" id="task"></select></div>
<details open><summary>İstek ve beklenen sonuç</summary><pre id="question"></pre></details>
<b id="meta"></b><pre id="answer"></pre></div>
<footer>Ön eleme · <a href="RAPOR.md">Ayrıntılı rapor</a> · <a href="raw.jsonl">Ham ölçümler</a> · <a href="scores.json">Puanlar</a></footer>
</main>
<script>
const {models,tasks,data,pairs}=@DATA@, byId=x=>document.getElementById(x);
const model=byId('model'), task=byId('task');
Object.keys(models).forEach(m=>model.add(new Option(models[m],m)));
const subset=byId('subset');
if(Object.keys(pairs).length){
 byId('filter').hidden=false;
 Object.entries(pairs).forEach(([k,v])=>subset.add(new Option(models[v]+' ↔ Native',k)));
 const choose=()=>{
  const key=subset.value;
  const accept=m=>key==='all'||(key==='native'&&m.startsWith('Native '))||(key==='old'&&!m.startsWith('Native '))||m===key||m===pairs[key];
  const shown=Object.keys(models).filter(accept);
  const labels=shown.map(m=>models[m]);
  document.querySelectorAll('tr').forEach(tr=>{if(tr.firstElementChild?.tagName==='TD')tr.hidden=!labels.includes(tr.firstElementChild.textContent)});
  byId('scope').textContent=pairs[key]?'Aynı kaynaktan alınan ağırlıklar. Her iki satırda da aynı 45 görev ölçüldü.':'Native satırları doğrudan MLX-LM, +prefix ise ortak tablo önbelleği kullanır.';
  document.querySelectorAll('.leader').forEach(item=>item.hidden=key!=='all');
  if(!accept(model.value))model.value=shown[0];
  if(task.value)show();
 };
 subset.onchange=choose;choose();
}
function show(){
 const t=tasks[task.value], r=data[model.value]?.[task.value];
 byId('question').textContent=t.q+(t.a?'\\n\\nBeklenen → '+t.a:'');
 byId('meta').textContent=r? r.label:'Ölçüm yok';
 byId('answer').textContent=r?r.text:'';
}
function tab(n,jump){
 document.querySelectorAll('section').forEach(s=>s.hidden=s.id!=='s'+n);
 document.querySelectorAll('nav button').forEach((b,i)=>b.setAttribute('aria-pressed',i===n-1));
 byId('inspect').hidden=n===9;
 if(n!==9){
 task.replaceChildren();
 Object.entries(tasks).sort(([a],[b])=>Number(b.startsWith("schema-")||b.startsWith("long-8192-"))-Number(a.startsWith("schema-")||a.startsWith("long-8192-"))).filter(([k,t])=>t.n===n||(n===3&&t.n<=2)).forEach(([k,t])=>task.add(new Option(t.title,k)));
 show();
 }
 if(jump)byId('tabs').scrollIntoView();
}
model.onchange=task.onchange=show;
document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>tab(i+1,false));
document.querySelectorAll('.cell').forEach(b=>b.onclick=()=>{model.selectedIndex=Number(b.dataset.m);tab(Number(b.dataset.n),true)});
tab(1,false);
</script></html>"""


def generate(path, models, scores, last, md, name):
    leaders = json.loads((path / "leaders.json").read_text())
    labels = dict(GROUPS)
    labels.update(
        json="Serbest JSON",
        schema="Şemalı JSON",
        **{"long-4096": "Kısa tablo", "long-8192": "Uzun tablo"},
    )
    tasks = {}
    data = {}
    titles = [label for k, label in GROUPS] + ["Sistem"]
    for k, t in TASKS.items():
        prompt = t["prompt"]
        if t.get("history"):
            prompt = "\n".join(c for role, c in t["history"]) + "\n" + prompt
        if t.get("system"):
            prompt = t["system"] + "\n" + prompt
        tasks[k] = dict(
            n=SECTIONS[k.rsplit("-", 1)[0]],
            title=labels[k.rsplit("-", 1)[0]] + " · " + str(int(k[-1]) + 1),
            q=prompt,
            a=json.dumps(t["expected"], ensure_ascii=False) if t["expected"] is not None else "",
        )
    matrix = "<tr><th>Model</th>" + "".join("<th>" + label + "</th>" for _, label in GROUPS) + "</tr>"
    for i, m in enumerate(models):
        data[m] = {}
        for k, v in scores[m].items():
            row = last[m, k]
            s = v["score"]
            txt = "\n".join(
                (
                    a["text"]
                    + (
                        " " + json.dumps([c["function"] for c in a["calls"]], ensure_ascii=False)
                        if a["calls"]
                        else ""
                    )
                )
                for a in row.get("steps", [])
            )
            label = {1: "Doğru", 0.5: "Kısmi", 0: "Hatalı", None: "Puanlanmadı"}[s]
            if v.get("cut"):
                label += " · kesildi"
            if v.get("ms"):
                label += f" · {v['ms']:.0f} ms"
            data[m][k] = dict(text=row.get("error", txt), label=label)
        matrix += "<tr><td>" + escape(name(m)) + "</td>"
        for j, (key, label) in enumerate(GROUPS):
            ids = [
                k for k in tasks if k.startswith(key + "-") or (key == "balance" and tasks[k]["n"] <= 2)
            ]
            vs = [scores[m].get(k, {}).get("score") for k in ids]
            bars = "".join('<i class="' + {0: "n", 1: "y", 0.5: "h", None: ""}[v] + '"></i>' for v in vs)
            total = f"{sum(vs)*(2 if key=='turkish' else 1):g}" if None not in vs else "–"
            desc = escape(f"{name(m)} · {label} · {total} puan")
            matrix += f'<td><button class="cell" data-m="{i}" data-n="{j+1}" aria-label="{desc}"><span class="bars">{bars}</span><b>{total}</b></button></td>'
        matrix += "</tr>"
    sections = ""
    for n, chunk in enumerate(md.split("\n## ")[2:], 1):
        lines = chunk.strip().splitlines()
        sections += f'<section id="s{n}" hidden><h2>' + escape(lines[0].split(" · ")[-1]) + "</h2>"
        if n <= 8:
            items = (
                [titles[n - 1]]
                if n not in (6, 8)
                else (["Serbest JSON", "Şemalı JSON"] if n == 6 else ["Kısa tablo", "Uzun tablo"])
            )
            choices = []
            for label in items:
                w = leaders[label]
                choices.append(
                    (label + " · " if len(items) > 1 else "") + (name(w) if w else "Eşiği geçen yok")
                )
            sections += (
                '<div class="leader">Ön eleme &nbsp; / &nbsp; '
                + escape("　 | 　".join(choices))
                + "</div>"
            )
        active = False
        for line in lines[1:] + [""]:
            if line.startswith("|"):
                if line.startswith("|:"):
                    continue
                tag = "td" if active else "th"
                if not active:
                    sections += '<div class="pan"><table>'
                    active = True
                sections += (
                    "<tr>"
                    + "".join(f"<{tag}>{escape(c.strip())}</{tag}>" for c in line.strip("|").split("|"))
                    + "</tr>"
                )
            else:
                if active:
                    sections += "</table></div>"
                    active = False
                if line.startswith("### "):
                    sections += "<h3>" + escape(line[4:]) + "</h3>"
                elif line and not line.startswith("["):
                    sections += "<p>" + escape(line) + "</p>"
        sections += "</section>"
    digests = {m: next(r["digest"] for (k, _), r in last.items() if k == m) for m in models}
    previous = {d: m for m, d in digests.items() if not m.startswith("Native ")}
    pairs = {m: previous[d] for m, d in digests.items() if m.startswith("Native ") and d in previous}
    payload = json.dumps(
        dict(models={m: name(m) for m in models}, tasks=tasks, data=data, pairs=pairs),
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    html = (
        SHELL.replace("@MATRIX@", matrix)
        .replace("@TABS@", "".join("<button>" + t + "</button>" for t in titles))
        .replace("@SECTIONS@", sections)
        .replace("@DATA@", payload)
    )
    (path / "index.html").write_text(html)
