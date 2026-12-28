"""Baut baseline_report.html aus messung/*.json. Aufruf: python report.py
Neue Messreihen (z. B. nach den Fixes) erscheinen, sobald messung/<reihe>_<N>.json liegt und die Reihe unten steht."""
import glob, html, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = [("page", "Page, vorher"), ("v3", "V3, vorher"), ("v3fix", "V3, nach den Fixes"), ("pagefix", "Page, nach den Fixes")]
runs, soak = {}, {}
for p in glob.glob(os.path.join(HERE, "messung", "*.json")):
    m = re.fullmatch(r"([a-z0-9]+)_(\d+)(_soak)?\.json", os.path.basename(p))
    r = json.load(open(p))
    if m[3]:
        soak[m[1]] = r
    else:
        runs.setdefault(m[1], {})[int(m[2])] = r
SERIES = [s for s in SERIES if s[0] in runs]
steps = sorted({n for k, _ in SERIES for n in runs[k]})
de = lambda x, d=0: "–" if x is None else f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def zeit(s):
    return f"{s:.0f} s" if s < 120 else f"{s/60:.0f} min" if s < 7200 else f"{s/3600:.1f} h".replace(".", ",")


rows = []
for n in steps:
    for key, name in SERIES:
        r = runs[key].get(n)
        if not r:
            continue
        soll = n * r["actions_target"]
        est = zeit(r["wall_s"]) if r["stop"] == "fertig" else (
            "≈ " + zeit(soll / r["actions_per_s"]) if r["started"] >= n else "nicht bestimmbar")
        rows.append(f"<tr><td>{de(n)}</td><td>{name}</td><td>{r['stop']} ({de(r['wall_s'])} s)</td><td>{de(r['started'])}</td>"
                    f"<td>{de(r['actions'])} / {de(soll)}</td><td>{de(r['results_ok'])}</td><td>{de(r['actions_per_s'],1)}</td>"
                    f"<td>{de(r['cpu_pct'])} %</td><td>{de(r['cpu_ms_per_action'],1)}</td><td>{de(r['rss_peak_mb'])}</td>"
                    f"<td>{de(r['write_mb'])}</td><td>{de(r['lag_ms']['p95'])}</td><td>{est}</td></tr>")
srows = "".join(
    f"<tr><td>{n}</td><td>{de(r['actions'])}</td><td>{r['results_ok']} / 2</td><td>{de(r['wall_s'])} s</td><td>{de(r['cpu_pct'],1)} %</td>"
    f"<td>{de(r['cpu_ms_per_action'],1)}</td><td>{de(r['series'][0]['rss_mb'])} → {de(r['series'][-1]['rss_mb'])}</td><td>{de(r['write_mb'])}</td></tr>"
    for k, n in SERIES if (r := soak.get(k)))
pts = lambda f: [{"key": k, "name": n, "pts": [[x, f(runs[k][x])] for x in steps if x in runs[k] and f(runs[k][x]) is not None]} for k, n in SERIES]
charts = [
    {"title": "Durchsatz", "sub": "Aktionen je Sekunde, alle Sub-Agents zusammen. Höher ist besser.", "log": True, "s": pts(lambda r: r["actions_per_s"])},
    {"title": "CPU je Aktion", "sub": "Millisekunden Rechenzeit. Niedriger ist besser. Bei großen Stufen steckt der Start der Sub-Agents mit drin.", "log": True, "logy": True, "s": pts(lambda r: r["cpu_ms_per_action"] if r["actions"] >= 200 else None)},
    {"title": "CPU-Last", "sub": "Prozent eines Kerns über das Messfenster. 100 % = ein Kern voll.", "log": True, "s": pts(lambda r: r["cpu_pct"])},
    {"title": "Speicher, Spitze", "sub": "MB RSS des Prozesses. Ab 1 000 laufen nach den Fixes mehr als doppelt so viele Sub-Agents gleichzeitig.", "log": True, "s": pts(lambda r: r["rss_peak_mb"])},
    {"title": "Verzögerung der Event-Loop, p95", "sub": "Millisekunden, die jede andere Aufgabe (z. B. die Oberfläche) warten muss. Niedriger ist besser.", "log": True, "logy": True, "s": pts(lambda r: r["lag_ms"]["p95"])},
]
if soak:
    charts.append({"title": "Dauerlauf: Speicher über die Zeit", "sub": "2 Sub-Agents, mindestens 1 000 Aktionen und 3 Minuten. MB RSS.", "log": False, "s": [
        {"key": k, "name": n, "pts": [[p["t"], p["rss_mb"]] for p in soak[k]["series"][::4] + soak[k]["series"][-1:]]} for k, n in SERIES if k in soak]})
legend = "".join(f'<span><i class="k {k}"></i>{n}</span>' for k, n in SERIES)
head = "<tr><th>Sub-Agents</th><th>Stand</th><th>Ende durch</th><th>gestartet</th><th>Aktionen / Soll</th><th>Ergebnisse korrekt</th><th>Aktionen/s</th><th>CPU</th><th>CPU ms/Aktion</th><th>RSS MB</th><th>geschrieben MB</th><th>Loop p95 ms</th><th>Zeit für 200 Aktionen je Sub</th></tr>"
page = f"""<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ISAA Sub-Agents: Lastmessung</title><style>
.viz{{color-scheme:light;--bg:#f6f6f6;--sf:#fff;--tx:#191919;--t2:#666;--gr:#e4e4e4;--page:#257de0;--v3:#f47230;--v3fix:#00b894;--pagefix:#7a4fd6}}
@media(prefers-color-scheme:dark){{.viz{{color-scheme:dark;--bg:#111;--sf:#191919;--tx:#efefef;--t2:#9c9c9c;--gr:#333;--page:#338ced;--v3:#e76624;--v3fix:#00a888;--pagefix:#9470e8}}}}
body{{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,sans-serif}}main{{max-width:1340px;margin:auto;padding:28px 20px}}
h1{{font-size:26px;margin:0 0 6px}}h2{{font-size:19px;margin:34px 0 10px}}h3{{font-size:15px;margin:0}}p{{max-width:75ch}}.s,.t2{{color:var(--t2);font-size:13px}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:16px}}.c{{background:var(--sf);border-radius:10px;padding:16px;position:relative;min-width:0}}
.l{{display:flex;gap:18px;flex-wrap:wrap;margin:10px 0}}.k{{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}}
.page{{background:var(--page)}}.v3{{background:var(--v3)}}.v3fix{{background:var(--v3fix)}}.pagefix{{background:var(--pagefix)}}.k.page,.k.v3{{background:none;border-top:2px dashed var(--page);height:0;width:18px}}.k.v3{{border-color:var(--v3)}}svg{{width:100%;height:auto;display:block}}svg text{{fill:var(--t2);font-size:11px}}
.tip{{position:absolute;pointer-events:none;background:var(--tx);color:var(--sf);padding:6px 9px;border-radius:6px;font-size:12px;display:none;white-space:nowrap}}
.w{{overflow-x:auto;background:var(--sf);border-radius:10px}}table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:7px 10px;text-align:right;border-bottom:1px solid var(--gr);white-space:nowrap}}
th{{color:var(--t2);font-weight:500;white-space:normal;vertical-align:bottom}}th:nth-child(2),td:nth-child(2){{text-align:left}}.d th,.d td{{text-align:right}}.d th:first-child,.d td:first-child{{text-align:left}}</style>
<body class="viz"><main><h1>ISAA Sub-Agents: Lastmessung</h1>
<p>2 bis 10 000 parallele Sub-Agents mit je 200 Aktionen. Die LLM-Antwort kommt aus dem MockRouter nach zufälligen 0,01–0,06 s. Main-Agent, Werkzeuge, VFS und Protokollierung sind echt.</p>
<p><b>Ergebnis:</b> Im Dauerlauf braucht V3 statt 5 008 nur noch 214 MB, der Speicher bleibt über die Zeit nahezu flach. Bei 500 Sub-Agents ist V3 rund 4-mal und Page rund 11-mal so schnell wie vorher.</p>
<p><b>Ab 2 500 starten nicht alle:</b> Im Messfenster von 120 s starten jetzt etwa 2 300 (V3) bzw. 2 100 (Page) Sub-Agents, vorher 1 000 bzw. 800. Die Punkte rechts davon zeigen also diese Anzahl, nicht 10 000. Gestrichelt = vorher, durchgezogen = nach den Fixes.</p>
<div class="l">{legend}</div><div class="g" id="g"></div>
<h2>Alle Werte</h2><div class="w"><table>{head}{''.join(rows)}</table></div>
<p class="s">„≈“ ist hochgerechnet, nur wenn alle Sub-Agents liefen: Soll-Aktionen geteilt durch den gemessenen Durchsatz im Messfenster (60 s, ab 2 500 Sub-Agents 120 s), Startphase eingerechnet. Speichergrenze je Lauf: 10 GB, ab 2 500 Sub-Agents 6,5 GB.</p>
<h2>Dauerlauf: 2 Sub-Agents, mindestens 1 000 Aktionen und 3 Minuten</h2><div class="w"><table class="d"><tr><th>Stand</th><th>Aktionen</th><th>Ergebnisse korrekt</th><th>Dauer</th><th>CPU</th><th>CPU ms/Aktion</th><th>RSS MB Anfang → Ende</th><th>geschrieben MB</th></tr>{srows}</table></div>
<p class="s">Umgebung: 4 Kerne, 15 GB RAM, Python 3.13, je Lauf ein eigener Prozess. Page und V3 liefen je Stufe gleichzeitig. Narrator, Docker und LSP waren aus. Ein echtes LLM antwortet langsamer: Dann ist die CPU weniger ausgelastet, der Speicherbedarf bleibt. Skript: bench_sub_agents.py, Rohdaten: messung/.</p>
</main><script>const C={json.dumps(charts, ensure_ascii=False)};
const NS='http://www.w3.org/2000/svg',f=v=>v.toLocaleString('de-DE',{{maximumFractionDigits:v<100?1:0}});
function el(p,t,a,x){{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;p.append(e);return e}}
for(const c of C){{const d=document.createElement('div');d.className='c';const h=document.createElement('h3');h.textContent=c.title;const s=document.createElement('div');s.className='s';s.textContent=c.sub;d.append(h,s);
const W=520,H=250,L=52,R=24,T=14,B=30,v=el(d,'svg',{{viewBox:`0 0 ${{W}} ${{H}}`,role:'img','aria-label':c.title}});
const all=c.s.flatMap(q=>q.pts),X=[...new Set(all.map(p=>p[0]))].sort((a,b)=>a-b),mx=Math.max(...all.map(p=>p[1])),lx=c.log?Math.log10:x=>x;
const x0=lx(X[0]),x1=lx(X.at(-1)),x=k=>L+(W-L-R)*(lx(k)-x0)/((x1-x0)||1);let y,ticks;
if(c.logy){{const a=Math.floor(Math.log10(Math.min(...all.map(p=>p[1])))),b=Math.ceil(Math.log10(mx));y=k=>H-B-(H-T-B)*(Math.log10(k)-a)/(b-a);ticks=[];for(let i=a;i<=b;i++)ticks.push(10**i)}}
else{{const m=10**Math.floor(Math.log10(mx)),st=[.2,.5,1,2,5].map(k=>k*m).find(k=>mx/k<=5),top=Math.ceil(mx/st)*st;y=k=>H-B-(H-T-B)*k/top;ticks=[];for(let i=0;i<=top+1e-9;i+=st)ticks.push(i)}}
for(const t of ticks){{el(v,'line',{{x1:L,x2:W-R,y1:y(t),y2:y(t),stroke:'var(--gr)'}});el(v,'text',{{x:L-7,y:y(t)+4,'text-anchor':'end'}},f(t))}}
const xt=c.log?X.filter(k=>[2,10,50,250,1000,2500,10000].includes(k)):[0,60,120,180,240];for(const k of xt)el(v,'text',{{x:x(Math.max(k,X[0])),y:H-9,'text-anchor':'middle'}},f(k)+(c.log?'':' s'));
const g=el(v,'line',{{y1:T,y2:H-B,stroke:'var(--t2)',visibility:'hidden'}});
for(const q of c.s){{el(v,'path',{{d:'M'+q.pts.map(p=>x(p[0])+' '+y(p[1])).join('L'),fill:'none',stroke:`var(--${{q.key}})`,'stroke-width':2,'stroke-dasharray':q.key.endsWith('fix')?'none':'5 4','stroke-linejoin':'round','stroke-linecap':'round'}});if(c.log)for(const p of q.pts)el(v,'circle',{{cx:x(p[0]),cy:y(p[1]),r:4,fill:`var(--${{q.key}})`,stroke:'var(--sf)','stroke-width':2}})}}
const tip=document.createElement('div');tip.className='tip';d.append(tip);
v.addEventListener('pointermove',e=>{{const r=v.getBoundingClientRect(),px=(e.clientX-r.left)*W/r.width,k=X.reduce((a,b)=>Math.abs(x(b)-px)<Math.abs(x(a)-px)?b:a);g.setAttribute('x1',x(k));g.setAttribute('x2',x(k));g.setAttribute('visibility','visible');
tip.replaceChildren();const l=[c.log?f(k)+' Sub-Agents':f(k)+' s'];for(const q of c.s){{const p=q.pts.reduce((a,b)=>Math.abs(b[0]-k)<Math.abs(a[0]-k)?b:a);if(!c.log||p[0]===k)l.push(q.name+': '+f(p[1]))}}
for(const t of l){{const z=document.createElement('div');z.textContent=t;tip.append(z)}}tip.style.display='block';const dr=d.getBoundingClientRect(),q=e.clientX-dr.left;tip.style.left=Math.max(4,Math.min(q+14,dr.width-tip.offsetWidth-4))+'px';tip.style.top=(e.clientY-dr.top+16)+'px'}});
v.addEventListener('pointerleave',()=>{{tip.style.display='none';g.setAttribute('visibility','hidden')}});document.getElementById('g').append(d)}}</script></body></html>"""
open(os.path.join(HERE, "baseline_report.html"), "w", encoding="utf-8").write(page)
print("Stufen:", steps, "Dauerlauf:", list(soak))
