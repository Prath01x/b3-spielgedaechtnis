"""Write match_replay.html: replay a recorded match from its logs (world_trace + llm_trace).

  python3 make_replay.py                  newest 3vs3 match
  python3 make_replay.py --run-id <id>    a specific match
"""

import argparse
import glob
import json
import os

LOGS = os.path.join(os.environ.get("R2K_SRC", "/root/R2K-HSL/core/src"), "logs")
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["soccer_ball", "blue_1", "blue_2", "blue_3", "red_1", "red_2", "red_3"]


def snapshot(raw):
    if isinstance(raw, dict):
        return raw
    return json.loads(raw.replace("'", '"'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--hz", type=float, default=5.0, help="frames per second kept in the replay")
    args = ap.parse_args()
    if args.run_id:
        world = os.path.join(LOGS, f"world_trace_{args.run_id}.jsonl")
    else:
        world = max(glob.glob(os.path.join(LOGS, "world_trace_3vs3_*.jsonl")), key=os.path.getmtime)
    run_id = os.path.basename(world)[len("world_trace_"):-len(".jsonl")]
    llm = os.path.join(LOGS, f"llm_trace_{run_id}.jsonl")

    frames, t0, step, last = [], None, 1.0 / args.hz, -1e9
    for line in open(world, encoding="utf-8"):
        r = json.loads(line)
        ents, t = r.get("entities", {}), r.get("t_wall")
        if any(k not in ents for k in KEYS) or t is None:
            continue
        t0 = t if t0 is None else t0
        if t - last < step:
            continue
        last = t
        ms = r.get("match_state", {})
        frames.append({"t": round(t - t0, 1), "p": [[round(ents[k]["x"], 2), round(ents[k]["y"], 2)] for k in KEYS],
                       "s": [ms.get("blue", 0), ms.get("red", 0)], "st": ms.get("status", "")})

    memory_file = os.path.join(HERE, "results", f"memory_trace_{run_id}.jsonl")
    memory = [json.loads(line) for line in open(memory_file, encoding="utf-8")] if os.path.exists(memory_file) else []
    m = 0
    decisions = []
    if os.path.exists(llm):
        for line in open(llm, encoding="utf-8"):
            r = json.loads(line)
            case = None
            j = next((j for j in range(m, len(memory)) if memory[j]["sys_prompt_hash"] == r.get("sys_prompt_hash")), None)
            if j is not None:  # decisions without memory (goal, foul, ...) have no entry
                case = [memory[j]["case"], memory[j]["distance_m"]]
                m = j + 1
            try:
                a = json.loads(r["raw_response"]).get("assignments", {})
            except (ValueError, AttributeError):
                a = {}
            cmds = {}
            for bot, c in a.items():
                if isinstance(c, dict):
                    act = str(c.get("action", ""))
                    if act.lower() == "kick":
                        cmds[bot] = ["K", c.get("target_x"), c.get("target_y")]
                    elif "x" in c and "y" in c:
                        cmds[bot] = ["M", c["x"], c["y"]]
            decisions.append({"t": round(r["t"] - t0, 1) if t0 else 0, "lat": round(r["latency_ms"] / 1000, 1), "c": cmds,
                              "m": case})

    data = json.dumps({"run": run_id, "frames": frames, "dec": decisions}, separators=(",", ":"))
    label = "mit Gedächtnis (R2K_MEMORY=1)" if memory else "normale Teamversion ohne Gedächtnis"
    page = PAGE.replace("__DATA__", data).replace("__RUN__", run_id).replace("__LABEL__", label)
    out = os.path.join(HERE, f"match_replay_memory_{run_id[-6:]}.html" if memory else "match_replay.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"written {out}: {len(frames)} frames, {len(decisions)} AI decisions, {frames[-1]['t'] if frames else 0} s")


PAGE = r"""<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Match Replay</title><style>
:root{--bg:#faf9f5;--card:#fff;--tx:#1f1e1d;--mu:#6b6a65;--bd:#dedcd4;--blue:#2f7fd1;--red:#d64545;--amb:#e8930c;--grass:#eef5ea}
@media (prefers-color-scheme:dark){:root{--bg:#1f1e1d;--card:#2a2928;--tx:#f0eee6;--mu:#a8a69e;--bd:#45443f;--grass:#24302a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:1000px;margin:0 auto;padding:20px 16px}h1{font-size:22px;margin:0}.mu{color:var(--mu);font-size:13px;overflow-wrap:anywhere}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:12px;margin-top:12px}
svg{width:100%;display:block}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:10px}
button{font:inherit;padding:6px 14px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--tx);cursor:pointer}
input[type=range]{flex:1;min-width:160px}.big{font-size:20px;font-weight:600}
#cmds{font-family:ui-monospace,Consolas,monospace;font-size:13px;white-space:pre-wrap;margin:0}
</style></head><body><main>
<h1>Match-Replay aus den Logs</h1><div class="mu">__RUN__ · __LABEL__ · Gazebo lief ohne Fenster, gezeichnet aus world_trace (Positionen) und llm_trace (KI-Befehle)</div>
<div class="card"><div class="row" style="margin:0"><span class="big" id="score">0 : 0</span><span class="mu" id="info"></span></div>
<svg viewBox="0 0 960 660" id="f" role="img" aria-label="Spielfeld"></svg>
<div class="row"><button id="play">▶ Abspielen</button><button id="spd">Tempo 4×</button><input type="range" id="sl" min="0" value="0"><span class="mu" id="time"></span></div></div>
<div class="card"><div class="mu">Letzter KI-Befehl (Pfeil = Move-Ziel, Ring = Kick) · blau = unser Team, rot = Gegner (Regel-KI), gelb = Ball</div><pre id="cmds">–</pre></div>
<script>
const D=__DATA__,F=D.frames,K=["soccer_ball","blue_1","blue_2","blue_3","red_1","red_2","red_3"];
const X=x=>30+(x+4.5)*100,Y=y=>30+(3-y)*100,svg=document.getElementById("f"),sl=document.getElementById("sl");
sl.max=F.length-1;let i=0,playing=false,speed=4,timer=null;
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v);
function decAt(t){let d=null;for(const x of D.dec){if(x.t<=t)d=x;else break}return d}
function draw(){const fr=F[i];if(!fr)return;const d=decAt(fr.t);let s=`<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5"/></marker></defs>`;
s+=`<rect x="30" y="30" width="900" height="600" fill="var(--grass)" stroke="var(--bd)" stroke-width="2"/><line x1="480" y1="30" x2="480" y2="630" stroke="var(--bd)" stroke-width="2"/><circle cx="480" cy="330" r="60" fill="none" stroke="var(--bd)" stroke-width="2"/>`;
s+=`<rect x="12" y="250" width="18" height="160" fill="none" stroke="var(--blue)" stroke-width="3"/><rect x="930" y="250" width="18" height="160" fill="none" stroke="var(--red)" stroke-width="3"/>`;
const pos={};K.forEach((k,j)=>pos[k]=fr.p[j]);
if(d)for(const b in d.c){const c=d.c[b],p=pos[b];if(!p)continue;if(c[0]==="M")s+=`<line x1="${X(p[0])}" y1="${Y(p[1])}" x2="${X(c[1])}" y2="${Y(c[2])}" stroke="var(--blue)" stroke-width="2" stroke-dasharray="6 5" opacity=".7" marker-end="url(#ar)"/>`;else s+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="26" fill="none" stroke="var(--amb)" stroke-width="4"/>`}
K.forEach((k,j)=>{const[x,y]=fr.p[j];if(k==="soccer_ball")return;const red=k.startsWith("red");s+=red?`<rect x="${X(x)-15}" y="${Y(y)-15}" width="30" height="30" rx="5" fill="var(--red)"/>`:`<circle cx="${X(x)}" cy="${Y(y)}" r="17" fill="var(--blue)"/>`;s+=`<text x="${X(x)}" y="${Y(y)+6}" text-anchor="middle" font-size="17" fill="#fff">${k.slice(-1)}</text>`});
const b=fr.p[0];s+=`<circle cx="${X(b[0])}" cy="${Y(b[1])}" r="10" fill="var(--amb)" stroke="#fff" stroke-width="2"/>`;svg.innerHTML=s;
document.getElementById("score").textContent=`${fr.s[0]} : ${fr.s[1]}`;document.getElementById("time").textContent=`${fr.t.toFixed(1)} s / ${F[F.length-1].t.toFixed(0)} s`;
document.getElementById("info").textContent=`Status: ${fr.st||"–"} · KI-Entscheidungen bis jetzt: ${D.dec.filter(x=>x.t<=fr.t).length} von ${D.dec.length}`;
document.getElementById("cmds").textContent=d?`t = ${d.t} s (KI brauchte ${d.lat} s)`+(d.m?` · Gedächtnis: ${d.m[0]}, ${d.m[1]} m`:"")+`\n`+Object.entries(d.c).map(([k,c])=>c[0]==="M"?`${k}: Move nach (${c[1]}, ${c[2]})`:`${k}: Kick`+(c[1]!=null?` zu (${c[1]}, ${c[2]})`:"")).join("\n"):"noch keine KI-Entscheidung";sl.value=i}
function tick(){if(i>=F.length-1){stop();return}i++;draw()}
function stop(){playing=false;clearInterval(timer);document.getElementById("play").textContent="▶ Abspielen"}
function start(){playing=true;clearInterval(timer);const dt=F.length>1?(F[1].t-F[0].t)*1000/speed:50;timer=setInterval(tick,Math.max(10,dt));document.getElementById("play").textContent="⏸ Pause"}
document.getElementById("play").onclick=()=>playing?stop():start();
document.getElementById("spd").onclick=e=>{speed=speed===4?10:speed===10?1:4;e.target.textContent=`Tempo ${speed}×`;if(playing)start()};
sl.oninput=()=>{i=+sl.value;draw()};draw();
</script></main></body></html>"""

if __name__ == "__main__":
    main()
