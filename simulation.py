# Route simulation for the user interface: what every truck and drone is doing at every minute.
# The timing rules are exactly the ones in model.py (truck_routes / drone_trip); test_model.py checks this.
import json

import numpy as np

from model import BATTERY, DRONE_CAP, DRONE_SPEED, TRUCK_SPEED, DRONE_WEIGHT, POWER_C, truck_routes, delivery_loads

COLORS = ["#1f77b4", "#e6550d", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
          "#bcbd22", "#393b79", "#ad494a", "#637939", "#7b4173", "#3182bd", "#31a354", "#756bb1"]


def clock(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def timeline(p, sol):
    """Every vehicle as a list of segments: dict(a, b, kind, text, x0, y0, x1, y1, load, e0, e1).
    a, b = start / end minute; (x0, y0) -> (x1, y1) = movement; load = kg on board; e0, e1 = energy used (Wh)."""
    loads = delivery_loads(p, sol)
    _, _, ready, routes = truck_routes(p, loads)

    def seg(a, b, kind, text, start, end, load=0.0, e0=0.0, e1=0.0):
        return dict(a=float(a), b=float(b), kind=kind, text=text, x0=float(start[0]), y0=float(start[1]),
                    x1=float(end[0]), y1=float(end[1]), load=float(load), e0=float(e0), e1=float(e1))

    trucks = []
    for d, order in routes:
        t, pos, load = 0.0, p.depots[d], float(sum(loads[s] for s in order))
        segs = []
        for s in order:
            arrive = t + 60 * np.linalg.norm(p.sats[s] - pos) / TRUCK_SPEED
            segs.append(seg(t, arrive, "drive", f"driving to hub S{s}", pos, p.sats[s], load))
            t, pos = arrive + p.service_sat[s], p.sats[s]
            segs.append(seg(arrive, t, "unload", f"unloading {loads[s]:.1f} kg of parcels at hub S{s}", pos, pos, load))
            load -= loads[s]
        back = t + 60 * np.linalg.norm(p.depots[d] - pos) / TRUCK_SPEED
        segs.append(seg(t, back, "drive", "driving back to the depot (empty)", pos, p.depots[d], 0.0))
        trucks.append(dict(depot=d, order=order, segs=segs))

    k = 60.0 / DRONE_SPEED
    drones, served = [], {}
    for sat, route in sol:
        load = sum(p.demand[c] for c in route if not p.pickup[c])
        c = route[0]
        t = max(ready[sat], p.e[c] - k * p.d_cs[c, sat])      # take-off (no hovering before the 1st customer)
        pos, energy, segs = p.sats[sat], 0.0, []
        for c in route:
            fly = k * np.linalg.norm(p.customers[c] - pos)
            power = (DRONE_WEIGHT + load) ** 1.5 * POWER_C
            arrive = t + fly
            segs.append(seg(t, arrive, "fly", f"flying to customer {c}", pos, p.customers[c], load,
                            energy, energy + power * fly / 60))
            energy += power * fly / 60
            pos = p.customers[c]
            start = max(arrive, p.e[c])
            if start > arrive:                                # hover until the time window opens
                segs.append(seg(arrive, start, "hover",
                                f"hovering above customer {c}: its time window opens at {clock(p.e[c])}",
                                pos, pos, load, energy, energy + power * (start - arrive) / 60))
                energy += power * (start - arrive) / 60
            t = start + p.service[c]
            what = f"picking up {p.demand[c]:.1f} kg from" if p.pickup[c] else f"delivering {p.demand[c]:.1f} kg to"
            segs.append(seg(start, t, "service", f"{what} customer {c}", pos, pos, load, energy, energy))
            served[c] = (arrive, t)
            load += p.demand[c] if p.pickup[c] else -p.demand[c]
        end_sat = int(p.return_sat[route[-1]])
        fly = k * np.linalg.norm(p.sats[end_sat] - pos)
        e_back = (DRONE_WEIGHT + load) ** 1.5 * POWER_C * fly / 60
        segs.append(seg(t, t + fly, "fly", f"flying back to hub S{end_sat}", pos, p.sats[end_sat], load,
                        energy, energy + e_back))
        energy += e_back
        drones.append(dict(sat=sat, end_sat=end_sat, route=route, segs=segs, energy=energy))
    end = max([v["segs"][-1]["b"] for v in trucks + drones] + [0.0])
    return dict(trucks=trucks, drones=drones, served=served, end=end)


def events(p, tl):
    """The story of the solution in plain sentences: [(minute, vehicle, sentence), ...] in time order."""
    out = []
    for i, tr in enumerate(tl["trucks"]):
        name = f"Truck {i + 1}"
        out.append((0.0, name, f"leaves depot {tr['depot']} with {tr['segs'][0]['load']:.1f} kg of parcels"))
        for s in tr["segs"]:
            if s["kind"] == "unload":
                out.append((s["a"], name, s["text"].replace("unloading", "arrives and unloads")))
        out.append((tr["segs"][-1]["b"], name, "is back at the depot"))
    for i, dr in enumerate(tl["drones"]):
        name = f"Drone {i + 1}"
        out.append((dr["segs"][0]["a"], name, f"takes off from hub S{dr['sat']} with {dr['segs'][0]['load']:.1f} kg"))
        for s in dr["segs"]:
            if s["kind"] == "hover":
                out.append((s["a"], name, s["text"].replace("hovering", "arrives early and hovers")))
            elif s["kind"] == "service":
                c = int(s["text"].split()[-1])
                out.append((s["a"], name, s["text"].replace("picking up", "picks up").replace("delivering", "delivers")
                            + f" (time window {clock(p.e[c])}-{clock(p.l[c])}: on time)"))
        out.append((dr["segs"][-1]["b"], name, f"lands at hub S{dr['end_sat']}, battery used "
                    f"{dr['energy']:.0f} of {BATTERY:.0f} Wh"))
    return sorted(out, key=lambda e: e[0])


def html(p, sol, height=640):
    """Self-contained animated page (canvas + plain JavaScript) for st.components.v1.html."""
    tl = timeline(p, sol)
    vehicles = [dict(name=f"Truck {i + 1}", type="truck", color="#444444", segs=tr["segs"])
                for i, tr in enumerate(tl["trucks"])]
    vehicles += [dict(name=f"Drone {i + 1}", type="drone", color=COLORS[i % len(COLORS)], segs=dr["segs"],
                      start=dr["sat"], end=dr["end_sat"]) for i, dr in enumerate(tl["drones"])]
    data = dict(
        depots=p.depots.tolist(), sats=p.sats.tolist(), end=tl["end"], battery=BATTERY, cap=DRONE_CAP,
        customers=[dict(x=float(p.customers[c, 0]), y=float(p.customers[c, 1]), pick=bool(p.pickup[c]),
                        e=float(p.e[c]), l=float(p.l[c]),
                        s=float(tl["served"][c][1] - p.service[c]) if c in tl["served"] else None,
                        done=float(tl["served"][c][1]) if c in tl["served"] else None) for c in range(p.n)],
        vehicles=vehicles,
        events=[dict(t=t, v=v, txt=txt) for t, v, txt in events(p, tl)])
    return PAGE.replace("__DATA__", json.dumps(data)).replace("__H__", str(height))


PAGE = r"""
<div id="sim" style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#222">
 <div style="display:flex;gap:12px;align-items:center;margin-bottom:6px">
  <button id="play" style="font-size:16px;padding:6px 16px;border-radius:8px;border:1px solid #aaa;background:#fff;cursor:pointer">&#9654; Play</button>
  <button id="restart" style="font-size:16px;padding:6px 12px;border-radius:8px;border:1px solid #aaa;background:#fff;cursor:pointer">&#8634;</button>
  <label style="font-size:14px">Speed
   <select id="speed" style="font-size:14px"><option value="5">slow</option><option value="12" selected>normal</option><option value="30">fast</option></select></label>
  <input id="slider" type="range" min="0" step="0.5" style="flex:1">
 </div>
 <div style="display:flex;gap:12px">
  <canvas id="map" style="border:1px solid #ddd;border-radius:10px;background:#fafaf7"></canvas>
  <div id="panel" style="flex:1;min-width:230px;font-size:13px;overflow-y:auto"></div>
 </div>
 <div style="font-size:13px;margin-top:6px;display:flex;gap:16px;flex-wrap:wrap">
  <span>&#127981; depot (trucks start here)</span>
  <span><b style="background:#333;color:#fff;padding:0 4px;border-radius:3px">S1</b> hub (satellite, drones start here)</span>
  <span><b style="color:#2b7bba">&#9660;</b> customer receives a parcel</span>
  <span><b style="color:#e6550d">&#9650;</b> customer sends a parcel</span>
  <span><span style="color:#b5b5b5">&#9679;</span> not yet</span>
  <span><span style="color:#f5b800">&#9679;</span> waiting now (time window open)</span>
  <span><span style="color:#2e9e44">&#9679;</span> done</span>
 </div>
</div>
<script>
const D = __DATA__;
const H = __H__;
const cv = document.getElementById("map"), ctx = cv.getContext("2d");
const panel = document.getElementById("panel"), slider = document.getElementById("slider");
const W = Math.max(420, Math.min(760, document.body.clientWidth - 260));
cv.width = W; cv.height = H - 110; panel.style.height = (H - 110) + "px";
slider.max = D.end;
let t = 0, playing = false, last = null;

// ---- map scale
const pts = [...D.depots, ...D.sats, ...D.customers.map(c => [c.x, c.y])];
const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
const minx = Math.min(...xs), maxx = Math.max(...xs), miny = Math.min(...ys), maxy = Math.max(...ys);
const sc = Math.min((cv.width - 70) / (maxx - minx || 1), (cv.height - 70) / (maxy - miny || 1));
const X = x => 35 + (x - minx) * sc + ((cv.width - 70) - (maxx - minx) * sc) / 2;
const Y = y => cv.height - 35 - (y - miny) * sc - ((cv.height - 70) - (maxy - miny) * sc) / 2;
const clock = m => String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(Math.floor(m % 60)).padStart(2, "0");

function state(v, t) {   // where is the vehicle and what is it doing at time t
  const s = v.segs, first = s[0], lastS = s[s.length - 1];
  if (t < first.a) return {phase: "before", x: first.x0, y: first.y0};
  if (t > lastS.b) return {phase: "after", x: lastS.x1, y: lastS.y1, e: lastS.e1};
  for (const g of s) if (t <= g.b) {
    const f = g.b > g.a ? (t - g.a) / (g.b - g.a) : 1;
    return {phase: "busy", seg: g, x: g.x0 + f * (g.x1 - g.x0), y: g.y0 + f * (g.y1 - g.y0),
            e: g.e0 + f * (g.e1 - g.e0)};
  }
}

function drawDrone(x, y, color, label) {
  ctx.strokeStyle = color; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(x - 9, y - 9); ctx.lineTo(x + 9, y + 9); ctx.moveTo(x + 9, y - 9); ctx.lineTo(x - 9, y + 9); ctx.stroke();
  for (const [dx, dy] of [[-9, -9], [9, -9], [-9, 9], [9, 9]]) {
    ctx.beginPath(); ctx.arc(x + dx, y + dy, 5, 0, 7); ctx.fillStyle = "white"; ctx.fill(); ctx.lineWidth = 2; ctx.stroke();
  }
  ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fillStyle = color; ctx.fill();
  ctx.font = "bold 12px sans-serif"; ctx.fillStyle = color; ctx.textAlign = "center"; ctx.fillText(label, x, y - 18);
}

function draw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  // truck roads
  ctx.setLineDash([8, 6]); ctx.strokeStyle = "#999"; ctx.lineWidth = 3;
  for (const v of D.vehicles) if (v.type === "truck") {
    ctx.beginPath(); ctx.moveTo(X(v.segs[0].x0), Y(v.segs[0].y0));
    for (const g of v.segs) ctx.lineTo(X(g.x1), Y(g.y1)); ctx.stroke();
  }
  ctx.setLineDash([]);
  // drone trails: the part already flown (solid); the rest of an active trip (dotted)
  for (const v of D.vehicles) if (v.type === "drone") {
    const st = state(v, t); if (st.phase === "before") continue;
    ctx.strokeStyle = v.color; ctx.globalAlpha = st.phase === "after" ? 0.25 : 0.9; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(X(v.segs[0].x0), Y(v.segs[0].y0));
    for (const g of v.segs) { if (g.a > t) break; if (g.b <= t) ctx.lineTo(X(g.x1), Y(g.y1)); }
    ctx.lineTo(X(st.x), Y(st.y)); ctx.stroke();
    if (st.phase === "busy") {
      ctx.setLineDash([3, 5]); ctx.globalAlpha = 0.6; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(X(st.x), Y(st.y));
      for (const g of v.segs) if (g.b > t) ctx.lineTo(X(g.x1), Y(g.y1)); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.globalAlpha = 1;
  }
  // customers
  D.customers.forEach((c, i) => {
    let col = "#c4c4c4";
    if (c.done !== null && t >= c.done) col = "#2e9e44"; else if (t >= c.e && t <= c.l) col = "#f5b800";
    const x = X(c.x), y = Y(c.y), busy = c.s !== null && t >= c.s && t < c.done;
    if (busy) { ctx.beginPath(); ctx.arc(x, y, 17 + 3 * Math.sin(t * 3), 0, 7); ctx.strokeStyle = "#2e9e44"; ctx.lineWidth = 3; ctx.stroke(); }
    ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.fillStyle = col; ctx.fill();
    ctx.strokeStyle = c.pick ? "#e6550d" : "#2b7bba"; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.fillStyle = c.pick ? "#e6550d" : "#2b7bba"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(c.pick ? "▲" : "▼", x, y + 4);
    ctx.fillStyle = "#555"; ctx.font = "10px sans-serif"; ctx.fillText(i, x + 15, y - 9);
    if (col === "#2e9e44") { ctx.fillStyle = "white"; ctx.font = "bold 12px sans-serif"; ctx.fillText("✓", x, y + 4); }
  });
  // depots and hubs
  ctx.textAlign = "center";
  for (const d of D.depots) { ctx.font = "26px sans-serif"; ctx.fillText("🏭", X(d[0]), Y(d[1]) + 9); }
  D.sats.forEach((s, i) => {
    const x = X(s[0]), y = Y(s[1]);
    ctx.fillStyle = "#333"; ctx.beginPath(); ctx.roundRect(x - 15, y - 12, 30, 24, 5); ctx.fill();
    ctx.fillStyle = "white"; ctx.font = "bold 12px sans-serif"; ctx.fillText("S" + i, x, y + 4);
  });
  // vehicles
  for (const v of D.vehicles) {
    const st = state(v, t);
    if (v.type === "truck") {
      if (st.phase === "after") continue;
      ctx.font = "28px sans-serif"; ctx.fillText("🚚", X(st.x), Y(st.y) - 4);
      ctx.font = "bold 11px sans-serif"; ctx.fillStyle = "#333"; ctx.fillText(v.name, X(st.x), Y(st.y) + 18);
    } else if (st.phase === "busy") drawDrone(X(st.x), Y(st.y), v.color, v.name.replace("Drone ", "D"));
  }
  // big clock
  ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(8, 8, 150, 46);
  ctx.fillStyle = "#222"; ctx.textAlign = "left"; ctx.font = "bold 26px sans-serif"; ctx.fillText(clock(t), 16, 40);
  ctx.font = "11px sans-serif"; ctx.fillText("minute " + Math.round(t), 102, 40);
  drawPanel();
}

function bar(value, max, color) {
  const w = Math.max(0, Math.min(100, 100 * value / max));
  return `<div style="background:#eee;border-radius:4px;height:8px;width:100%"><div style="background:${color};width:${w}%;height:8px;border-radius:4px"></div></div>`;
}

function drawPanel() {
  const served = D.customers.filter(c => c.done !== null && t >= c.done).length;
  const active = [], waiting = [], finished = [];
  for (const v of D.vehicles) {
    const st = state(v, t);
    (st.phase === "busy" ? active : st.phase === "before" ? waiting : finished).push([v, st]);
  }
  let h = `<div style="font-size:15px;margin-bottom:6px"><b>${served} / ${D.customers.length}</b> customers served</div>`;
  h += bar(served, D.customers.length, "#2e9e44");
  h += `<div style="margin:10px 0 4px;font-weight:bold">Right now</div>`;
  if (!active.length) h += `<div style="color:#888">${t >= D.end ? "All vehicles have finished." : "No vehicle is moving."}</div>`;
  for (const [v, st] of active) {
    h += `<div style="border-left:4px solid ${v.color};padding:4px 8px;margin-bottom:6px;background:#fff;border-radius:4px">
          <b>${v.type === "truck" ? "🚚 " : ""}${v.name}</b>: ${st.seg.text}`;
    if (v.type === "drone") {
      const left = D.battery - st.e;
      h += `<div style="margin-top:4px">parcels on board: ${st.seg.load.toFixed(1)} of ${D.cap} kg</div>${bar(st.seg.load, D.cap, "#2b7bba")}
            <div style="margin-top:3px">battery left: ${Math.round(100 * left / D.battery)} %</div>${bar(left, D.battery, left < 0.2 * D.battery ? "#d62728" : "#2e9e44")}`;
    }
    h += `</div>`;
  }
  const names = l => l.map(([v]) => v.name.replace("Drone ", "D").replace("Truck ", "T")).join(", ");
  if (waiting.length) h += `<div style="color:#666;margin-top:4px">Not started yet: ${names(waiting)}</div>`;
  if (finished.length) h += `<div style="color:#666">Finished: ${names(finished)}</div>`;
  const ev = D.events.filter(e => e.t <= t).slice(-5).reverse();
  h += `<div style="margin:10px 0 4px;font-weight:bold">What just happened</div>`;
  for (const e of ev) h += `<div style="margin-bottom:3px"><span style="color:#888">${clock(e.t)}</span> <b>${e.v}</b> ${e.txt}</div>`;
  panel.innerHTML = h;
}

function frame(now) {
  if (playing) {
    if (last !== null) t = Math.min(D.end, t + (now - last) / 1000 * Number(document.getElementById("speed").value));
    last = now; slider.value = t; draw();
    if (t >= D.end) { playing = false; document.getElementById("play").innerHTML = "&#9654; Play"; }
  }
  requestAnimationFrame(frame);
}
document.getElementById("play").onclick = () => {
  if (t >= D.end) t = 0;
  playing = !playing; last = null;
  document.getElementById("play").innerHTML = playing ? "&#10074;&#10074; Pause" : "&#9654; Play";
};
document.getElementById("restart").onclick = () => { t = 0; slider.value = 0; draw(); };
slider.oninput = () => { t = Number(slider.value); draw(); };
draw(); requestAnimationFrame(frame);
</script>
"""
