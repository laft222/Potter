const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";

export function svg(tag, attributes = {}, value = "") {
  const node = document.createElementNS(NS, tag);
  for (const [key, field] of Object.entries(attributes)) node.setAttribute(key, field);
  if (value) node.textContent = value;
  return node;
}

export function path(cubics) {
  return `M ${cubics[0][0].join(" ")} ${cubics.map((c) => "C " + c.slice(1).flat().join(" ")).join(" ")}`;
}

function locate(length, passed) {
  let lo = 0, hi = length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (passed(mid)) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

function sample(events, t, trail=false, layers=null) {
  if (!events.length) return null;
  const eventIndex = locate(events.length, (i) => events[i].samples.t_s.at(-1) >= t);
  const event = events[eventIndex];
  const ink = layers?.get(eventIndex);
  const data = event.samples;
  const i = locate(data.t_s.length, (j) => data.t_s[j] >= t);
  const j = Math.max(0, i-1);
  const weight = i === j ? 1 : (t-data.t_s[j]) / (data.t_s[i]-data.t_s[j]);
  const blend = (a,b) => a + (b-a)*Math.max(0, Math.min(1, weight));
  const xy = data.xy_mm[i].map((a,n) => blend(data.xy_mm[j][n], a));
  return {
    xy,
    air: trail && event.state === "pen_up" ? [...data.xy_mm.slice(0,i).filter((_,k)=>k%3===0),xy] : null,
    p: blend(data.pressure_rel[j], data.pressure_rel[i]),
    v: blend(data.speed_mm_s[j], data.speed_mm_s[i]),
    a: Math.hypot(...data.accel_mm_s2[i].map((a,n) => blend(data.accel_mm_s2[j][n], a))),
    heading: blend(data.heading_deg[j], data.heading_deg[i]),
    state: event.state,
    jerk: data.jerk_mm_s3 ? Math.hypot(...data.jerk_mm_s3[i].map((a,n) => blend(data.jerk_mm_s3[j][n],a))) : 0,
    requested: data.requested_speed_mm_s ? blend(data.requested_speed_mm_s[j],data.requested_speed_mm_s[i]) : null,
    capped: data.capped_speed_mm_s ? blend(data.capped_speed_mm_s[j],data.capped_speed_mm_s[i]) : null,
    width: ink ? blend(ink.width_mm[j],ink.width_mm[i]) : 0,
    density: ink ? blend(ink.optical_density[j],ink.optical_density[i]) : 0,
    height: data.height_rel && blend(data.height_rel[j], data.height_rel[i]),
  };
}

export function timeline({ cursor, view }) {
  const input = $("seek");
  const play = $("play");
  const canvas = $("animation");
  const ctx = canvas.getContext("2d");
  let events = [], duration = 0, time = 0, mode = false, frame = null, last = 0, rhythm = false;
  let paintedTo = -1, eventAt = 0, segment = 1, layers = new Map(), color = [];
  const exact = $("seek-time");
  const graphCursors = [];
  let graphWindow = null;
  const playbackRate = $("speed");
  const label = $("cursor-status");

  function clear() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    eventAt = 0;
    segment = 1;
    paintedTo = -1;
  }

  function mark(a, b, width, depth) {
    if (width <= 0 || depth <= 0) return;
    ctx.lineWidth = width;
    ctx.strokeStyle = color.length
      ? `rgb(${color.map((c) => Math.round(255*Math.exp(-depth*c))).join(",")})`
      : "#26302e";
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    if (a[0] === b[0] && a[1] === b[1]) ctx.lineTo(b[0] + 0.0001, b[1]);
    ctx.stroke();
  }

  function draw(until) {
    if (until < paintedTo) clear();
    ctx.lineCap = "round";
    while (eventAt < events.length) {
      const row = events[eventAt], data = row.samples;
      if (data.t_s[0] > until) break;
      if (row.state === "pen_up") {
        if (data.t_s.at(-1) > until) break;
      } else {
        const layer = layers.get(eventAt);
        for (; segment < data.t_s.length && data.t_s[segment] <= until; segment++) {
          const j = segment;
          const width = layer ? (layer.width_mm[j]+layer.width_mm[j-1])/2 : 0.27;
          const depth = layer ? (layer.optical_density[j]+layer.optical_density[j-1])/2 : 2.7;
          mark(data.xy_mm[j-1], data.xy_mm[j], width, depth);
        }
        if (segment < data.t_s.length) break;
      }
      segment = 1;
      eventAt++;
    }
    paintedTo = until;
  }

  function paintCursor() {
    const s = mode ? sample(events, time, true) : null;
    cursor(s);
    if (s) {
      label.textContent = `XY ${s.xy.map((x) => x.toFixed(1)).join(", ")} mm · ${s.v.toFixed(0)} mm/s · 筆圧 ${s.p.toFixed(2)} · ${s.state === "pen_up" ? "離筆" : "接触"}`;
      if (s.height !== undefined) label.textContent += ` · 相対高さ ${s.height.toFixed(2)}`;
    } else {
      label.textContent = "XY —";
    }
    const [a,b] = graphWindow || [0,duration];
    const within = mode && b > a && time >= a && time <= b;
    for (const line of graphCursors) {
      const x = 92 + (within ? (time-a)/(b-a) : 0) * 499;
      line.setAttribute("x1", x);
      line.setAttribute("x2", x);
      line.setAttribute("visibility", within ? "visible" : "hidden");
    }
  }

  function render() {
    input.value = time;
    if (document.activeElement !== exact) exact.value = time.toFixed(2);
    $("time").textContent = `/ ${duration.toFixed(1)} 秒`;
    if (mode) draw(time);
    paintCursor();
  }

  function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = "▶";
    play.setAttribute("aria-label", "再生");
  }

  function tick(now) {
    time = Math.min(duration, time + (now-last) * Number(playbackRate.value) / 1000);
    last = now;
    render();
    if (time >= duration) pause();
    else frame = requestAnimationFrame(tick);
  }

  function start() {
    if (!duration) return;
    if (frame !== null) return pause();
    if (!mode || time >= duration) time = 0;
    mode = true;
    view(mode);
    last = performance.now();
    render();
    frame = requestAnimationFrame(tick);
    play.textContent = "Ⅱ";
    play.setAttribute("aria-label", "一時停止");
  }

  function stop() {
    pause();
    mode = false;
    time = 0;
    clear();
    view(false);
    render();
  }

  function graphs() {
    const host = $("graphs");
    host.replaceChildren();
    graphCursors.length = 0;
    $("graph-scope").hidden = !graphWindow;
    if (!duration) return;
    const [from,to] = graphWindow || [0,duration];
    const span = to-from;
    if (graphWindow) $("graph-time-range").textContent = `選択筆画の前後 · ${from.toFixed(2)}–${to.toFixed(2)} 秒`;
    const series = [
      ["相対筆圧", "p", "#1f7454"],
      ["速度 mm/s", "v", "#3c6c8a"],
      ["加速度 mm/s²", "a", "#a96949"],
    ];
    const bins = Math.min(950, Math.max(480, Math.ceil(span*28)));
    if (rhythm) series.push(["ジャーク mm/s³", "jerk", "#886397"],["線幅 mm", "width", "#3d7784"],["光学濃度", "density", "#735a40"]);
    const points = Array.from({length: bins}, (_, i) => sample(events, from + i*span/(bins-1), false, layers));
    for (const [name,key,stroke] of series) {
      const graph = svg("svg", { viewBox: "0 0 600 56", class: "graph", role: "img", "aria-label": name });
      const max = key === "p" ? 1 : Math.max(key === "width" ? 0.1 : 1,
        ...points.map((item) => key === "v" && rhythm ? Math.max(item.v,item.requested || 0,item.capped || 0) : item[key]));
      if (key === "v" && rhythm) graph.append(svg("text",{x:154,y:8,fill:"#5a6f64","font-size":8},"実線 実速度 · 破線 要求 · 点線 曲率制約後"));
      graph.append(svg("text", { x: 2, y: 27, fill: "#39564c", "font-size": 11 }, name));
      graph.append(svg("text", { x: 2, y: 44, fill: "#596d64", "font-size": 9 }, `0–${max.toFixed(["p","width","density"].includes(key) ? 2 : 0)}`));
      for (const y of [9,27,45]) graph.append(svg("path", { d: `M92 ${y}H591`, stroke: "#dfe8e1" }));
      const line = points.map((s,i) => `${(92+i*499/(bins-1)).toFixed(1)},${(45-s[key]/max*36).toFixed(1)}`);
      graph.append(svg("polyline", { points: line.join(" "), stroke, fill: "none", "stroke-width": 1.05 }));
      if (key === "v" && rhythm) {
        for (const [field, dash] of [["requested","3 2"],["capped","1 2"]]) {
          const fragments = [];
          points.forEach((row,i) => {
            if (row[field] !== null) fragments.push(`${i && points[i-1][field] !== null ? "L" : "M"}${92+i*499/(bins-1)} ${45-row[field]/max*36}`);
          });
          graph.append(svg("path",{d:fragments.join(""),fill:"none",stroke:field==="requested"?"#926349":"#628775","stroke-width":1,"stroke-dasharray":dash}));
        }
        for (const row of events) {
          if (!row.phrase_prep_s) continue;
          const a = Math.max(from,row.samples.t_s[0]), b = Math.min(to,row.samples.t_s.at(-1));
          if (b > a) graph.append(svg("rect",{x:92+(a-from)/span*499,y:10,width:(b-a)/span*499,height:35,fill:"#d7cf89",opacity:.23}));
        }
      }
      const seekLine = svg("line", {x1: 92, x2: 92, y1: 5, y2: 48, stroke: "#32584b", "stroke-dasharray": "2 2"});
      graph.append(seekLine);
      graphCursors.push(seekLine);
      host.append(graph);
    }
    paintCursor();
  }

  play.addEventListener("click", start);
  function seek(value) {
    if (!Number.isFinite(value)) return;
    pause();
    mode = true;
    time = Math.max(0, Math.min(duration,value));
    view(true);
    render();
  }
  input.addEventListener("input", () => seek(input.valueAsNumber));
  exact.addEventListener("change", () => {
    seek(exact.valueAsNumber);
    exact.value = time.toFixed(2);
  });
  exact.addEventListener("keydown",(e)=>{if(e.key==="Enter") exact.blur();});
  $("motion-details").addEventListener("toggle", (e) => {
    if (e.target.open) graphs();
  });
  $("graphs-whole-page").addEventListener("click", () => {
    graphWindow = null;
    graphs();
  });

  return {
    stop,
    seekStroke(glyph, stroke) {
      const index = events.findIndex((row) => row.refs?.some(([i,j]) => i === glyph && j === stroke));
      if (index < 0) return;
      const times = events[index].samples.t_s;
      seek(Math.min(duration, times.at(-1) + 0.015));
      if (rhythm) {
        const before = events[index-1], after = events[index+1];
        graphWindow = [
          before?.state === "pen_up" ? before.samples.t_s[0] : times[0],
          after?.state === "pen_up" ? Math.min(duration,after.samples.t_s.at(-1)) : Math.min(duration,times.at(-1)),
        ];
        graphs();
      }
    },
    refreshCursor: paintCursor,
    set(result) {
      pause();
      events = result.track.events;
      rhythm = result.track.model === "phase8.1";
      graphWindow = null;
      const rendition = result.film || {};
      layers = new Map((rendition.events || []).map((e) => [e.event, e]));
      color = rendition.pigment || [];
      duration = result.summary.seconds;
      const [w,h] = result.paper_mm;
      canvas.width = Math.round(w*6);
      canvas.height = Math.round(h*6);
      ctx.setTransform(canvas.width/w, 0, 0, canvas.height/h, 0, 0);
      exact.max = input.max = duration || 1;
      exact.disabled = input.disabled = play.disabled = !duration;
      $("motion-totals").textContent = `推定 ${duration.toFixed(1)} 秒 · ${result.summary.contacts} 筆画 · 接触 ${result.summary.draw_mm} mm · 離筆 ${result.summary.air_mm} mm`;
      stop();
      if ($("motion-details").open) graphs();
    },
  };
}
