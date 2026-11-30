import { svg } from "./timeline.js";

const $ = (key) => document.getElementById(key);
const plotted = (key) => $("plotter-" + key);
const format = (n, digits = 2) => Number(n).toFixed(digits);
const colors = ["#176c56","#b5733f","#527596"];
const measurements = [
  ["surface", "surface_points", 3], ["force", "force_table", 2], ["ink-table", "ink_table", 3],
];
const fields = [
  ["用紙原点 X mm", "paper_origin_mm", 0], ["用紙原点 Y mm", "paper_origin_mm", 1],
  ["用紙の傾き °", "paper_angle_deg"], ["接触高さ Z mm", "surface_z_mm"],
  ["ペン先 X オフセット mm", "tip_offset_mm", 0], ["ペン先 Y オフセット mm", "tip_offset_mm", 1],
  ["ペン先 Z オフセット mm", "tip_offset_mm", 2], ["離筆の高さ mm", "lift_mm"],
  ["筆記速度 mm/s", "draw_mm_s"], ["空中速度 mm/s", "air_mm_s"],
  ["X 上限 mm/s", "speed_mm_s", 0], ["Y 上限 mm/s", "speed_mm_s", 1],
  ["Z 上限 mm/s", "speed_mm_s", 2], ["X 加速度 mm/s²", "accel_mm_s2", 0],
  ["Y 加速度 mm/s²", "accel_mm_s2", 1], ["Z 加速度 mm/s²", "accel_mm_s2", 2],
];

function html(tag,text) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  return node;
}

function option(text,value) {
  const out = html("option",text);
  out.value = value;
  return out;
}

function parseRows(text,n,label) {
  if (!text.trim()) return [];
  return text.trim().split(/\r?\n/).map((line) => {
    const values = line.trim().split(/\s*[,，]\s*|\s+/);
    if (values.length !== n || values.some((value)=>!value || !Number.isFinite(Number(value)))) {
      throw Error(`${label} は1行に ${n} 個の数値を入力してください。`);
    }
    return values.map(Number);
  });
}

function paperCorners(profile,width,height) {
  const angle = profile.paper_angle_deg*Math.PI/180;
  const c = Math.cos(angle), s = Math.sin(angle);
  const [x0,y0] = profile.paper_origin_mm;
  return [[0,0],[width,0],[width,height],[0,height]].map(([x,y])=>[
    x0 + x*c + y*s, y0 + x*s - y*c,
  ]);
}

function traceAt(rows,t,profile) {
  if (!rows.length) return null;
  let lo = 0, hi = rows.length - 1;
  while (lo<hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].end_s >= t) hi = mid;
    else lo = mid + 1;
  }
  const row = rows[lo];
  const {start_s:start,end_s:end,accel_s:up,decel_s:down} = row;
  const span = end-start;
  const u = Math.min(span, Math.max(0,t-start));
  const flat = Math.max(0,span-up-down);
  const v0=row.entry_mm_s, peak=row.peak_mm_s, v1=row.exit_mm_s;
  const rise = up > 0 ? (peak-v0)/up : 0;
  const fall = down > 0 ? (v1-peak)/down : 0;
  const a = Math.min(u,up), b = Math.min(Math.max(u-up,0),flat), c = Math.max(0,u-up-flat);
  const distance = v0*a + .5*rise*a*a + peak*(b+c) + .5*fall*c*c;
  const total = (v0+peak)*up/2 + peak*flat + (peak+v1)*down/2;
  const fraction = total ? Math.min(1,distance/total) : 0;
  const xyz = row.from.map((x,i)=>x+(row.to[i]-x)*fraction);
  const speed = u<up ? v0+rise*a : Math.max(0,peak+fall*c);
  const accel = u<up ? rise : (c>0 ? fall : 0);
  const before = rows[lo-1]?.relative_pressure_command || 0;
  const pressure = ["draw","lower"].includes(row.mode)
    ? before + (row.relative_pressure_command-before)*fraction : 0;
  return {xyz,speed,accel,pressure,target:row.pressure_target,mode:row.mode,
          tip: xyz.map((v,i) => v+profile.tip_offset_mm[i])};
}

export function plotterPanel({invoke,cancel,download,current}) {
  const dialog = plotted("panel");
  const bed = plotted("view"), chart = plotted("chart");
  const stage = plotted("progress"), seek = plotted("time");
  let options, profile, output, selected, pointer, chartCursor, generation = 0, planning = false;
  let raf = null, timestamp = 0, time = 0;
  const inputFields = fields.map(([label,key,index])=>{
    const wrapper = html("label",label), input = html("input");
    wrapper.className = "field";
    input.type = "number";
    input.step = "any";
    input.required = true;
    input.id = `plotter-param-${key}${index===undefined?"":"-"+index}`;
    wrapper.append(input);
    plotted("controls").append(wrapper);
    return {key,index,input};
  });

  function status(text,error=false) {
    plotted("status").textContent = text;
    plotted("status").dataset.error = String(error);
  }

  function showProfile(value) {
    profile = structuredClone(value);
    for (const {key,index,input} of inputFields) input.value = index===undefined?value[key]:value[key][index];
    for (const [id,key] of measurements) plotted(id).value = value[key].map((r)=>r.join(", ")).join("\n");
    for (const key of ["holder","firmware","measurement"]) plotted(key).value = value[key];
    plotted("anchor").value = plotted("offset-measure").value = "";
    const choice = plotted("profile-choice");
    choice.replaceChildren(option(options.profile.name,"default"));
    if (JSON.stringify(profile)!==JSON.stringify(options.profile)) {
      choice.append(option(`${profile.name}（読み込み済み）`,"imported"));
      choice.value = "imported";
    }
    if (value.holder==="fixed") plotted("mode").value = "fixed";
  }

  function readOptions() {
    const data = structuredClone(profile);
    for (const {key,index,input} of inputFields) {
      if (!input.checkValidity()) {
        input.reportValidity();
        throw Error("用紙と機器の数値を確認してください。");
      }
      if (index===undefined) data[key]=input.valueAsNumber;
      else data[key][index]=input.valueAsNumber;
    }
    for (const [id,key,n] of measurements) data[key] = parseRows(plotted(id).value,n,key);
    for (const key of ["holder","firmware","measurement"]) data[key]=plotted(key).value;
    const anchor = parseRows(plotted("anchor").value,2,"用紙基準点");
    const measure = parseRows(plotted("offset-measure").value.replace(/\s*\/\s*/,"\n"),3,"オフセット測定");
    if (anchor.length>1 || (measure.length && measure.length!==2)) throw Error("用紙基準点は1点、オフセットは2組のXYZで指定してください。");
    return {
      profile:data, mode:plotted("mode").value, pattern:plotted("pattern").value, scope:plotted("scope").value,
      anchor:anchor[0], offset_measurement:measure.length ? {nozzle:measure[0],tip:measure[1]} : undefined,
    };
  }

  function stop() {
    if (raf!==null) cancelAnimationFrame(raf);
    raf=null;
    plotted("play").textContent = "再生";
  }

  function paintBed(cfg,paper,job) {
    const screen = ([x,y])=>[x,180-y];
    const [left,bottom] = cfg.writing_min_mm;
    const [right,top] = cfg.writing_max_mm;
    const base = [0,0], face = [180,180];
    const paperPath = paperCorners(cfg,...paper).map(screen);
    // Include common paper overhangs in the field of view.
    const xAll = [base[0],face[0],...paperPath.map((q)=>q[0])];
    const yAll = [base[1],face[1],...paperPath.map((q)=>q[1])];
    const x0=Math.min(...xAll)-12,y0=Math.min(...yAll)-10;
    bed.setAttribute("viewBox",`${x0} ${y0} ${Math.max(...xAll)-x0+8} ${Math.max(...yAll)-y0+15}`);
    bed.replaceChildren(svg("rect",{x:0,y:0,width:180,height:180,fill:"#f8fbf5",stroke:"#53685a","stroke-width":".85"}));
    bed.append(svg("polygon",{points:paperPath.map(x=>x.join(",")).join(" "),
                             fill:"#fffcf4","fill-opacity":.8,stroke:"#85986f","stroke-width":.75}));
    for (let axis=0;axis<=180;axis+=30) {
      bed.append(svg("path",{d:`M${axis} 0V180 M0 ${axis}H180`,stroke:"#b9cbbb","stroke-width":.28}));
      bed.append(svg("text",{x:axis,y:186,"font-size":3.5,fill:"#456657","text-anchor":"middle"},axis||"0"));
      bed.append(svg("text",{x:-2,y:181-axis,"font-size":3.5,fill:"#456657","text-anchor":"end"},axis||"0"));
    }
    bed.append(svg("text",{x:179,y:191,"font-size":3.4,fill:"#456657","text-anchor":"end"},"X / mm"));
    bed.append(svg("text",{x:-6,y:1,"font-size":3.4,fill:"#456657","text-anchor":"end"},"Y"));
    bed.append(svg("rect",{x:left,y:180-top,width:right-left,height:top-bottom,fill:"none",
                          stroke:"#168777","stroke-width":.72,"stroke-dasharray":"1.8 1.1"}));
    let draw="",air="";
    const off = cfg.tip_offset_mm;
    for (const row of job?.verification.timeline || []) {
      if (row.mode!=="draw" && row.mode!=="air") continue;
      const a = screen(row.from.map((v,i)=>v+off[i]));
      const b = screen(row.to.map((v,i)=>v+off[i]));
      const segment = `M${a.map((v)=>format(v,3)).join(" ")} L${b.map((v)=>format(v,3)).join(" ")} `;
      if (row.mode==="draw") draw+=segment;
      else air+=segment;
    }
    const ideal = (job?.ideal||[]).map((stroke)=>{
      const stride=Math.max(1,Math.floor(stroke.length/75));
      return stroke.filter((_,i)=>i%stride===0 || i===stroke.length-1)
        .map((p,i)=>`${i?"L":"M"}${format(p[1],3)} ${format(180-p[2],3)}`).join(" ");
    }).join(" ");
    bed.append(svg("path",{d:air,fill:"none",stroke:"#a5784b","stroke-width":.33,"stroke-dasharray":"1 .65",opacity:.62}));
    bed.append(svg("path",{d:ideal,fill:"none",stroke:draw?"#42617e":"#a24e36","stroke-width":.75,opacity:draw ? .25 : .8}));
    bed.append(svg("path",{d:draw,fill:"none",stroke:"#166653","stroke-width":.48,"stroke-linecap":"round","stroke-linejoin":"round"}));
    pointer=svg("circle",{cx:0,cy:0,r:1.85,fill:"#eabf59",stroke:"#395b4d","stroke-width":.6,visibility:"hidden"});
    bed.append(pointer);
  }

  function paintChart() {
    chart.replaceChildren();
    const rows=selected?.verification.timeline || [];
    if (!rows.length) {
      chart.append(svg("text",{x:18,y:32,fill:"#667e71","font-size":11},"G-codeの再解析後に表示"));
      return;
    }
    const duration=rows.at(-1).end_s;
    const mode=plotted("metric").value;
    const values = Array.from({length:640},(_,i)=>traceAt(rows,duration*i/639,output.profile));
    const specs = {
      z:[["Z (mm)", v=>v.xyz[2]]],
      xy:[["X (mm)",v=>v.xyz[0]],["Y (mm)",v=>v.xyz[1]]],
      velocity:[["mm/s",v=>v.speed]],
      accel:[["mm/s²",v=>v.accel]],
      pressure:[["目標",v=>v.target],["Z換算指令",v=>v.pressure]],
    }[mode];
    const all=specs.flatMap(([,f])=>values.map(f));
    const minimum=mode==="pressure"?0:Math.min(...all);
    const maximum=mode==="pressure"?1:Math.max(...all,minimum+.001);
    const panelspec={x:58,y:9,w:512,h:58};
    const {x,y,w,h}=panelspec;
    for(const q of [0,.5,1]) {
      chart.append(svg("line",{x1:x,y1:y+h*q,x2:x+w,y2:y+h*q,stroke:"#dce8dd"}));
      chart.append(svg("text",{x:x-6,y:y+h*q+3,"text-anchor":"end","font-size":8,fill:"#557367"},format(maximum-(maximum-minimum)*q,1)));
    }
    specs.forEach(([label,f],i)=>{
      const pts=values.map((sample,k)=>`${format(x+k*w/639,2)},${format(y+h*(1-(f(sample)-minimum)/(maximum-minimum)),2)}`);
      chart.append(svg("polyline",{points:pts.join(" "),fill:"none",stroke:colors[i],"stroke-width":1.2}));
      chart.append(svg("text",{x:x+i*76,y:85,fill:colors[i],"font-size":9},label));
    });
    chart.append(svg("text",{x:x+w,y:85,"text-anchor":"end","font-size":8,fill:"#557367"},`${format(duration,1)} s`));
    chartCursor=svg("line",{x1:x,x2:x,y1:y,y2:y+h,stroke:"#ac653e","stroke-dasharray":"2 2"});
    chart.append(chartCursor);
  }

  function updateCursor() {
    const rows = selected?.verification.timeline || [];
    const event = traceAt(rows,time,output?.profile);
    seek.value=time;
    if (!event) {
      plotted("cursor").textContent="時刻 — · XYZ —";
      pointer?.setAttribute("visibility","hidden");
      return;
    }
    const {xyz,tip,speed,accel} = event;
    pointer.setAttribute("cx",tip[0]);
    pointer.setAttribute("cy",180-tip[1]);
    pointer.setAttribute("visibility","visible");
    const x=58+512*time/Math.max(1e-8,rows.at(-1).end_s);
    chartCursor?.setAttribute("x1",x);
    chartCursor?.setAttribute("x2",x);
    plotted("cursor").textContent = `${format(time,2)} s · ノズル XYZ ${xyz.map(v=>format(v,2)).join(" / ")} mm · ${format(speed,1)} mm/s · ${format(accel,0)} mm/s²`;
  }

  function showJob(job) {
    stop(); time=0;
    selected=job;
    const rows=job?.verification.timeline || [];
    const canPlay=Boolean(rows.length);
    seek.disabled=plotted("play").disabled=!canPlay;
    seek.max=canPlay?rows.at(-1).end_s:1;
    plotted("download").disabled=!job?.gcode;
    const paper=job?.verification.paper_mm || current()?.paper || [148,210];
    const cfg=output?.profile || structuredClone(profile);
    if (!output && cfg) {
      for (const {key,index,input} of inputFields) {
        if (!["paper_origin_mm","paper_angle_deg"].includes(key) || !Number.isFinite(input.valueAsNumber)) continue;
        if (index===undefined) cfg[key]=input.valueAsNumber;
        else cfg[key][index]=input.valueAsNumber;
      }
    }
    paintBed(cfg,paper,job);
    chartCursor=null;
    paintChart();
    updateCursor();
    const check=job?.verification;
    const note=plotted("page-note");
    note.textContent=job?`ページ ${job.page} · ${paper.map(x=>format(x,0)).join(" × ")} mm`:"用紙・筆記可能領域";
    const summary=plotted("summary"), warnings=plotted("warnings");
    warnings.replaceChildren();
    if (check?.simulation_ok) {
      const stats=job.stats;
      summary.textContent=`通過 · ${format(stats.seconds,1)} 秒（理想 ${format(job.ideal_seconds,1)} 秒） · ${stats.blocks} ブロック · ${format(stats.distance_mm.draw,1)} mm 筆記 · XY差 ${format(job.max_xy_error_mm,3)} mm`;
      if (!canPlay) warnings.append(html("li","このページをStudioで表示して再計算すると動作を再生できます。"));
    } else summary.textContent=check?"エラー · ファイル書き出し停止":"未検査";
    for (const row of [...(check?.errors||[]),...(check?.warnings||[])]) {
      warnings.append(html("li",(row.line?`L${row.line} `:"")+row.message));
    }
    for (const reason of check?.release_blockers || options.release_blockers) warnings.append(html("li",reason));
  }

  function invalidate() {
    stop();
    output=null;
    plotted("job").replaceChildren();
    plotted("job").disabled=plotted("manifest").disabled=true;
    showJob(null);
  }

  async function request(action,settings) {
    if(planning) return;
    const epoch=++generation;
    planning=true;
    plotted("generate").disabled=plotted("save").disabled=true;
    plotted("cancel").disabled=false;
    stage.value=0;
    status("設定を確認しています…");
    try {
      const data = await invoke({...settings,action},(p)=>{
        if (epoch!==generation) return;
        stage.value=p.percent;
        if(p.state!=="error") status(p.stage);
      });
      if (epoch!==generation) return;
      if (!data) { status("中止しました。"); return; }
      stage.value=100;
      if (action==="profile") {
        showProfile(data.profile);
        invalidate();
        download(new Blob([JSON.stringify(data.profile,null,2)],{type:"application/json"}),"a1-mini-profile.json");
        status("検証済みの設定を保存しました。実機出力はロック中です。");
      } else {
        output=data;
        const choice=plotted("job");
        choice.replaceChildren(...data.jobs.map(j=>option(`ページ ${j.page} · ${j.gcode?"検査通過":"エラー"}`,j.page)));
        choice.value=data.selected;
        choice.disabled=false;
        plotted("manifest").disabled=false;
        showJob(data.jobs.find(j=>j.page===data.selected));
        const number=data.jobs.filter(j=>j.gcode).length;
        status(`${data.jobs.length}ページを検査 · ${number}ページをシミュレーション用に出力可能`);
      }
    } catch(error) {
      if(epoch===generation) status(error.message,true);
    } finally {
      if(epoch===generation) {
        planning=false;
        plotted("generate").disabled=plotted("save").disabled=false;
        plotted("cancel").disabled=true;
      }
    }
  }

  function start(action) {
    try {
      const cfg=readOptions();
      if(action==="plan") invalidate();
      request(action,cfg);
    } catch(error) { status(error.message,true); }
  }

  function frame(now) {
    time = Math.min(Number(seek.max),time+(now-timestamp)*Number(plotted("rate").value)/1000);
    timestamp=now;
    updateCursor();
    if(time>=Number(seek.max)) stop();
    else raf=requestAnimationFrame(frame);
  }

  function cancelPlan() {
    generation++;
    if(planning) cancel();
    planning=false;
    plotted("generate").disabled=plotted("save").disabled=false;
    plotted("cancel").disabled=true;
    status("中止しました。");
  }

  plotted("open").onclick = () => { invalidate(); dialog.showModal(); };
  plotted("close").onclick = () => dialog.close();
  dialog.addEventListener("close",()=>{ stop(); if(planning) cancelPlan(); });
  plotted("generate").onclick=()=>start("plan");
  plotted("save").onclick=()=>start("profile");
  plotted("cancel").onclick=cancelPlan;
  plotted("load").onclick=()=>plotted("profile-file").click();
  plotted("profile-file").onchange=async(e)=>{
    const file=e.target.files[0];
    if(!file || planning) return;
    try {
      if(file.size>500_000) throw Error("機器プロファイルは500 KBまでです。");
      const value=JSON.parse(await file.text());
      // Use the same server validation as export, without writing or generating.
      const response=await invoke({profile:value,action:"profile"},undefined);
      if (!response) return;
      showProfile(response.profile);
      invalidate();
      status("プロファイルを読み込みました。");
    } catch(error) { status(error.message,true); }
    finally { e.target.value=""; }
  };
  plotted("profile-choice").onchange=()=>{
    if(plotted("profile-choice").value==="default") showProfile(options.profile);
    invalidate();
  };
  plotted("holder").onchange=()=>{ if(plotted("holder").value==="fixed") plotted("mode").value="fixed"; };
  function settingsChanged(e) {
    if(!e.target.closest(".plotter-settings") || ["plotter-job","plotter-profile-file","plotter-profile-choice"].includes(e.target.id)) return;
    if(planning) cancelPlan();
    invalidate();
    if(e.target.id==="plotter-pattern") plotted("scope").disabled=Boolean(e.target.value);
  }
  dialog.addEventListener("change",settingsChanged);
  dialog.addEventListener("input",(e)=>{
    if(e.target.matches("input:not([type=file]), textarea")) settingsChanged(e);
  });
  plotted("job").onchange=()=>showJob(output.jobs.find(j=>j.page===Number(plotted("job").value)));
  plotted("download").onclick=()=>{
    if(selected?.gcode && selected.verification.simulation_ok) download(new Blob([selected.gcode],{type:"text/plain"}),selected.filename);
  };
  plotted("manifest").onclick=()=>{
    if(output) download(new Blob([JSON.stringify(output.manifest,null,2)],{type:"application/json"}),"plotter-page-jobs.json");
  };
  plotted("metric").onchange=()=>{ paintChart(); updateCursor(); };
  seek.oninput=()=>{ stop(); time=seek.valueAsNumber; updateCursor(); };
  plotted("play").onclick=()=>{
    if(raf!==null) return stop();
    if(time>=Number(seek.max)) time=0;
    timestamp=performance.now();
    plotted("play").textContent="一時停止";
    raf=requestAnimationFrame(frame);
  };
  return {
    setup(data) {
      if (!data) return;
      options=data;
      showProfile(data.profile);
      plotted("pattern").append(...Object.entries(data.patterns).map(([id,label])=>option(label,id)));
      plotted("open").disabled=false;
    },
  };
}
