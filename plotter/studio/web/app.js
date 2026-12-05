import { hardwarePanel } from "./hardware.js";
import { writerPanel } from "./writer.js";
import { glyphEditor } from "./editor.js";
import { streamFile } from "./job-stream.js";
import { plotterPanel } from "./plotter.js";
import { path, svg, timeline } from "./timeline.js";

const $ = (id) => document.getElementById(id);
const field = (key) => document.querySelector(`[data-setting="${key}"]`);
const clone = (data) => structuredClone(data);
const COLORS = ["#235d52", "#537b9a", "#9a6b51", "#64784f"];
const presets = {
  steady: {style:"neat",draw_speed:45,air_speed:120,pressure:1.1,width_mm:0.34},
  swift: {style:"quick",draw_speed:75,air_speed:175,pressure:0.83},
  fine: {pen:"gel",color:"#1e4168",width_mm:0.27,pressure:0.94},
};

const PRESET_KEY = "potter-studio-presets/1";
let savedPresets = [];
let info, project, result, selected = null, currentPage = 0;
let job = null, abort = null, epoch = 0, alarm, mode = "ink", playing = false;
let zoom = 1, fitWidth = 0, currentCursor = null;
let dirty = false;
let showCells = false;
let reloadEditor = false, draftModified = false;
const applied = { undo: [], redo: [] };

function element(name, text, cls) {
  const node = document.createElement(name);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

async function request(url, payload, method, signal) {
  const opts = payload === undefined ? {method:method || "GET"} : {
    method:method || "POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload),
  };
  const response = await fetch(url, {...opts,signal});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || `通信に失敗しました (${response.status})`);
  }
  return response;
}

function message(text, error=false, percent) {
  $("status").textContent = text;
  $("status").dataset.error = String(error);
  if (percent !== undefined) $("progress").value = percent;
}

function cancel(silent=false) {
  clearTimeout(alarm);
  epoch++;
  const pending = job;
  abort?.abort();
  abort = job = null;
  $("cancel").disabled = true;
  $("editor-main").inert = false;
  if (pending) request("/api/jobs/"+pending, undefined, "DELETE").catch(() => {});
  if (!silent) message("中止しました。", false, 0);
}

function download(data, name) {
  const url = URL.createObjectURL(data);
  const link = element("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function normalizedText(value) {
  return Array.from(value.replace(/\r\n?/g,"\n").normalize("NFC"));
}

function updateText(value) {
  const a = normalizedText(project.text), b = normalizedText(value);
  let front = 0, back = 0;
  while (front < Math.min(a.length,b.length) && a[front] === b[front]) front++;
  while (front+back < Math.min(a.length,b.length) && a[a.length-back-1] === b[b.length-back-1]) back++;
  for (const key of ["occurrences","placements"]) {
    const edits = {};
    for (const [raw, edit] of Object.entries(project[key] || {})) {
      const i = Number(raw);
      if (i < front) edits[i] = edit;
      else if (i >= a.length-back) edits[i + b.length-a.length] = edit;
    }
    project[key] = edits;
  }
  project.text = value;
  resetAppliedHistory();
  dirty = true;
  selected = null;
  editor.select(null);
  synchronizeSpace(null);
  currentPage = 0;
  $("text-count").textContent = `${b.length} / ${info.max_text} 文字`;
  message("本文を変更しました。生成で用紙を更新します。", false, 0);
  cancel(true);
  $("page-svg").querySelectorAll(".target").forEach((v) => v.setAttribute("pointer-events","none"));
  $("warnings").querySelectorAll("button").forEach((v) => { v.disabled = true; });
}

function validSettings() {
  const invalid = [...document.querySelectorAll("[data-setting]")].find((node) =>
    node.type === "number" && !node.closest("[hidden]") && (!node.checkValidity() || node.value === ""));
  if (!invalid) return true;
  invalid.reportValidity();
  message("数値の範囲を確認してください。", true, 0);
  return false;
}

async function getJobFile(payload, stamp, progress) {
  if (info.execution === "stream") {
    abort = new AbortController();
    const res = await request("/api/run", payload, "POST", abort.signal);
    return streamFile(res, progress);
  }
  const {id} = await (await request("/api/jobs", payload)).json();
  if (stamp !== epoch) {
    await request("/api/jobs/"+id, undefined, "DELETE");
    return;
  }
  job = id;
  while (stamp === epoch) {
    const status = await (await request("/api/jobs/"+id)).json();
    if (stamp !== epoch) return;
    if (status.state === "error") throw new Error(status.error);
    if (status.state === "done") return request("/api/jobs/"+id+"/result");
    progress(status);
    if (status.state === "cancelled") return;
    await new Promise((resolve) => setTimeout(resolve, 170));
  }
}

async function run(operation="preview", options, onProgress) {
  const writerJob = ["writer-ocr","writer-learn","sheet-plan","sheet-scan","sheet-coverage"].includes(operation);
  const sheetPDF = operation === "sheet-pdf";
  if (!project || (!writerJob && !sheetPDF && !validSettings())) return;
  cancel(true);
  const stamp = epoch;
  const preview = operation === "preview";
  if (preview && reloadEditor) $("editor-main").inert = true;
  $("cancel").disabled = false;
  message(preview ? "用紙を生成しています…" : "書き出しを準備しています…", false, 1);
  try {
    const payload = operation === "plotter" ? {document: project, plotter: options}
      : operation === "component" ? {document: project, transfer: options}
      : operation === "compare-preset" ? {document: project, preset: options}
      : writerJob || sheetPDF ? options : project;
    const file = await getJobFile({project:payload,operation,page:currentPage},stamp,(status)=>{
      if (stamp !== epoch) return;
      onProgress?.(status);
      message(status.stage,false,status.percent);
    });
    if (!file || stamp !== epoch) return;
    if (preview) {
      const next = await file.json();
      if (stamp !== epoch) return;
      render(next);
      message(`${next.count}ページ · 生成完了`,false,100);
    } else if (writerJob) {
      const value = await file.json();
      if (stamp !== epoch) return;
      message("原稿処理が完了しました。", false, 100);
      return value;
    } else if (operation === "plotter") {
      const plan = await file.json();
      if (stamp !== epoch) return;
      message("プロッターの計算が完了しました。",false,100);
      return plan;
    } else if (["compare","compare-speed","compare-layout","compare-preset","compare-import","component"].includes(operation)) {
      const comparison = await file.json();
      if (stamp !== epoch) return;
      message(operation === "component" ? "部品転用候補を調べました。" : "比較を表示しました。",false,100);
      return comparison;
    } else if (operation === "ocr") {
      const reading = await file.json();
      if (stamp !== epoch) return;
      $("ocr-status").textContent = `${reading.recognizer} · 文字誤り率 ${(reading.cer*100).toFixed(1)}％（補助指標）`;
      $("ocr-output").textContent = reading.text || "認識した文字はありません。";
      $("ocr-output").hidden = false;
      message("OCRの補助検査が完了しました。", false, 100);
    } else {
      const data = await file.blob();
      if (stamp !== epoch) return;
      const name = /filename="([^"]+)"/.exec(file.headers.get("Content-Disposition") || "")?.[1] || "plotter";
      download(data,name);
      message("書き出しました。",false,100);
    }
  } catch (error) {
    if (stamp === epoch) {
      message(error.message,true,0);
      if (operation === "plotter" || writerJob || sheetPDF) throw error;
    }
  } finally {
    if (stamp === epoch) {
      $("cancel").disabled = true;
      abort = job = null;
      $("editor-main").inert = false;
      if (!preview && reloadEditor) schedule();
    }
  }
}

function schedule(reset=false) {
  if (reset) currentPage = 0;
  clearTimeout(alarm);
  alarm = setTimeout(() => run(), 230);
}

function displayValue(input) {
  const target = document.querySelector(`[data-value="${input.dataset.setting}"]`);
  if (!target) return;
  const cfg = project.settings;
  target.textContent = ({
    width_mm: `${Number(cfg.width_mm).toFixed(2)} mm`,
    pressure: `${Number(cfg.pressure).toFixed(2)}×`,
    draw_speed: `${cfg.draw_speed} mm/s`,
  })[input.dataset.setting];
}

function reflect() {
  const cfg = project.settings;
  document.querySelectorAll("[data-setting]").forEach((node) => {
    node.value = cfg[node.dataset.setting];
    displayValue(node);
  });
  document.querySelectorAll("[data-style]").forEach((node) => node.setAttribute("aria-pressed",String(node.dataset.style === cfg.style)));
  $("phase70-note").hidden = cfg.glyph_engine !== "phase70";
  $("phase80-note").hidden = !["phase80","phase81","phase90"].includes(cfg.glyph_engine);
  $("lift-setting").hidden = $("phase80-note").hidden;
  $("phase81-fields").hidden = !["phase81","phase90"].includes(cfg.glyph_engine);
  $("glyph-source-field").hidden = cfg.glyph_engine !== "phase90";
  $("phase100-fields").hidden = cfg.glyph_engine !== "phase100";
  $("legacy-fields").hidden = cfg.glyph_engine !== "phase102";
  $("polished-layout-note").hidden = cfg.legacy_objective !== "polished";
  const profiles = project.writer_profiles || [];
  for (const key of ["legacy_shape_writer", "legacy_space_writer"]) {
    const node = field(key);
    node.replaceChildren(...(profiles.length ? profiles.map((p,i) => new Option(p.source.name,String(i))) : [new Option("原稿プロフィールなし","0")]));
    node.value = cfg[key];
    if (!node.value) node.value = "0";
    node.disabled = profiles.length < 2;
  }
  $("phase100-variant").hidden = !["direct","vector"].includes(cfg.phase100_method);
  $("phase100-writer").hidden = cfg.phase100_method === "content";
  for (const option of field("phase100_writer").options) {
    option.disabled = cfg.phase100_method === "neural" && option.value.startsWith("japanese-");
  }
  $("custom-size").hidden = cfg.paper !== "custom";
  $("clear-background").disabled = !project.background;
  $("compare-import").hidden = !project.imported_glyphs;
  $("text").value = project.text;
  $("text-count").textContent = `${normalizedText(project.text).length} / ${info.max_text} 文字`;
  syncLibrary();
}

function updateSetting(event, done) {
  const node = event.target, key = node.dataset.setting;
  if (!key || key === "template") return;
  if (node.type === "number" && (!node.checkValidity() || node.value === "")) return;
  project.settings[key] = ["number", "range"].includes(node.type) ? node.valueAsNumber : node.value;
  displayValue(node);
  if (key === "paper") {
    const size = info.papers[node.value];
    if (size) [project.settings.width,project.settings.height] = size;
  }
  if (key === "phase100_method" && node.value === "neural" && project.settings.phase100_writer.startsWith("japanese-")) {
    project.settings.phase100_writer = "lod-1";
  }
  if (["paper","glyph_engine","phase100_method","legacy_objective"].includes(key)) reflect();
  if (done) schedule(["paper","width","height","direction"].includes(key));
}

function openTab(name) {
  for (const button of document.querySelectorAll("[data-tab]")) {
    const on = button.dataset.tab === name;
    button.setAttribute("aria-pressed",String(on));
    $(button.dataset.tab).hidden = !on;
  }
  if (name === "space-settings" && !$("show-cells").hidden) showCells = true;
  resize();
  stageView(playing);
}

function syncLibrary() {
  const entries = Object.entries(project.library);
  const host = $("library-list");
  host.replaceChildren();
  if (!entries.length) host.append(element("p","登録済みの字形はありません。","note"));
  for (const [char] of entries) {
    const row = element("div"), button = element("button","削除");
    button.setAttribute("aria-label",`ライブラリから「${char}」を削除`);
    button.disabled = draftModified;
    button.onclick = () => changeApplied(({library}) => { delete library[char]; });
    row.append(element("b",char),button);
    host.append(row);
  }
  $("export-library").disabled = !entries.length;
}

function syncAppliedHistory() {
  $("undo-applied").disabled = draftModified || !applied.undo.length;
  $("redo-applied").disabled = draftModified || !applied.redo.length;
  $("import-library").disabled = draftModified;
  $("library-list").querySelectorAll("button").forEach((button) => {
    button.disabled = draftModified;
  });
}

function resetAppliedHistory() {
  applied.undo.length = applied.redo.length = 0;
  syncAppliedHistory();
}

function glyphState() {
  return {occurrences:project.occurrences, library:project.library};
}

function showApplied(state) {
  Object.assign(project, state);
  reloadEditor = true;
  syncLibrary();
  syncAppliedHistory();
  run();
}

function sameEntries(a, b) {
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) =>
    a[key] === b[key] || JSON.stringify(a[key]) === JSON.stringify(b[key]));
}

function changeApplied(update) {
  const before = glyphState();
  const next = {occurrences:{...before.occurrences},library:{...before.library}};
  update(next);
  if (sameEntries(before.occurrences, next.occurrences) &&
      sameEntries(before.library, next.library)) return;
  applied.undo.push(before);
  if (applied.undo.length > 60) applied.undo.shift();
  applied.redo.length = 0;
  showApplied(next);
}

function moveApplied(source, destination) {
  if (draftModified || !source.length) return;
  destination.push(glyphState());
  showApplied(source.pop());
}

$("undo-applied").onclick = () => moveApplied(applied.undo, applied.redo);
$("redo-applied").onclick = () => moveApplied(applied.redo, applied.undo);

function compareFigure(caption, visual) {
  const figure = element("figure");
  figure.append(element("figcaption", caption), visual);
  return figure;
}

async function comparePages(operation, options) {
  const comparison = await run(operation, options);
  if (!comparison) return;
  const titles = {
    "compare": "字形エンジンを比較",
    "compare-layout": "配置方式を比較",
    "compare-speed": "筆記速度を比較",
    "compare-preset": "設定プリセットを比較",
    "compare-import": "読み込んだ字形と現行生成を比較",
  };
  $("compare-title").textContent = titles[operation];
  let label = "用紙・文字サイズ・筆記設定は共通です。";
  if (operation === "compare-preset") label = "本文・用紙・文字サイズ・修正字形は共通です。";
  else if (operation === "compare-import") label = "本文・用紙・筆記設定を揃え、字形の違いを比べます。";
  else if (operation === "compare-speed") label = "文字サイズ・用紙は共通。値は筆記速度の要求値です。";
  else if (operation === "compare-layout" || project.settings.glyph_engine === "phase90") {
    label = "自動配置で比較。用紙・文字サイズ・筆記設定は共通です。";
  }
  $("compare-page").textContent = `ページ ${comparison.page} · ${label}`;
  if (operation === "compare" && project.settings.glyph_engine === "phase102") {
    if (project.settings.legacy_objective !== "legacy") $("compare-title").textContent = "仕上げの優先項目を比較";
    $("compare-page").textContent = `ページ ${comparison.page} · 固定文字枠・用紙・運筆・余白は共通です。`;
  }
  const figures = comparison.renders.map((row) => {
    const label = row.label || info.glyph_engines[row.engine];
    if (!row.image) return compareFigure(label, element("p", "このページはありません。"));
    const img = element("img");
    img.alt = label + "で生成した用紙";
    img.src = row.image;
    const details = operation === "compare-speed" ? `${row.seconds.toFixed(1)} 秒` : `補完 ${row.fallbacks} · 未対応 ${row.unsupported}`;
    return compareFigure(`${label} · ${details}`, img);
  });
  $("compare-grid").classList.toggle("three-engines", figures.length === 3);
  $("compare-grid").replaceChildren(...figures);
  $("engine-compare").showModal();
}
$("compare-engine").onclick = () => comparePages("compare");
$("compare-speed").onclick = () => comparePages("compare-speed");
$("compare-layout").onclick = () => comparePages("compare-layout");
$("compare-import").onclick = () => comparePages("compare-import");

function transferFigure(label, rows, component) {
  const drawing = svg("svg", {viewBox:"-10 -10 120 120",role:"img","aria-label":label});
  drawing.append(svg("path", {d:"M0 0H100V100H0Z",fill:"none",stroke:"#dee6dd","stroke-width":".5"}));
  for (const row of rows) {
    drawing.append(svg("path", {d:path(row.cubics),fill:"none",
      stroke:row.part === component ? "#23745c" : "#455459","stroke-width":"2.1","stroke-linecap":"round"}));
  }
  return compareFigure(label,drawing);
}

async function compareTransfer(glyph, part, edit) {
  const owner = project, page = result;
  const comparison = await run("component", {index:glyph.index, part, edit});
  if (!comparison || owner !== project || page !== result) return;
  const candidates = comparison.candidates;
  if (!candidates.length) {
    $("edit-error").textContent = "このページに、同じ部品の役割と筆画構成を持つ変更候補がありません。";
    return;
  }
  const field = $("part-candidate"), grid = $("component-grid"), dialog = $("component-compare");
  $("component-title").textContent = `「${comparison.component}」の転用を比較`;
  field.replaceChildren(...candidates.map((row,i) => {
    const option = element("option", `${row.character} · 本文の ${row.index + 1} 字目`);
    option.value = String(i);
    return option;
  }));
  const paint = () => {
    const row = candidates[Number(field.value)];
    grid.replaceChildren(transferFigure("変更前",row.before,row.part),
      transferFigure("変更後",row.edit.strokes,row.part));
  };
  field.onchange = paint;
  paint();
  $("confirm-part").onclick = () => {
    if (project !== owner || result !== page) return;
    const row = candidates[Number(field.value)];
    dialog.close();
    changeApplied(({occurrences}) => {
      occurrences[glyph.index] = {...edit,character:glyph.character};
      occurrences[row.index] = {...row.edit,character:row.character};
    });
  };
  dialog.showModal();
}

const editor = glyphEditor({
  compareTransfer,
  reviewMotion(glyph, stroke) {
    const index = result.document.glyphs.findIndex((g) => g.index === glyph.index);
    $("motion-details").open = true;
    player.seekStroke(index, stroke);
  },
  draftChanged(changed) {
    draftModified = changed;
    syncAppliedHistory();
  },
  apply(glyph, edit, scope) {
    changeApplied(({library, occurrences}) => {
      if (scope === "all") {
        library[glyph.character] = edit;
        for (const [key,row] of Object.entries(occurrences)) {
          if (row.character === glyph.character) delete occurrences[key];
        }
      } else {
        occurrences[glyph.index] = {...edit,character:glyph.character};
      }
    });
  },
  save(glyph, edit) {
    changeApplied(({library}) => { library[glyph.character] = edit; });
  },
});

function synchronizeSpace(glyph) {
  const data = glyph?.placement;
  $("space-edit").hidden = !data;
  if (!data) {
    $("space-selection").textContent = "文字枠を使う配置で、用紙上の文字を選びます。";
    return;
  }
  const number = n => n.toFixed(2);
  $("space-selection").textContent = `「${glyph.character}」 · ${glyph.index+1}文字目`;
  const next = data.next_origin_gap_mm === null ? "行末" : `${number(data.next_origin_gap_mm)} mm`;
  $("space-measures").textContent = `送り ${number(data.advance_mm)} mm · 次の基準点 ${next} · 前後の余白 ${data.bearings_mm.map(number).join(" / ")} mm`;
  const study = glyph.source_study;
  const source = ({
    "learned motion + KanjiVG":"筆画モデル＋KanjiVG", "role-conditioned + KanjiVG":"部品モデル＋KanjiVG",
    "role-conditioned":"部品モデル", authored:"設計済み字形", "Klee One inferred":"Klee Oneから推定",
    "JaWildText inferred":"実原稿から推定", "Stroke LOD observed XY":"実測のオンライン筆記",
  })[glyph.source] || glyph.source;
  const reason = ({
    "single-component":"単一部品のため補正なし", "no-valid-role":"適用可能な部品補正なし",
    "no-teacher-for-character":"未収録のため従来字形", "count-mismatch":"画数が異なるため従来字形",
    "final-contact-recheck":"接触関係の検査で従来字形に戻した",
    "coverage-or-style":"Phase 9.0で補完",
  })[study?.fallback] || study?.fallback;
  const training = study?.engine === "phase10.0" ? (study.trained_label ? "学習済み文字" : "学習範囲外") : "";
  const adjusted = study?.component_space?.filter(part => part.accepted).length || 0;
  $("space-source").textContent = [source, training, study?.sample, reason, adjusted && `補正 ${adjusted} 部品`].filter(Boolean).join(" · ");
  [$("space-x").value, $("space-y").value] = data.offset_mm;
}

function selectGlyph(index, edit=$("space-settings").hidden) {
  if (dirty || $("editor-main").inert) return;
  const glyph = result?.document.glyphs.find((g) => g.index === index);
  if (!glyph) return;
  const changed = selected !== index;
  selected = index;
  editor.select(glyph, changed);
  reflectLegacyRule(glyph);
  synchronizeSpace(glyph);
  if (edit) openTab("editor-settings");
  overlay();
}

function cursorDraw(value) {
  currentCursor = value;
  const container = $("page-svg").querySelector(".cursor");
  if (!container) return;
  container.replaceChildren();
  if (!value || (value.state === "pen_up" && !$("show-air").checked)) return;
  const [x,y] = value.xy;
  const fill = value.state === "pen_up" ? "#a5674e" : "#245e4c";
  if (value.air?.length) container.append(svg("polyline", {points:value.air.map((p)=>p.join(",")).join(" "),stroke:fill,fill:"none","stroke-width":.23,"stroke-dasharray":"1 .7"}));
  container.append(svg("circle",{cx:x,cy:y,r:1.10,fill:"#fff",stroke:fill,"stroke-width":.30}));
  container.append(svg("path",{d:"M0 -.68L2.25 0L0 .68Z",fill,transform:`translate(${x} ${y}) rotate(${value.heading})`}));
}

function heatmap(group, events) {
  const colors = ["#243c77","#315f96","#3a7997","#428b70","#939d48","#bc8d37","#bd6336","#a83d37"];
  const segments = colors.map(() => []);
  let maximum = 0;
  for (const row of events) {
    if (row.state !== "contact") continue;
    const {xy_mm: xy, speed_mm_s: speed} = row.samples;
    for (let i=1; i<xy.length; i++) {
      const v = (speed[i-1]+speed[i])/2;
      maximum = Math.max(maximum,v);
      const id = Math.min(colors.length-1,Math.floor(v/12));
      segments[id].push(`M${xy[i-1].join(" ")}L${xy[i].join(" ")}`);
    }
  }
  for (let i=0; i<colors.length; i++) {
    if (segments[i].length) group.append(svg("path",{d:segments[i].join(""),stroke:colors[i],"stroke-width":.34}));
  }
  $("heat-legend").textContent = `実際の接触速度 · 青 0 → 赤 84 mm/s以上 · このページの最大値 ${maximum.toFixed(1)} mm/s`;
}

function overlay() {
  const page = $("page-svg");
  page.replaceChildren();
  if (!result) return;
  const [w,h] = result.paper_mm;
  page.setAttribute("viewBox",`0 0 ${w} ${h}`);
  const normals = svg("g",{"pointer-events":"none",fill:"none","stroke-linecap":"round"});
  if (mode === "heat" && !playing) heatmap(normals,result.track.events);
  if (mode === "path" && !playing) {
    if ($("show-air").checked) {
      const air = result.track.events.filter((e) => e.state === "pen_up");
      for (const e of air) normals.append(svg("polyline",{
        points:e.samples.xy_mm.filter((_,i)=>i%4===0 || i===e.samples.xy_mm.length-1).map((p)=>p.join(",")).join(" "),
        stroke:"#b4846b","stroke-width":.19,"stroke-dasharray":"0.85 0.7",opacity:.66,
      }));
    }
    normals.append(svg("rect",{x:project.settings.left,y:project.settings.top,width:w-project.settings.right-project.settings.left,
      height:h-project.settings.top-project.settings.bottom,stroke:"#97a792","stroke-width":.12,"stroke-dasharray":"2 1"}));
    for (const glyph of result.document.glyphs) {
      for (const stroke of glyph.strokes) {
        const curves = stroke.cubics.map((c) => c.map((p)=>p.map((n)=>n/10)));
        normals.append(svg("path",{d:path(curves),stroke:COLORS[glyph.index % COLORS.length],"stroke-width":.24}));
      }
    }
  }
  if ($("show-order").checked && !playing) {
    for (const g of result.document.glyphs) {
      if (selected !== null && selected !== g.index) continue;
      for (const stroke of g.strokes) {
        const first = stroke.cubics[0][0].map((n)=>n/10);
        const last = stroke.cubics.at(-1)[3].map((n)=>n/10);
        const second = stroke.cubics[0][1].map((n)=>n/10);
        const angle = Math.atan2(second[1]-first[1],second[0]-first[0])*180/Math.PI;
        normals.append(svg("circle",{cx:first[0],cy:first[1],r:.4,fill:"#278163"}),
          svg("circle",{cx:last[0],cy:last[1],r:.42,stroke:"#b36347","stroke-width":.24,fill:"#fff"}),
          svg("path",{d:"M .5 -.2L1.4 0L.5 .2Z",fill:"#278163",transform:`translate(${first.join(" ")}) rotate(${angle})`}),
          svg("text",{x:first[0]-.42,y:first[1]-.7,fill:"#246150","font-size":1.1},stroke.order));
      }
    }
  }
  if (showCells && !playing) {
    for (const glyph of result.document.glyphs) {
      const p = glyph.placement;
      if (!p) continue;
      const active = glyph.index === selected;
      for (const [[x,y,a,b],name,color] of [[p.cell_mm,"logical-cell","#477f85"],[glyph.box_mm,"ink-bounds","#ac6e4b"]]) {
        normals.append(svg("rect",{x,y,width:a-x,height:b-y,stroke:color,"class":name,
          opacity:active ? 1 : .59,"stroke-width":active ? .25 : .14,
          "stroke-dasharray":name === "ink-bounds" ? ".64 .46" : "none"}));
      }
      for (const [[cx,cy],color] of [[p.origin_mm,"#477f85"],[p.centroid_mm,"#ac6e4b"]])
        normals.append(svg("circle",{cx,cy,r:active ? .41 : .25,fill:color}));
    }
  }
  page.append(normals);
  const hits = new Set(result.warnings.filter((row) => row.severity !== "notice").map((row) => row.index));
  for (const g of result.document.glyphs) {
    const [x,y,a,b] = g.box_mm;
    const dx = Math.max(1.1,(a-x))/2, dy = Math.max(1.1,(b-y))/2;
    const target = svg("rect",{
      x:(x+a)/2-dx-.18,y:(y+b)/2-dy-.18,width:dx*2+.36,height:dy*2+.36,rx:.35,
      "data-index":g.index, tabindex:0,role:"button","aria-label":`${g.character}（${g.index+1}文字目）`,
      class:`target${hits.has(g.index) ? " problem" : ""}${selected === g.index ? " selected" : ""}`,
    });
    target.addEventListener("click", () => selectGlyph(g.index));
    target.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectGlyph(g.index); }
    });
    page.append(target);
  }
  page.append(svg("g",{class:"cursor","pointer-events":"none"}));
  cursorDraw(currentCursor);
}

function stageView(isPlaying) {
  playing = isPlaying;
  $("ink").hidden = !result || mode !== "ink" || playing;
  $("animation").hidden = !playing;
  $("show-ink").setAttribute("aria-pressed", String(mode === "ink"));
  $("show-path").setAttribute("aria-pressed", String(mode === "path"));
  $("show-heat").setAttribute("aria-pressed", String(mode === "heat"));
  $("show-cells").setAttribute("aria-pressed", String(showCells));
  $("cell-legend").hidden = !showCells || $("show-cells").hidden || playing;
  $("heat-legend").hidden = mode !== "heat" || playing;
  overlay();
}

const player = timeline({cursor:cursorDraw,view:stageView});

function resize() {
  if (!result) return;
  const [w,h] = result.paper_mm;
  const stage = $("stage");
  const inset = parseFloat(getComputedStyle(stage).paddingLeft)*2;
  fitWidth = Math.min(stage.clientWidth-inset-4, (stage.clientHeight-inset-4)*w/h);
  const paper = $("paper");
  if (zoom === "actual") {
    paper.style.width = `calc(${w}mm + 2px)`;
    paper.style.height = `calc(${h}mm + 2px)`;
  } else {
    const f = Math.max(30, fitWidth)*zoom;
    paper.style.width = f + "px";
    paper.style.height = f*h/w + "px";
  }
}

function warnings() {
  const host = $("warnings");
  const severity = {error:0,warning:1,notice:2};
  const rows = [...result.warnings].sort((a,b) => severity[a.severity]-severity[b.severity] || a.index-b.index);
  const critical = rows.filter((w)=>w.severity!=="notice").length;
  host.replaceChildren();
  const count = $("warning-count");
  count.textContent = `${critical}件の警告`;
  count.classList.toggle("problem", Boolean(critical));
  $("quality-state").textContent = rows.length
    ? `このページ · 補完・代替などの情報 ${rows.length-critical}件`
    : "このページに検出された項目はありません。";
  for (const row of rows) {
    const box = element("li");
    const button = element("button", null, row.severity);
    button.dataset.issue = row.code;
    button.append(element("b",row.character),element("span",row.message));
    button.addEventListener("click",() => selectGlyph(row.index));
    box.append(button);
    host.append(box);
  }
}

function render(next) {
  result = next;
  $("active-shaper").textContent = info.glyph_engines[project.settings.glyph_engine];
  $("active-motion").textContent = ({
    "phase8.0":"Phase 8.0", "phase8.1":"Phase 8.1",
  })[next.track.model] || "Phase 4.0";
  $("active-motion").append(" 運筆・描画");
  $("show-heat").hidden = next.track.model !== "phase8.1";
  $("show-cells").hidden = !next.document.glyphs.some(g => g.placement);
  if ($("show-heat").hidden && mode === "heat") mode = "ink";
  dirty = false;
  $("ocr-output").hidden = true;
  $("ocr").disabled = !info.ocr || !next.document.glyphs.length;
  $("ocr-status").textContent = info.ocr ? "OCRでは筆画の形状や構造を判定できません。" : "Tesseractと日本語データが必要です。起動手順を参照してください。";
  currentPage = next.page;
  $("ink").src = next.image;
  $("empty-paper").hidden = true;
  $("pages").textContent = `${next.page+1} / ${next.count}`;
  $("previous").disabled = next.page === 0;
  $("next").disabled = next.page+1 === next.count;
  const [w,h] = next.paper_mm;
  const label = {letter:"便箋",postcard:"はがき",custom:"任意寸法"}[project.settings.paper] || project.settings.paper;
  $("paper-info").textContent = `${label} · ${w} × ${h} mm · ${project.settings.direction === "vertical" ? "縦書き" : "横書き"}`;
  warnings();
  if (selected !== null) {
    const glyph = next.document.glyphs.find((g)=>g.index === selected);
    if (glyph) { editor.select(glyph, reloadEditor); synchronizeSpace(glyph); }
    else { selected = null; editor.select(null); synchronizeSpace(null); }
    reflectLegacyRule(glyph);
  }
  reloadEditor = false;
  player.set(next);
  resize();
}

async function loadFile(input,isLibrary) {
  const file = input.files[0];
  if (!file || !info) return;
  try {
    if (file.size > 8_000_000) throw Error("JSONファイルの上限は8 MBです。");
    const raw = JSON.parse(await file.text());
    if (isLibrary) {
      if (raw?.schema !== "potter-studio-library/1" || !raw.glyphs || Array.isArray(raw.glyphs)) throw Error("字形ライブラリを選択してください。");
      const owner = project, priorLibrary = project.library;
      const candidate = {...owner,library:{...priorLibrary,...raw.glyphs}};
      const output = await (await request("/api/load",candidate)).json();
      if (project !== owner) return;
      if (project.library !== priorLibrary) throw Error("字形ライブラリが変更されました。ファイルを選び直してください。");
      if (draftModified) throw Error("下書きを適用または取り消してから読み込んでください。");
      changeApplied((state) => { state.library = output.project.library; });
    } else {
      const output = await (await request("/api/load",raw)).json();
      useProject(output.project);
      await run();
      if (output.notice) message(output.notice);
    }
  } catch (error) {
    message(error.message,true,0);
  } finally {
    input.value = "";
  }
}

function useProject(data) {
  cancel(true);
  project = clone(data);
  dirty = true;
  reloadEditor = false;
  resetAppliedHistory();
  currentPage = 0;
  selected = null;
  editor.select(null);
  reflectLegacyRule(null);
  synchronizeSpace(null);
  reflect();
}

function closeMenus() { document.querySelectorAll(".menu[open]").forEach((node)=>{node.open=false;}); }

document.addEventListener("click",(event)=>{
  if (!event.target.closest(".menu")) closeMenus();
});
for (const button of document.querySelectorAll("button[data-export]")) {
  button.onclick = () => { closeMenus(); run(button.dataset.export); };
}
$("new-project").onclick = () => {
  closeMenus();
  if (!info) return;
  useProject({...info.project,text:"",settings:{...info.project.settings,template:"blank"}});
  run();
  $("text").focus();
};
$("open-project").onclick = $("import-research").onclick = () => {
  closeMenus();
  $("project-file").click();
};
$("project-file").onchange = (e) => loadFile(e.target,false);
$("library-file").onchange = (e) => loadFile(e.target,true);
$("import-library").onclick = () => $("library-file").click();
$("export-library").onclick = () => download(new Blob([JSON.stringify({schema:"potter-studio-library/1",glyphs:project.library},null,2)],{type:"application/json"}),"plotter-library.json");
$("generate").onclick = () => run();
$("ocr").onclick = () => run("ocr");
$("cancel").onclick = () => cancel();
$("text").oninput = (e) => { if (info) updateText(e.target.value); };
$("text").onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !e.isComposing) { e.preventDefault(); run(); }
};
$("template").onchange = (e) => {
  const id = e.target.value;
  const template = info.templates[id];
  const next = template || {text:"",paper:project.settings.paper,style:project.settings.style};
  const [width,height] = info.papers[next.paper] || [project.settings.width,project.settings.height];
  const settings = {...project.settings,template:id,paper:next.paper,style:next.style,width,height};
  useProject({...project,text:next.text,settings,occurrences:{},placements:{}});

  run();
};
function refreshPresets(name = "") {
  const select = $("saved-preset");
  select.replaceChildren(new Option("選択", ""), ...savedPresets.map(item => new Option(item.name, item.name)));
  select.value = name;
  for (const id of ["apply-preset", "compare-preset", "delete-preset"]) $(id).disabled = !select.value;
}

function currentPreset() {
  return savedPresets.find(item => item.name === $("saved-preset").value);
}

function storePresets(items, selectedName, notice) {
  localStorage.setItem(PRESET_KEY, JSON.stringify(items));
  savedPresets = items;
  refreshPresets(selectedName);
  message(notice);
}

$("saved-preset").onchange = (event) => refreshPresets(event.target.value);
$("save-preset").onclick = () => {
  if (!project || !validSettings()) return;
  const name = $("preset-name").value.trim();
  try {
    if (!name) throw Error("プリセット名を入力してください。");
    if (savedPresets.some(item => item.name === name)) throw Error("同じ名前のプリセットがあります。別の名前を入力してください。");
    if (savedPresets.length >= 32) throw Error("プリセットは32件まで保存できます。");
    const {template, ...settings} = project.settings;
    const writers = settings.glyph_engine === "phase102"
      ? {writer_profiles: project.writer_profiles || [], writer_rules: project.writer_rules || {}} : {};
    storePresets([...savedPresets, {name, settings, ...writers}], name, "設定プリセットを保存しました。");
  } catch (error) { message(error.message, true); }
};
$("apply-preset").onclick = async () => {
  const item = currentPreset(), owner = project;
  if (!item || !owner) return;
  const previous = JSON.stringify(owner.settings);
  try {
    const candidate = {...owner, settings: {...owner.settings, ...item.settings, template:owner.settings.template}};
    for (const key of ["writer_profiles", "writer_rules"]) if (Object.hasOwn(item, key)) candidate[key] = item[key];
    const output = await (await request("/api/load", candidate)).json();
    if (project !== owner || JSON.stringify(owner.settings) !== previous) return;
    owner.settings = output.project.settings;
    owner.writer_profiles = output.project.writer_profiles;
    owner.writer_rules = output.project.writer_rules;
    reflect();
    schedule(true);
  } catch (error) { message(error.message, true); }
};
$("compare-preset").onclick = () => {
  const item = currentPreset();
  if (item) comparePages("compare-preset", item);
};
$("delete-preset").onclick = () => {
  const item = currentPreset();
  if (!item) return;
  try {
    storePresets(savedPresets.filter(other => other !== item), "", "設定プリセットを削除しました。");
  } catch (error) { message(error.message, true); }
};

$("preset").onchange = (e) => {
  const key = e.target.value;
  if (key === "reset") {
    const keys = ["pen","color","width_mm","pressure","draw_speed","air_speed","sweep","stop","hook"];
    for (const name of keys) project.settings[name]=info.project.settings[name];
  } else Object.assign(project.settings,presets[key] || {});
  reflect();
  schedule();
};
$("background").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  if (file.size > 2_000_000 || !["image/png","image/jpeg","image/webp"].includes(file.type)) {
    message("背景画像は2MB以下のPNG・JPEG・WebPを選んでください。",true,0);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => { project.background=reader.result; reflect(); schedule(); };
  reader.readAsDataURL(file);
  e.target.value="";
};
$("clear-background").onclick = () => { project.background=null; reflect(); schedule(); };
document.querySelectorAll("[data-setting]").forEach((node)=>{
  if (node.id === "template") return;
  node.addEventListener("change",(e)=>{ if(info) updateSetting(e,true); });
  if (node.type === "range") node.addEventListener("input",(e)=>{if(info) updateSetting(e,false);});
});
document.querySelectorAll("[data-style]").forEach((node)=> {
  node.onclick=()=>{ if (!info) return; project.settings.style=node.dataset.style; reflect(); schedule(); };
});
document.querySelectorAll("[data-tab]").forEach((node)=> { node.onclick=()=>openTab(node.dataset.tab); });
$("previous").onclick = () => { if(currentPage>0) { currentPage--; run(); } };
$("next").onclick = () => { if(result && currentPage+1<result.count) { currentPage++; run(); } };
$("zoom-fit").onclick = () => { zoom=1; resize(); };
$("zoom-out").onclick = () => { if(result) zoom=Math.max(.4, (zoom==="actual" ? result.paper_mm[0]*96/25.4/fitWidth : zoom)/1.25); resize(); };
$("zoom-in").onclick = () => { if(result) zoom=Math.min(4, (zoom==="actual" ? result.paper_mm[0]*96/25.4/fitWidth : zoom)*1.25); resize(); };
$("zoom-actual").onclick = () => { zoom="actual"; resize(); };
$("show-ink").onclick = () => { mode="ink"; player.stop(); };
$("show-path").onclick = () => { mode="path"; player.stop(); };
$("show-heat").onclick = () => { mode="heat"; player.stop(); };
$("show-cells").onclick = () => { showCells = !showCells; stageView(playing); };
$("apply-space").onclick = () => {
  const glyph = result?.document.glyphs.find(g => g.index === selected);
  const xy = [$("space-x"),$("space-y")];
  if (!glyph?.placement || dirty || !xy.every(node => Number.isFinite(node.valueAsNumber) && node.reportValidity())) return;
  project.placements[String(glyph.index)] = {character:glyph.character,xy_mm:xy.map(node => node.valueAsNumber)};
  run();
};
$("reset-space").onclick = () => {
  if (selected === null || dirty) return;
  delete project.placements[String(selected)];
  run();
};
$("show-order").onchange = overlay;
$("show-air").onchange = overlay;
new ResizeObserver(resize).observe($("stage"));

const plotter = plotterPanel({
  invoke:(settings,progress) => run("plotter",settings,progress),
  cancel:() => cancel(),
  download,
  current:() => project ? {
    page:currentPage+1,
    paper:[project.settings.width,project.settings.height],
  } : null,
});

const chosenGlyph = () => result?.document.glyphs.find(g => g.index === selected);

function reflectLegacyRule(glyph) {
  const target = $("legacy-rule-component");
  const previous = target.value;
  const parts = Object.entries(glyph?.source_study?.components || {});
  target.replaceChildren(new Option("文字全体",""), ...parts.map(([id,name]) => new Option(`${name} (${id.split("-").at(-1)})`,id)));
  if ([...target.options].some(item => item.value === previous)) target.value = previous;
  $("legacy-rule-target").textContent = glyph ? `「${glyph.character}」のすべての出現` : "用紙上で文字を選択してください。";
  $("legacy-rule-apply").disabled = !glyph;
  const rule = glyph && project?.writer_rules?.[glyph.character];
  $("legacy-rule-method").value = (target.value ? rule?.parts?.[target.value] : rule?.method) || "";
}
$("legacy-rule-component").onchange = () => reflectLegacyRule(chosenGlyph());
$("legacy-rule-apply").onclick = () => {
  const glyph = chosenGlyph();
  if (!glyph || dirty) return;
  const part = $("legacy-rule-component").value, mode = $("legacy-rule-method").value;
  project.writer_rules ||= {};
  const rule = project.writer_rules[glyph.character] ||= {parts:{}};
  if (part && mode) rule.parts[part] = mode;
  else if (part) delete rule.parts[part];
  else if (mode) rule.method = mode;
  else delete rule.method;
  if (!rule.method && !Object.keys(rule.parts).length) delete project.writer_rules[glyph.character];
  run();
};

const writer = writerPanel({
  download,
  invoke: (operation, data, onStatus) => run(operation, data, state => onStatus(state.stage)),
  cancel: () => cancel(),
  current: () => project?.writer_profiles || [],
  replace: profiles => {
    project.writer_profiles = profiles;
    if (profiles.length) project.settings.glyph_engine = "phase102";
    if (profiles.length < 2) {
      project.settings.legacy_shape_writer = "0";
      project.settings.legacy_space_writer = "0";
    }
    reflect();
    writer.refresh();
    schedule(true);
  },
});

const hardware = hardwarePanel({request, download});

async function boot() {
  $("generate").disabled = true;
  try {
    info = await (await request("/api/info")).json();
    project = clone(info.project);
    const engines = Object.entries(info.glyph_engines || {});
    $("glyph-engine-field").hidden = engines.length < 2;
    $("compare-engine").hidden = engines.length < 2;
    $("glyph-engine").replaceChildren(...engines.map(([id,label]) => {
      const option = element("option",label);
      option.value = id;
      return option;
    }));
    for (const [key, options] of [["layout_mode",info.layout_modes],["glyph_source",info.glyph_sources]]) {
      field(key).replaceChildren(...Object.entries(options).map(([value,label]) => new Option(label,value)));
    }
    plotter.setup(info.plotter);
    writer.setup(info.legacy);
    hardware.setup(info.hardware);
    const methods = Object.entries(info.legacy?.methods || {});
    for (const node of [field("legacy_method"), $("legacy-rule-method")]) {
      node.replaceChildren(...methods.map(([id,label]) => new Option(label,id)));
    }
    $("legacy-rule-method").prepend(new Option("既定の方式",""));
    field("legacy_objective").replaceChildren(
      ...Object.entries(info.legacy?.objectives || {}).map(([key, label]) => new Option(label,key)),
    );
    if (info.legacy) $("legacy-assets").textContent =
      `階層変位 ${info.legacy.hierarchy ? "利用可" : "資産なし"} · Phase 2.9部品 ${info.legacy.parts ? "利用可（研究用途）" : "資産なし"}`;
    const template = $("template");
    for (const [id, spec] of Object.entries(info.templates)) {
      const option = element("option",spec.name);
      option.value = id;
      template.append(option);
    }
    const empty = element("option","白紙");
    empty.value = "blank";
    template.append(empty);
    for (const node of document.querySelectorAll("[data-style]")) {
      const mark = svg("svg",{viewBox:"5 8 90 82","aria-hidden":true});
      for (const curves of info.style_examples[node.dataset.style]) mark.append(svg("path",{d:path(curves),fill:"none",stroke:"currentColor","stroke-width":4,"stroke-linecap":"round"}));
      node.querySelector(".style-glyph").append(mark);
    }
    reflect();
    $("generate").disabled = false;
    await run();
    try {
      const stored = JSON.parse(localStorage.getItem(PRESET_KEY) || "[]");
      if (!Array.isArray(stored)) throw Error("保存済みプリセットの形式が不正です。");
      savedPresets = stored.filter(item => item && typeof item.name === "string" && item.name.length <= 48
        && item.settings && typeof item.settings === "object" && !Array.isArray(item.settings)).slice(0, 32);
      refreshPresets();
    } catch (error) { message(error.message, true); }
  } catch (error) { message(error.message,true,0); }
}
boot();
