import { svg } from "./timeline.js";

const $ = id => document.getElementById(id);
const report = text => { $("sheet-report").textContent = text; };
const CACHE_KEY = "potter-study-sheet-plan/1";

export function trainingSheets({invoke, profile, accept, status, readFile, busy, download}) {
  const photo = $("sheet-photo");
  let plan, corners = [], source = "", dimensions = [1, 1];
  const page = () => plan?.pages.find(p => p.id === $("sheet-page").value);
  function ready() {
    $("sheet-scan").disabled = !(source && corners.length === 4 && page() && !page().holdout);
    $("sheet-reset").disabled = corners.length === 0;
  }

  function display(data) {
    plan = data;
    const select = $("sheet-page");
    select.replaceChildren(...plan.pages.map(p => new Option(
      `${p.number} · ${p.holdout ? "評価用" : p.stage + "字段階"} · ${p.rows.map(r => r.text).join(" / ")}`, p.id,
    )));
    select.disabled = false;
    $("sheet-print").disabled = false;
    $("sheet-plan-export").disabled = false;
    renderCoverage(plan.stages, plan.active ? "見込（既存見本を含む）" : "見込");
    ready();
  }

  function renderCoverage(stages, title) {
    const span = s => {
      const counters = [["部品","part"],["配置","role"],["筆画特徴","motion"]];
      const counts = counters.map(([label,key]) =>
        `${label} ${s.coverage[key]?.covered ?? 0}/${s.coverage[key]?.total ?? 0}`).join("・");
      return `${s.budget}字段階 ${s.accepted === undefined ? "" : s.accepted + "字採用・"}${counts}`;
    };
    report(stages.length ? `${title}　${stages.map(span).join(" / ")}` : "原稿由来の見本がありません。");
  }

  function budgetBounds() {
    const field = $("sheet-budget");
    const observed = $("sheet-active").checked ? profile()?.samples.length : null;
    field.min = observed ? 1 : 300;
    field.max = observed ? Math.max(1,1000 - observed) : 1000;
    field.value = Math.min(Number(field.max), Math.max(Number(field.min), field.valueAsNumber || 300));
  }
  $("sheet-active").addEventListener("change", budgetBounds);
  $("writer-target").addEventListener("change", budgetBounds);

  $("sheet-generate").onclick = async () => {
    const limit = $("sheet-budget");
    if (!limit.reportValidity()) return;
    const active = $("sheet-active").checked;
    if (active && !profile()) return report("「学習先」で既存のプロフィールを選んでください。");
    const button = $("sheet-generate");
    button.disabled = true;
    try {
      const data = await invoke("sheet-plan", {budget:limit.valueAsNumber,profile:active ? profile() : null}, report);
      if (!data) return;
      display(data);
      try { localStorage.setItem(CACHE_KEY, JSON.stringify(data)); } catch { /* The current plan still works. */ }
    } catch (error) { report(error.message); }
    finally { button.disabled = false; }
  };
  $("sheet-collected").onclick = async () => {
    try {
      const rows = await invoke("sheet-coverage", {profile:profile()}, report);
      if (rows) renderCoverage(rows, "採用済み（再現性能は未測定）");
    } catch (error) { report(error.message); }
  };
  $("sheet-plan-export").onclick = () => {
    if (plan) download(new Blob([JSON.stringify(plan, null, 2)], {type:"application/json"}), `potter-S10.4-${plan.budget}.json`);
  };
  $("sheet-print").onclick = async () => {
    const button = $("sheet-print");
    button.disabled = true;
    try { await invoke("sheet-pdf", {pages:plan.pages}, report); }
    catch (error) { report(error.message); }
    finally { button.disabled = false; }
  };
  $("sheet-page").onchange = () => {
    if (page()?.holdout) report("評価用です。学習用の登録はできません。");
    ready();
  };

  function renderPhoto() {
    photo.replaceChildren();
    photo.toggleAttribute("hidden", !source);
    if (!source) return;
    const [width,height] = dimensions;
    photo.setAttribute("viewBox", `0 0 ${width} ${height}`);
    photo.append(svg("image",{href:source,width,height}));
    for (const [i,[x,y]] of corners.entries()) {
      photo.append(svg("circle",{cx:x * width,cy:y * height,r:Math.min(width,height)*0.012,
        fill:"#057a61",stroke:"white","stroke-width":Math.min(width,height)*0.003,"data-corner":i+1}));
    }
  }
  photo.onclick = event => {
    if (!source || corners.length >= 4) return;
    const point = new DOMPoint(event.clientX,event.clientY).matrixTransform(photo.getScreenCTM().inverse());
    const relative = [point.x/dimensions[0],point.y/dimensions[1]];
    if (!relative.every(value => value >= 0 && value <= 1)) return;
    corners.push(relative);
    report(corners.length === 4 ? "四隅を選択しました。" : `四隅のうち ${corners.length} 点を選択。`);
    renderPhoto();
    ready();
  };
  $("sheet-reset").onclick = () => { corners = []; renderPhoto(); ready(); };
  $("sheet-scan").onclick = async () => {
    const name = $("writer-name").value.trim(), license = $("writer-license").value.trim();
    if (!name || !license) return report("プロフィール名と原稿の利用条件を入力してください。");
    const expected = page();
    const imageFile = $("writer-image").files[0];
    $("sheet-scan").disabled = true;
    busy(true);
    try {
      const data = await invoke("sheet-scan", {image:source.split(",",2)[1],corners,
        sheet:expected,name,license,ocr:$("sheet-ocr").checked}, report);
      if (!data || imageFile !== $("writer-image").files[0] || expected.id !== page()?.id) return;
      accept(data);
      status(`${data.analysis.regions.length}領域を原稿と照合しました。ラベルと切り出しを確認して学習してください。`);
      report(data.analysis.raw_text ? `補助OCR　${data.analysis.raw_text}` :
        data.analysis.ocr_error ? "補助OCRを完了できませんでした。照合結果を確認してください。" : "原稿の転記を使って照合しました。");
    } catch (error) { report(error.message); }
    finally { busy(false); ready(); }
  };
  return {
    setup(ocr) {
      $("sheet-ocr").disabled = !ocr;
      budgetBounds();
      try {
        const saved = JSON.parse(localStorage.getItem(CACHE_KEY));
        if (saved?.pages?.length && saved?.stages?.length) display(saved);
      } catch { /* Regenerate an unavailable or outdated plan. */ }
    },
    async input(file) {
      corners = [];
      source = "";
      renderPhoto();
      ready();
      if (!file) return;
      if (file.size > 20_000_000) return report("撮影画像は20 MB以下にしてください。");
      try {
        const image = new Image();
        image.src = `data:${file.type};base64,${await readFile(file)}`;
        await image.decode();
        let content = image.src;
        let size = [image.naturalWidth,image.naturalHeight];
        if (file.size > 2_000_000) {
          const scale = Math.min(1, 2200 / Math.max(...size));
          size = size.map(px => Math.max(1, Math.round(px * scale)));
          const canvas = document.createElement("canvas");
          [canvas.width, canvas.height] = size;
          const context = canvas.getContext("2d");
          context.fillStyle = "white";
          context.fillRect(0,0,canvas.width,canvas.height);
          context.drawImage(image,0,0,canvas.width,canvas.height);
          content = canvas.toDataURL("image/jpeg",0.85);
        }
        if ($("writer-image").files[0] !== file) return;
        source = content;
        dimensions = size;
        renderPhoto();
        ready();
      } catch { report("撮影画像を開けませんでした。"); }
    },
  };
}
