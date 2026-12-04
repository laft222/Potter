import { trainingSheets } from "./training-sheet.js";
import { svg } from "./timeline.js";

const $ = id => document.getElementById(id);
const enc = file => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result.split(",", 2)[1]);
  reader.onerror = () => reject(Error("原稿画像を開けませんでした。"));
  reader.readAsDataURL(file);
});

export function writerPanel({invoke, cancel, current, replace, download}) {
  let audit, capabilities;
  const status = text => { $("writer-status").textContent = text; };
  const busy = value => {
    $("writer-ocr").disabled = value || !capabilities?.ocr;
    $("writer-learn").disabled = value || !audit;
  };
  function refresh() {
    const profiles = current() || [];
    const field = $("writer-target"), selected = field.value;
    field.replaceChildren(new Option("新しいプロフィール", ""), ...profiles.map(
      (profile, i) => new Option(`同じ筆記者の原稿として「${profile.source.name}」に追加`, String(i)),
    ));
    if ([...field.options].some(option => option.value === selected)) field.value = selected;
    $("writer-list").replaceChildren(...profiles.map((profile, i) => {
      const row = document.createElement("div");
      const label = document.createElement("span");
      label.textContent = `${profile.source.name} · ${profile.documents?.length || 1}原稿 · ${profile.samples.length}領域 · ${profile.source.license} `;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "解除";
      remove.onclick = () => replace(profiles.filter((_, k) => k !== i));
      row.append(label, remove);
      return row;
    }));
  }
  function renderAudit() {
    const preview = $("writer-regions");
    const [width, height] = audit.analysis.preprocessing.working_size;
    preview.setAttribute("viewBox", `0 0 ${width} ${height}`);
    preview.replaceChildren(svg("image", {href:`data:image/png;base64,${audit.working_png}`,width,height}));
    const labels = $("writer-labels");
    labels.replaceChildren();
    audit.analysis.regions.forEach((region, i) => {
      const [x,y,right,bottom] = region.box;
      const outline = svg("rect", {x,y,width:right-x,height:bottom-y,fill:"none",stroke:"#227b65",
        "vector-effect":"non-scaling-stroke","stroke-width":"1"});
      preview.append(outline);
      const row = document.createElement("label");
      const caption = document.createElement("span");
      caption.textContent = String(i + 1);
      const char = document.createElement("input");
      char.value = region.character;
      char.setAttribute("aria-label", `文字 ${i + 1}`);
      const remove = document.createElement("input");
      remove.type = "checkbox";
      remove.setAttribute("aria-label", `領域 ${i + 1} を除外`);
      remove.title = "学習から除外";
      row.onfocusin = () => outline.setAttribute("stroke-width", "3");
      row.onfocusout = () => outline.setAttribute("stroke-width", "1");
      remove.onchange = () => outline.setAttribute("stroke", remove.checked ? "#bc5545" : "#227b65");
      row.append(caption,char,remove);
      labels.append(row);
    });
    $("writer-audit").hidden = false;
  }
  const sheets = trainingSheets({
    invoke, status, busy, readFile:enc, download,
    profile: () => $("writer-target").value === "" ? null : current()[Number($("writer-target").value)],
    accept: data => { audit = data; renderAudit(); },
  });
  $("writer-open").onclick = () => {
    refresh();
    $("writer-dialog").showModal();
  };
  $("writer-cancel").onclick = () => { cancel(); busy(false); status("中止しました。"); };
  $("writer-image").onchange = event => {
    sheets.input(event.target.files[0]);
    audit = null;
    $("writer-audit").hidden = true;
    busy(false);
  };
  $("writer-ocr").onclick = async () => {
    const file = $("writer-image").files[0];
    const name = $("writer-name").value.trim(), license = $("writer-license").value.trim();
    if (!name || !license || !file || file.size > 2_000_000) {
      return status("プロフィール名と利用条件を記入し、2 MB以下の原稿画像を選んでください。");
    }
    busy(true);
    $("writer-image").disabled = true;
    try {
      const image = await enc(file);
      const transcript = $("writer-transcript").value;
      const output = await invoke("writer-ocr", {name,license,image,transcript}, status);
      if (!output) return;
      audit = output;
      renderAudit();
      status(`${audit.analysis.engine} · ${audit.analysis.regions.length}領域。文字ラベルを確認してください。`);
    } catch (error) { status(error.message); }
    finally { busy(false); $("writer-image").disabled = false; }
  };
  $("writer-learn").onclick = async () => {
    if (!audit) return;
    const target = $("writer-target").value;
    const previous = target === "" ? null : current()[Number(target)];
    if (!previous && current().length >= 2) return status("同じ筆記者のプロフィールを選択するか、既存のプロフィールを解除してください。");
    const edits = {};
    for (const [i,row] of Array.from($("writer-labels").children).entries()) {
      const [input,excluded] = row.querySelectorAll("input");
      const character = input.value.normalize("NFC").trim();
      if (!excluded.checked && [...character].length !== 1) return status(`領域 ${i+1} の文字を確認してください。`);
      edits[i] = {character:excluded.checked ? audit.analysis.regions[i].character : character, excluded:excluded.checked};
    }
    busy(true);
    try {
      const output = await invoke("writer-learn", {...audit,edits,append_to:previous}, status);
      if (!output) return;
      if (previous && current()[Number(target)] !== previous) throw Error("学習先が変更されました。プロフィールを選択し直してください。");
      const profiles = [...current()];
      if (previous) profiles[Number(target)] = output.profile;
      else profiles.push(output.profile);
      replace(profiles);
      refresh();
      const added = output.added ?? output.profile.samples.length;
      status(`${added}領域を採用・${output.rows.length - added}領域を除外しました。プロジェクトまたは設定プリセットで保存できます。`);
    } catch (error) { status(error.message); }
    finally { busy(false); }
  };
  return {
    setup(meta) {
      capabilities = meta;
      $("writer-open").hidden = !meta;
      $("writer-capability").textContent = meta?.ocr
        ? "原稿をアップロードして、学習に使うラベルを確認します。原稿画像はプロジェクトに保存されません。"
        : "この環境には原稿OCRの資産がありません。保存済みのプロフィールは利用できます。";
      sheets.setup(meta?.ocr);
      busy(false);
    },
    refresh,
  };
}
