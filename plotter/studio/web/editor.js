import { path, svg } from "./timeline.js";

const $ = (id) => document.getElementById(id);
const clone = (value) => structuredClone(value);
const clamp = (value) => Math.round(Math.max(-240, Math.min(340, value)) * 1000) / 1000;

function option(label, value) {
  const node = document.createElement("option");
  node.textContent = label;
  node.value = value;
  return node;
}

function line(a, b) {
  return [a, [0,1].map((i) => a[i]+(b[i]-a[i])/3), [0,1].map((i) => a[i]+(b[i]-a[i])*2/3), b];
}

export function glyphEditor({ apply, save, compareTransfer, reviewMotion, draftChanged }) {
  const board = $("edit-board");
  const strokeMenu = $("edit-stroke");
  const componentMenu = $("edit-component");
  const colors = ["#34715b", "#b17049", "#456a92", "#87568b", "#78834c"];
  let glyph = null, draft = [], which = -1, part = "all", undo = [], redo = [], drag = null;
  let baseDraft = "";

  function strokeLabels() {
    const groupNames = new Map(draft.map((row) => [row.part, row.component || "筆画"]));
    if (!groupNames.has(Number(part))) part = "all";
    componentMenu.replaceChildren(option("すべて", "all"), ...[...groupNames].map(([i, name]) => option(`${name} ${i+1}`, i)));
    componentMenu.value = part;
    strokeMenu.replaceChildren(...draft.map((row,i) => option(`${i+1} · ${row.component || "筆画"}`, i)));
    strokeMenu.selectedIndex = which;
    for (const id of ["remove-stroke", "reverse-stroke"]) $(id).disabled = which < 0;
    $("join-stroke").disabled = $("down-stroke").disabled = which < 0 || which === draft.length-1;
    $("up-stroke").disabled = which <= 0;
    $("transform-part").disabled = !draft.length;
    $("undo-edit").disabled = !undo.length;
    $("redo-edit").disabled = !redo.length;
    $("add-stroke").disabled = draft.length >= 64;
    $("save-glyph").disabled = !draft.length;
    const changed = JSON.stringify(draft) !== baseDraft;
    const component = part === "all" ? null : glyph?.components[Number(part)];
    $("plan-part").hidden = !glyph?.component_decisions?.length;
    $("plan-part").disabled = !changed || !component?.authored || !component.role || glyph.source === "edited";
    const reasons = {"stroke-length":"筆画長", "internal-contact":"部品内の接触",
      "host-contact":"周囲との接触", "unsupported-stroke-map":"筆画対応"};
    const methods = {"role-template":"役割別の軌跡", "anchored-motion":"端点を保つ軌跡", "learned-motion":"筆画見本", retained:"元の軌跡", authored:"設計字形"};
    $("part-trace").textContent = (glyph?.component_decisions || []).map(({component,method,reason}) =>
      `${component} ${methods[method]}${reason ? `（${reasons[reason] || reason}）` : ""}`).join(" · ");
    const goals = {stop:"とめ", hook:"はね", "left-sweep":"左払い", "right-sweep":"右払い", dot:"点", curve:"曲線"};
    const movement = glyph?.local[which]?.movement;
    const inspect = $("review-stroke-motion");
    inspect.hidden = !movement;
    inspect.disabled = changed;
    $("stroke-motion-note").textContent = movement
      ? `${goals[movement.goal]} · ${movement.geometry === "retained" ? "既存の軌跡" : "運筆から組み立てた軌跡"}`
      : "";
    draftChanged(changed);
  }

  function draw(focus) {
    board.replaceChildren(svg("path", { d:"M0 0H100V100H0ZM50 0V100M0 50H100", fill: "none", stroke:"#dae5d9", "stroke-width": ".6" }));
    draft.forEach((row, i) => {
      const c = row.cubics, active = i === which;
      const paint = colors[row.part % colors.length];
      const candidate = svg("path", { d: path(c), fill:"none", stroke:paint, "stroke-width":active ? 2.5 : 1.9, "stroke-linecap":"round", opacity: part === "all" || Number(part) === row.part ? 1 : .28, "data-stroke":i });
      candidate.addEventListener("click", () => pick(i));
      board.append(candidate);
      const a = c[0][0], b = c.at(-1)[3];
      board.append(svg("circle",{cx:a[0],cy:a[1],r:1.7,fill:paint,"pointer-events":"none"}),
                   svg("circle",{cx:b[0],cy:b[1],r:1.7,fill:"#fff",stroke:paint,"pointer-events":"none"}),
                   svg("text",{x:a[0]-4,y:a[1]-3,fill:paint,"font-size":5.8,"pointer-events":"none"},i+1));
    });
    const stroke = draft[which];
    if (!stroke) return;
    stroke.cubics.forEach((c, segment) => {
      board.append(svg("polyline", { points:c.map((p) => p.join(",")).join(" "), stroke:"#8aaa92", fill:"none", "stroke-width":".45", "pointer-events":"none" }));
      c.forEach(([x,y], i) => {
        if (segment > 0 && i === 0) return;
        const id = `${segment}-${i}`;
        const grip = svg("circle", {
          cx:x, cy:y, r:i===0 || i===3 ? 2.6 : 2.15, class:"grip",
          fill:i===0 || i===3 ? "#25624c" : "#f9fcf7", stroke:"#4b846c", "stroke-width":".9",
          "data-point":id, tabindex:0, role:"button", "aria-label":`曲線 ${segment+1} 制御点 ${i+1}`,
        });
        board.append(grip);
        if (id === focus) grip.focus();
      });
    });
  }

  function refresh() {
    strokeLabels();
    draw();
    $("edit-error").textContent = "";
  }

  function pick(index) {
    which = index;
    strokeMenu.selectedIndex = index;
    refresh();
  }

  function record(before = draft) {
    undo.push({draft:clone(before), which});
    if (undo.length > 60) undo.shift();
    redo = [];
  }

  function revert(source, destination) {
    if (!source.length) return;
    destination.push({draft:clone(draft), which});
    const next = source.pop();
    draft = next.draft;
    which = Math.min(next.which, draft.length-1);
    refresh();
  }

  function updatePoint(segment, i, xy) {
    const cubics = draft[which].cubics;
    cubics[segment][i] = xy;
    if (i === 0 && segment > 0) cubics[segment-1][3] = xy;
    if (i === 3 && segment < cubics.length-1) cubics[segment+1][0] = xy;
  }

  board.addEventListener("pointerdown", (e) => {
    const key = e.target.dataset.point;
    if (!key) return;
    e.preventDefault();
    board.setPointerCapture(e.pointerId);
    drag = {key, prior:clone(draft), moved:false, id:e.pointerId};
  });
  board.addEventListener("pointermove", (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    const xy = new DOMPoint(e.clientX,e.clientY).matrixTransform(board.getScreenCTM().inverse());
    const [i,j] = drag.key.split("-").map(Number);
    updatePoint(i,j,[clamp(xy.x),clamp(xy.y)]);
    drag.moved = true;
    draw();
  });
  function finishDrag(e) {
    if (!drag || drag.id !== e.pointerId) return;
    if (drag.moved) record(drag.prior);
    drag = null;
    refresh();
  }
  board.addEventListener("pointerup", finishDrag);
  board.addEventListener("pointercancel", finishDrag);
  board.addEventListener("keydown",(e) => {
    const key = e.target.dataset.point;
    const delta = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if (!key || !delta) return;
    e.preventDefault();
    const [i,j] = key.split("-").map(Number);
    record();
    updatePoint(i,j,draft[which].cubics[i][j].map((x,n) => clamp(x+delta[n]*(e.shiftKey ? 4 : 1))));
    strokeLabels();
    draw(key);
  });

  strokeMenu.addEventListener("change", () => pick(Number(strokeMenu.value)));
  componentMenu.addEventListener("change", () => { part = componentMenu.value; refresh(); });
  $("add-stroke").onclick = () => {
    record();
    const group = part === "all" ? Math.min(64,Math.max(-1,...draft.map((r) => r.part))+1) : Number(part);
    const component = draft.find((r) => r.part === group)?.component || "";
    draft.push({part:group,component,cubics:[line([30,40],[67,61])]});
    pick(draft.length-1);
  };
  $("remove-stroke").onclick = () => {
    record();
    draft.splice(which,1);
    pick(Math.min(which,draft.length-1));
  };
  $("reverse-stroke").onclick = () => {
    record();
    draft[which].cubics.reverse().forEach((segment) => segment.reverse());
    refresh();
  };
  $("join-stroke").onclick = () => {
    const current = draft[which], next = draft[which+1];
    if (current.cubics.length + next.cubics.length >= 512) return;
    record();
    const end = current.cubics.at(-1)[3], start = next.cubics[0][0];
    if (Math.hypot(start[0]-end[0],start[1]-end[1]) > .0001) current.cubics.push(line(end,start));
    else next.cubics[0][0] = end;
    current.cubics.push(...next.cubics);
    draft.splice(which+1,1);
    refresh();
  };
  function reorder(step) {
    record();
    [draft[which], draft[which+step]] = [draft[which+step],draft[which]];
    pick(which+step);
  }
  $("up-stroke").onclick = () => reorder(-1);
  $("down-stroke").onclick = () => reorder(1);
  $("undo-edit").onclick = () => revert(undo, redo);
  $("redo-edit").onclick = () => revert(redo, undo);

  $("transform-part").onclick = () => {
    const fields = ["x","y","w","h","a"].map((k) => $("part-"+k));
    if (fields.some((field) => field.value === "" || !field.checkValidity())) {
      $("edit-error").textContent = "部品の移動量・倍率・角度の範囲を確認してください。";
      return;
    }
    const rows = draft.filter((r) => part === "all" || r.part === Number(part));
    if (!rows.length) return;
    const [dx,dy,w,h,deg] = fields.map((field) => field.valueAsNumber);
    const angle = deg * Math.PI / 180;
    const points = rows.flatMap((row) => row.cubics.flat());
    const [cx,cy] = [0,1].map((i) => {
      const q = points.map((p) => p[i]); return (Math.min(...q)+Math.max(...q))/2;
    });
    record();
    for (const row of rows) row.cubics = row.cubics.map((segment) => segment.map(([x,y]) => {
      const a = (x-cx)*w, b = (y-cy)*h;
      return [clamp(cx+a*Math.cos(angle)-b*Math.sin(angle)+dx),clamp(cy+a*Math.sin(angle)+b*Math.cos(angle)+dy)];
    }));
    refresh();
  };

  function payload() {
    return {alt: glyph.alt, strokes:clone(draft)};
  }

  $("apply-alt").onclick = () => {
    const alt = $("edit-alt").value;
    apply(glyph, {alt}, $("edit-scope").value);
  };
  $("review-stroke-motion").onclick = () => reviewMotion(glyph, which);
  $("plan-part").onclick = () => compareTransfer(glyph, Number(part), payload());
  $("apply-edit").onclick = () => apply(glyph, payload(), $("edit-scope").value);
  $("save-glyph").onclick = () => save(glyph, payload());

  return {
    select(selected, force=false) {
      $("editor-main").hidden = !selected;
      $("editor-empty").hidden = Boolean(selected);
      if (!selected) {
        glyph = null;
        draftChanged(false);
        return;
      }
      if (!force && glyph?.index === selected.index && glyph.character === selected.character && selected.source === "edited") {
        glyph = selected;
        $("edit-source").textContent = "編集済み";
        return;
      }
      glyph = selected;
      draft = glyph.local.map(({cubics,component,part}) => ({cubics:clone(cubics),component,part}));
      baseDraft = JSON.stringify(draft);
      which = draft.length ? 0 : -1;
      part = "all";
      undo = [];
      redo = [];
      $("edit-char").textContent = glyph.character;
      $("edit-source").textContent = ({authored:"設計字形", edited:"編集済み", unsupported:"未対応", "KanjiVG fallback":"補完字形", "KanjiVG reference":"KanjiVG参考字形", "learned components":"学習部品", "rule components":"規則による部品", "partial with KanjiVG":"部品の一部を補完", "role-conditioned":"役割別の字形","role-conditioned + KanjiVG":"役割別の字形・一部補完","authored phase7":"Phase 7.0設計字形","learned motion + KanjiVG":"筆画見本・一部補完","authored punctuation":"設計記号", "authored small kana":"設計小書き文字", "authored kana with mark":"設計字形・濁点等"})[glyph.source] || glyph.source;
      $("edit-alt").value = glyph.alt || "hand";
      refresh();
    },
  };
}
