const node = id => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";

function svg(tag, attrs) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  return element;
}

export function hardwarePanel({request, download}) {
  const dialog = node("hardware-dialog");
  const el = name => node("hw-" + name);
  let frame, paper, fitted, busy = false, timer;
  const number = name => el(name).value.trim() === "" ? NaN : el(name).valueAsNumber;
  const pose = () => {
    const value = el("pose").value.trim();
    if (!value) return null;
    const xyz = value.split(",").map(part => part.trim() ? Number(part) : NaN);
    if (xyz.length !== 3 || !xyz.every(Number.isFinite)) throw Error("撮影XYZはカンマ区切りで入力してください。");
    return xyz;
  };
  const report = (text, error = false) => {
    el("result").dataset.error = String(error);
    el("result").textContent = text;
  };
  const calibrationInput = () => JSON.parse(el("calibration").value);
  const printCalibration = data => { el("calibration").value = JSON.stringify(data, null, 2); };
  const showFit = data => {
    fitted = data;
    el("save-calibration").disabled = !data;
    el("validation").textContent = data ?
      `校正RMSE ${data.fit_rmse_mm.toFixed(2)} mm · 独立点最大誤差 ${data.holdout_max_mm.toFixed(2)} mm` : "";
  };
  function draw() {
    const view = el("view");
    if (!frame) {
      view.setAttribute("hidden", "");
      return;
    }
    const [width, height] = frame.size;
    view.removeAttribute("hidden");
    view.setAttribute("viewBox", `0 0 ${width} ${height}`);
    view.replaceChildren(svg("image", {href: frame.image, width, height}));
    if (paper?.machine && el("grid").checked) {
      for (const points of paper.grid_px) {
        view.append(svg("polyline", {points: points.join(" "), fill: "none", stroke: "#56caf2", "stroke-width": 1.4}));
      }
    }
    if (paper) {
      view.append(svg("polygon", {points:paper.corners_px.join(" "), fill:"none", stroke:"#eeae3c", "stroke-width":3}));
    }
    if (el("pick").checked && el("calibration").value) {
      try {
        const raw = calibrationInput();
        for (const [key, color] of [["pixel", "#36ded6"], ["holdout_px", "#f482b7"]]) {
          for (const [cx,cy] of raw[key]) view.append(svg("circle", {cx,cy,r:4,fill:color,stroke:"#193348"}));
        }
      } catch { /* The input can be incomplete while editing. */ }
    }
  }
  function showPaper(value) {
    paper = value;
    const m = value?.machine;
    const confidence = value ? `輪郭スコア ${value.confidence.toFixed(3)}` : "";
    el("paper").textContent = m ? [
      confidence, `幅 ${m.width_mm.toFixed(2)} mm × 高さ ${m.height_mm.toFixed(2)} mm`,
      `機械XY ${m.origin_mm.map(x => x.toFixed(2)).join(", ")} mm · 角度 ${m.angle_deg.toFixed(2)}°`,
      `公称範囲内の余白付き領域 ${m.nominal_paper_region_mm.length} 頂点 · ペン到達範囲は未検証`,
    ].join("\n") : [confidence, value?.reason].filter(Boolean).join("\n");
    draw();
  }
  function showFrame(data) {
    frame = data;
    el("save-image").disabled = !data;
    const label = {mock:"模擬画像",live:"LANカメラ",file:"読込画像"};
    el("pose").value = data?.pose?.join(", ") || "";
    el("frame-info").textContent = data
      ? `${label[data.source]} · ${data.size.join(" × ")} px` + (data.transport_latency_s == null ? "" : ` · 取得 ${data.transport_latency_s.toFixed(2)} 秒`)
      : "撮影画像を取得してください。";
    showPaper(data?.paper || null);
  }
  function showStatus(status) {
    const live = status.type === "live";
    el("motion").disabled = live;
    el("mode").textContent = live ? "実機LAN接続 · 運動・Gコードはロック中" : "模擬機を使用中";
    el("device").textContent = [
      status.reported_state,
      status.firmware ? `FW ${status.firmware}` : "FW 未取得",
      status.xyz ? `XYZ ${status.xyz.join(", ")} mm` : "XYZ 未確認",
      status.homed == null ? "原点 未確認" : status.homed ? "原点あり" : "原点未確立",
      status.nozzle_c == null ? null : `ノズル ${status.nozzle_c} °C`,
    ].filter(Boolean).join(" · ");
  }

  async function invoke(action, options = {}) {
    if (busy) return;
    busy = true;
    report("処理中…");
    try {
      const {id} = await (await request("/api/jobs", {operation:"hardware", project:{action, ...options}})).json();
      for (;;) {
        const status = await (await request("/api/jobs/" + id)).json();
        if (status.state === "error") throw Error(status.error);
        if (status.state === "cancelled") throw Error("操作を中止しました。");
        if (status.state === "done") break;
        await new Promise(resolve => setTimeout(resolve, 160));
      }
      const data = await (await request("/api/jobs/" + id + "/result")).json();
      if (data.status) showStatus(data.status);
      if (action === "connect" || action === "disconnect") {
        el("live").checked = false;
        showFrame(null);
        showFit(null);
        el("calibration").value = "";
      }
      if (data.image) showFrame(data);
      else if (data.paper) showPaper(data.paper);
      if (data.calibration_input) {
        showFit(null);
        printCalibration(data.calibration_input);
        el("plane").value = data.calibration_input.plane_z;
      }
      if (data.calibration) showFit(data.calibration);
      el("log").textContent = data.log.map(row => `${row.s.toFixed(2)} s  ${row.action}  ${row.state}`).join("\n");
      report(data.completion || (data.move ? "座標確認・撮影・認識が完了しました（模擬）。" : "完了しました。"));
    } catch (error) {
      if (["recognize","capture"].includes(action)) showPaper(null);
      if (action === "frame") el("live").checked = false;
      report(error.message, true);
    } finally {
      busy = false;
    }
  }
  function perform(callback) {
    try { callback(); } catch (error) { report(error.message, true); }
  }
  const motion = () => ({cold_confirmed:el("cold").checked, feed:number("feed")});
  const plane = () => Number.isFinite(number("plane")) ? number("plane") : null;
  function repeat() {
    clearTimeout(timer);
    if (dialog.open && el("live").checked) {
      timer = setTimeout(async () => {
        if (dialog.open && el("live").checked) await invoke("frame");
        repeat();
      }, 1200);
    }
  }

  return {
    setup(config) {
      if (!config) return;
      node("hardware-open").hidden = false;
      node("hardware-open").onclick = () => { dialog.showModal(); void invoke("status"); };
      el("close").onclick = () => dialog.close();
      dialog.addEventListener("close", () => { el("live").checked = false; repeat(); el("code").value = ""; });
      el("target").querySelector('[value="live"]').hidden = !config.live;
      el("target").onchange = () => { el("live-fields").hidden = el("target").value !== "live"; };
      el("connect").onclick = () => {
        const options = {mode: el("target").value};
        if (options.mode === "live") {
          Object.assign(options, {serial:el("serial").value.trim(), access_code:el("code").value.trim(),
            certificate:el("pin").value.replaceAll(":", "").trim(), camera_certificate:el("camera-pin").value.replaceAll(":", "").trim()});
        }
        el("code").value = "";
        void invoke("connect", options);
      };
      for (const button of dialog.querySelectorAll("[data-hw]")) {
        button.onclick = () => invoke(button.dataset.hw, motion());
      }
      el("light-on").onclick = () => invoke("light", {on:true});
      el("light-off").onclick = () => invoke("light", {on:false});
      el("move").onclick = () => invoke("move", {...motion(), xyz:["x","y","z"].map(number), relative:el("relative").value === "relative"});
      el("capture").onclick = () => invoke("capture", {...motion(), calibration:fitted, plane_z:plane()});
      el("gcode-run").onclick = () => invoke("gcode", {...motion(), gcode:el("gcode").value});
      el("live").onchange = repeat;
      el("grid").onchange = draw;
      el("pick").onchange = draw;
      el("image-file").onchange = async event => {
        const file = event.target.files[0];
        if (!file) return;
        if (file.size > 3_000_000 || !["image/jpeg","image/png","image/webp"].includes(file.type)) {
          report("3 MB以下のJPEG・PNG・WebPを選択してください。", true);
          return;
        }
        try {
          const bitmap = await createImageBitmap(file);
          const size = [bitmap.width, bitmap.height];
          bitmap.close();
          const reader = new FileReader();
          reader.onload = () => showFrame({image:reader.result, size, source:"file"});
          reader.onerror = () => report("画像を読み込めません。", true);
          reader.readAsDataURL(file);
        } catch { report("画像を読み込めません。", true); }
      };
      el("save-image").onclick = async () => {
        if (!frame) return;
        const [header, encoded] = frame.image.split(",");
        const image = new Blob([Uint8Array.from(atob(encoded), char => char.charCodeAt(0))],
          {type:header.slice(5, -7)});
        download(image, "h12-frame." + image.type.split("/")[1]);
      };
      el("recognize").onclick = () => perform(() => {
        if (!frame) throw Error("先に撮影画像を開いてください。");
        void invoke("recognize", {image:frame.image, image_source:frame.source, calibration:fitted, pose:pose(), plane_z:plane()});
      });
      el("init-calibration").onclick = () => perform(() => {
        if (!frame) throw Error("校正に使う画像を開いてください。");
        if (!pose() || plane() == null) throw Error("撮影XYZと紙面Zを入力してください。");
        printCalibration({size:frame.size, pose:pose(), plane_z:plane(), source:el("source").value, fixture_only:frame.source === "mock",
          pixel:[], machine:[], holdout_px:[], holdout_mm:[]});
        showFit(null);
        draw();
      });
      el("view").onclick = event => {
        if (!el("pick").checked || !frame) return;
        perform(() => {
          const xy = ["point-x","point-y"].map(number);
          if (!xy.every(Number.isFinite)) throw Error("この点の機械XYを入力してください。");
          const raw = calibrationInput();
          const inverse = el("view").getScreenCTM().inverse();
          const pt = new DOMPoint(event.clientX, event.clientY).matrixTransform(inverse);
          const holdout = el("holdout").checked;
          raw[holdout ? "holdout_px" : "pixel"].push([pt.x,pt.y]);
          raw[holdout ? "holdout_mm" : "machine"].push(xy);
          printCalibration(raw);
          showFit(null);
          draw();
        });
      };
      el("calibration").oninput = () => { showFit(null); draw(); };
      el("fit").onclick = () => perform(() => invoke("calibrate", {calibration:calibrationInput()}));
      el("save-calibration").onclick = () => {
        if (fitted) download(new Blob([JSON.stringify(fitted,null,2)],{type:"application/json"}),"h12-calibration.json");
      };
      el("calibration-file").onchange = async event => {
        const file = event.target.files[0];
        if (!file || file.size > 100000) return;
        try {
          const raw = JSON.parse(await file.text());
          printCalibration(raw);
          showFit(null);
          await invoke("calibrate", {calibration:raw});
        } catch { report("校正JSONを読み込めません。", true); }
      };
    },
  };
}
