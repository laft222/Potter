/* Exercise the speed-dependent geometry, ink and motion in Studio. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const artifacts = process.env.PLOTTER_PHASE81_ARTIFACTS || "runs/phase8.1/browser";

async function scenario() {
  await fs.mkdir(artifacts, {recursive: true});
  const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;
  const browser = await chromium.launch({executablePath, args: ["--no-sandbox", "--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport: {width: 1520, height: 1200}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const id = name => page.locator("#" + name);
  const done = () => page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent));
  const shot = name => page.screenshot({path: path.join(artifacts, name + ".png"), animations: "disabled", fullPage: name === "stroke-motion"});
  async function result(action) {
    const [response] = await Promise.all([
      page.waitForResponse(r => r.ok() && r.url().endsWith("/result"), {timeout: 60_000}),
      action(),
    ]);
    return response.json();
  }
  async function compare(button, count) {
    await id(button).click();
    const dialog = id("engine-compare");
    await dialog.waitFor({state: "visible", timeout: 60_000});
    assert.equal(await id("compare-grid").locator("img").count(), count);
    await page.waitForFunction(() => [...document.querySelectorAll("#compare-grid img")].every(img => img.complete && img.naturalWidth));
    return dialog;
  }

  try {
    await page.goto(base);
    await done();
    await id("text").fill("木と水、手と心。\nまたお会いしましょう。");
    const first = await result(() => id("glyph-engine").selectOption("phase81"));
    assert.equal(first.track.model, "phase8.1");
    await done();
    assert.match(await id("active-motion").innerText(), /Phase 8\.1/);
    let dialog = await compare("compare-engine", 2);
    assert.match(await id("compare-grid").innerText(), /Phase 8\.0[\s\S]+Phase 8\.1/);
    await shot("engine-comparison");
    await dialog.getByRole("button", {name: "閉じる"}).click();

    const shape = page.locator('[data-setting="shape_mode"]');
    await result(() => shape.selectOption("fixed"));
    await done();
    await result(() => shape.selectOption("dynamic"));
    await done();
    dialog = await compare("compare-speed", 3);
    assert.match(await id("compare-grid").innerText(), /28 mm\/s[\s\S]+57 mm\/s[\s\S]+93 mm\/s/);
    await shot("speed-comparison");
    await dialog.getByRole("button", {name: "閉じる"}).click();

    await id("show-heat").click();
    assert.match(await id("heat-legend").innerText(), /実際の接触速度/);
    assert.ok(await id("page-svg").locator('path[stroke="#315f96"]').count());
    await shot("speed-map");

    await page.getByRole("button", {name: "木（1文字目）"}).click();
    await id("edit-stroke").selectOption("3");
    assert.match(await id("stroke-motion-note").innerText(), /右払い/);
    await id("review-stroke-motion").click();
    assert.match(await id("cursor-status").innerText(), /離筆.+相対高さ/);
    assert.match(await id("graph-time-range").innerText(), /選択筆画の前後/);
    const graphs = id("graphs");
    assert.equal(await graphs.locator("svg").count(), 6);
    assert.match(await graphs.textContent(), /曲率制約後/);
    assert.match(await graphs.textContent(), /ジャーク/);
    await id("speed").selectOption("0.25");
    const before = Number(await id("seek").inputValue());
    await id("play").click();
    await page.waitForFunction(t => Number(document.getElementById("seek").value) > t + .03, before);
    await id("play").click();
    await id("review-stroke-motion").click();
    await shot("stroke-motion");
    await id("graphs-whole-page").click();
    assert.equal(await id("graph-scope").isVisible(), false);
    assert.deepEqual(errors, []);
    console.log("PASS Phase 8.0/8.1, three writing speeds, fixed/dynamic, heatmap, six synchronized traces and quarter-speed playback");
  } finally {
    await browser.close();
  }
}

scenario().catch(error => { console.error(error); process.exitCode = 1; });
