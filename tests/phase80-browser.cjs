/* Verify the motion engine through the actual Studio controls. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const artifacts = process.env.PLOTTER_PHASE80_ARTIFACTS || "runs/phase8.0/browser";

async function scenario() {
  await fs.mkdir(artifacts, {recursive:true});
  const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;
  const browser = await chromium.launch({executablePath,args:["--no-sandbox","--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport:{width:1550,height:1200}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const id = (name) => page.locator("#"+name);
  const done = () => page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent));
  const shot = (name) => page.screenshot({path:path.join(artifacts,name+".png"),animations:"disabled"});
  try {
    await page.goto(base);
    await done();
    await id("text").fill("木と水、手と心。\nまたお会いしましょう。");
    const gate = page.waitForResponse(r => r.ok() && r.url().endsWith("/result"), {timeout:60_000});
    await id("glyph-engine").selectOption("phase80");
    const generated = await (await gate).json();
    assert.equal(generated.track.model,"phase8.0");
    await done();

    await id("compare-engine").click();
    await id("engine-compare").waitFor({state:"visible",timeout:60_000});
    const figures = id("compare-grid").locator("img");
    assert.equal(await figures.count(),3);
    assert.notEqual(await figures.nth(1).getAttribute("src"),await figures.nth(2).getAttribute("src"));
    await shot("engine-comparison");
    await id("engine-compare").getByRole("button",{name:"閉じる"}).click();

    await page.getByRole("button",{name:"木（1文字目）"}).click();
    await id("edit-stroke").selectOption("3");
    assert.match(await id("stroke-motion-note").innerText(),/右払い/);
    await id("review-stroke-motion").click();
    assert.match(await id("cursor-status").innerText(),/離筆.+相対高さ/);
    assert.equal(await id("graphs").locator("svg").count(),3);
    await id("speed").selectOption("0.25");
    const before = Number(await id("seek").inputValue());
    await id("play").click();
    await page.waitForFunction(previous => Number(document.getElementById("seek").value) > previous + .03, before);
    await id("play").click();
    await id("review-stroke-motion").click();
    await shot("stroke-motion");

    await id("show-path").click();
    await id("show-order").check();
    assert.ok(await page.locator("#page-svg polyline[stroke-dasharray]").count() > 0);
    await shot("centerlines");
    assert.deepEqual(errors,[]);
    console.log("PASS three-engine comparison, selected-stroke flight, graphs, quarter speed and centerlines.");
  } finally {
    await browser.close();
  }
}
scenario().catch(error => { console.error(error); process.exitCode = 1; });
