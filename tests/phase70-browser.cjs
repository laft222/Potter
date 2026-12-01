/* Phase 7 engine switching, comparison, and a reversible component transfer. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const artifacts = process.env.PLOTTER_PHASE70_ARTIFACTS || "runs/phase7.0/browser";

async function scenario() {
  await fs.mkdir(artifacts, {recursive:true});
  const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;
  const browser = await chromium.launch({executablePath,args:["--no-sandbox","--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport:{width:1450,height:1120},acceptDownloads:true});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const id = (name) => page.locator("#"+name);
  const done = () => page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent));
  const shot = (name) => page.screenshot({path:path.join(artifacts,name+".png"),animations:"disabled"});
  try {
    await page.goto(base);
    await done();
    await id("text").fill("海と湖、森林を歩く。\nまた会える日を楽しみにしています。");
    await id("glyph-engine").selectOption("phase70");
    await done();
    await id("compare-engine").click();
    await id("engine-compare").waitFor({state:"visible"});
    const images = id("compare-grid").locator("img");
    assert.equal(await images.count(), 3);
    assert.notEqual(await images.nth(0).getAttribute("src"), await images.nth(1).getAttribute("src"));
    await shot("engine-comparison");
    await id("engine-compare").getByRole("button",{name:"閉じる"}).click();

    await page.locator("#page-svg .target").first().click();
    const component = id("edit-component").getByRole("option",{name:/^氵/});
    await id("edit-component").selectOption(await component.getAttribute("value"));
    await id("editor-settings").locator("summary").filter({hasText:"部品を変形"}).click();
    await id("part-x").fill("1");
    await id("transform-part").click();
    await id("plan-part").click();
    await id("component-compare").waitFor({state:"visible"});
    assert.match(await id("part-candidate").innerText(), /湖/);
    assert.equal(await id("component-grid").locator("svg").count(), 2);
    await shot("component-transfer");
    await id("confirm-part").click();
    await done();
    await id("undo-applied").click();
    await done();
    await page.locator("#page-svg .target").first().click();
    await shot("studio");
    assert.deepEqual(errors, []);
    console.log("Phase 7 engine comparison, component preview, apply and undo passed.");
  } finally {
    await browser.close();
  }
}
scenario().catch(error => { console.error(error); process.exitCode = 1; });
