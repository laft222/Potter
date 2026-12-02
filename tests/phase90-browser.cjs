/* Regression of Phase 9.0 in the actual browser, including project persistence. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const artifacts = process.env.PLOTTER_PHASE90_ARTIFACTS || "runs/phase9.0/browser";

async function scenario() {
  await fs.mkdir(artifacts,{recursive:true});
  const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;
  const browser = await chromium.launch({executablePath,args:["--no-sandbox","--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport:{width:1500,height:1050},acceptDownloads:true});
  const errors = [];
  page.on("pageerror",error => errors.push(error.message));
  const id = name => page.locator("#"+name);
  const setting = name => page.locator(`[data-setting="${name}"]`);
  const tab = name => page.locator(`[data-tab="${name}-settings"]`);
  const done = () => page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent));
  const shot = name => page.screenshot({path:path.join(artifacts,name+".png"),animations:"disabled"});
  async function result(action) {
    const [response] = await Promise.all([
      page.waitForResponse(r => r.ok() && r.url().endsWith("/result"),{timeout:60_000}),
      action(),
    ]);
    return await response.json();
  }
  async function comparison(button, captions, filename) {
    await id(button).click();
    const dialog = id("engine-compare");
    await dialog.waitFor({state:"visible",timeout:60_000});
    assert.match(await dialog.innerText(),captions);
    await page.waitForFunction(() => Array.from(document.querySelectorAll("#compare-grid img")).every(x => x.complete && x.naturalWidth));
    await shot(filename);
    await dialog.getByRole("button",{name:"閉じる"}).click();
  }

  try {
    await page.goto(base);
    await done();
    await id("text").fill("ご一緒に川の近くで、\n三日間、一人で過ごしました。");
    await result(() => id("glyph-engine").selectOption("phase90"));
    await done();
    await tab("paper").click();
    const preview = await result(() => setting("direction").selectOption("vertical"));
    await done();
    assert.equal(preview.track.model,"phase8.1");
    assert.equal(preview.document.direction,"vertical");
    await tab("space").click();
    await page.getByRole("button",{name:"一（2文字目）"}).click();
    assert.ok(await id("page-svg").locator(".logical-cell").count() >= 10);
    assert.match(await id("space-measures").innerText(),/送り.+余白/);
    await shot("space-overlay");
    await id("space-x").fill("1.2");
    const updated = await result(() => id("apply-space").click());
    await done();
    const old = preview.document.glyphs[1];
    const moved = updated.document.glyphs[1];
    assert.deepEqual(moved.placement.offset_mm,[1.2,0]);
    assert.deepEqual(moved.local,old.local);
    assert.equal(moved.box_mm[0],Number((old.box_mm[0]+1.2).toFixed(5)));
    await comparison("compare-layout",/外接矩形[\s\S]+固定文字枠[\s\S]+統合配置/,"layout-comparison");
    await comparison("compare-engine",/Phase 8\.1[\s\S]+Phase 9\.0/,"engine-comparison");

    await id("project-menu").locator("summary").click();
    const pending = page.waitForEvent("download");
    await page.getByRole("button",{name:"プロジェクトを保存"}).click();
    const download = await pending;
    const project = path.join(artifacts,"saved-project.json");
    await download.saveAs(project);
    const state = JSON.parse(await fs.readFile(project,"utf8"));
    assert.deepEqual(state.placements["1"],{character:"一",xy_mm:[1.2,0]});
    await id("project-file").setInputFiles(project);
    await done();
    await page.getByRole("button",{name:"一（2文字目）"}).click();
    assert.equal(await id("space-x").inputValue(),"1.2");
    await result(() => id("reset-space").click());
    await done();
    assert.equal(await id("space-x").inputValue(),"0");

    await tab("pen").click();
    const online = await result(() => setting("glyph_source").selectOption("online"));
    await done();
    assert.ok(online.document.glyphs.some(g => g.source_study.order?.includes("observed")));
    assert.ok(online.document.glyphs.some(g => g.source_study.fallback === "no-teacher-for-character"));
    await shot("source-select");
    assert.deepEqual(errors,[]);
    console.log("PASS vertical logical cells, pair/source comparisons, separate XY edit, project save/load and teacher fallback");
  } finally {
    await browser.close();
  }
}
scenario().catch(error => { console.error(error); process.exitCode = 1; });
