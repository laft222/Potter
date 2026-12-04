const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

async function main() {
  const output = "runs/phaseS10.4/browser";
  await fs.mkdir(output, {recursive:true});
  const browser = await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM,args:["--no-sandbox"]});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    page.setDefaultTimeout(120000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const $ = id => page.locator("#"+id);
    const result = () => page.waitForResponse(r => r.ok() && r.url().endsWith("/result"));
    await page.goto(process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000");
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("生成完了"));
    await $("writer-open").click();
    await $("training-sheets").locator("summary").click();
    const planned = result();
    await $("sheet-generate").click();
    const plan = await (await planned).json();
    assert.equal(plan.budget,300);
    assert.equal(plan.pages.length,6);
    await $("sheet-page").locator("option").last().waitFor({state:"attached"});
    const planFile = page.waitForEvent("download");
    await $("sheet-plan-export").click();
    await (await planFile).saveAs(output+"/studio-plan.json");
    assert.equal(JSON.parse(await fs.readFile(output+"/studio-plan.json","utf8")).pages[0].id,plan.pages[0].id);
    const downloading = page.waitForEvent("download");
    await $("sheet-print").click();
    const pdf = await downloading;
    await pdf.saveAs(output+"/studio-sheet.pdf");
    assert.match((await fs.readFile(output+"/studio-sheet.pdf")).subarray(0,8).toString(), /%PDF/);
    await $("writer-name").fill("デジタル検証専用");
    await $("writer-license").fill("KanjiVG CC BY-SA 3.0");
    await $("writer-image").setInputFiles("runs/phaseS10.4/digital-fixture.png");
    await $("sheet-photo").locator("image").waitFor({state:"visible"});
    const corners = [[15/210,58/297],[195/210,58/297],[195/210,232/297],[15/210,232/297]];
    await $("sheet-photo").scrollIntoViewIfNeeded();
    for (const [x,y] of corners) {
      const pt = await $("sheet-photo").evaluate((svg,xy) => {
        const [,,w,h] = svg.getAttribute("viewBox").split(" ").map(Number);
        const p = new DOMPoint(xy[0]*w,xy[1]*h).matrixTransform(svg.getScreenCTM());
        return [p.x,p.y];
      },[x,y]);
      await page.mouse.click(...pt);
    }
    assert.equal(await $("sheet-photo").locator("circle").count(),4);
    await $("sheet-page").selectOption(plan.pages.at(-1).id);
    assert.equal(await $("sheet-scan").isDisabled(),true);
    await $("sheet-page").selectOption(plan.pages[0].id);
    const scanned = result();
    await $("sheet-scan").click();
    const audit = await (await scanned).json();
    assert.equal(audit.analysis.regions.length,6);
    await $("writer-learn").waitFor({state:"visible"});
    const learning = result();
    await $("writer-learn").click();
    const learned = await (await learning).json();
    assert.ok(learned.profile.samples.length>=3);
    assert.equal(learned.profile.source.sheet.id, plan.pages[0].id);
    await page.waitForFunction(()=>document.querySelector("#writer-list").textContent.includes("デジタル検証専用"));
    await page.screenshot({path:output+"/registered.png"});
    await $("writer-target").selectOption("0");
    await $("sheet-collected").click();
    await page.waitForFunction(()=>document.querySelector("#sheet-report").textContent.includes("字採用"));
    assert.deepEqual(errors,[]);
    console.log("PASS PDF, corner clicks, holdout separation, training, and observed feature coverage");
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
