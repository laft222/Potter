const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const path = require("node:path");
const fs = require("node:fs/promises");
async function run() {
  const browser = await chromium.launch({executablePath: process.env.PLOTTER_PHASE22_CHROMIUM,args:["--no-sandbox"]});
  const out = process.env.PLOTTER_PHASE100_ARTIFACTS || "runs/phase10.0/browser";
  await fs.mkdir(out,{recursive:true});
  try {
    const page = await browser.newPage({viewport:{width:1460,height:1080}});
    const errors=[];
    page.on("pageerror",error=>errors.push(error.message));
    await page.goto(process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000");
    const ready=()=>page.waitForFunction(()=>document.querySelector("#status").textContent.includes("生成完了"));
    const field=name=>page.locator(`[data-setting="${name}"]`);
    async function render(action) {
      const [response]=await Promise.all([page.waitForResponse(r=>r.ok()&&r.url().endsWith("/result")),action()]);
      const result=await response.json();
      await ready();
      return result;
    }
    await ready();
    await page.locator("#text").fill("こんにちは。いつもありがとう。\n感謝しています。");
    const measured=await render(()=>page.locator("#glyph-engine").selectOption("phase100"));
    assert.ok(measured.document.glyphs.some(g=>g.source_study?.order==="observed"));
    assert.ok(measured.document.glyphs.some(g=>g.source_study?.fallback==="coverage-or-style"));
    await render(()=>field("phase100_variant").selectOption("1"));
    const neural=await render(()=>field("phase100_method").selectOption("neural"));
    assert.ok(neural.document.glyphs.some(g=>g.source_study?.order==="generated"));
    await page.screenshot({path:path.join(out,"studio.png")});
    await page.locator("#compare-engine").click();
    await page.locator("#engine-compare").waitFor({state:"visible"});
    assert.equal(await page.locator("#compare-grid img").count(),3);
    assert.match(await page.locator("#compare-grid").innerText(),/Phase 9\.0[\s\S]+実測[\s\S]+ニューラル/);
    await page.waitForFunction(()=>Array.from(document.querySelectorAll("#compare-grid img")).every(x=>x.complete&&x.naturalWidth));
    await page.screenshot({path:path.join(out,"compare.png")});
    assert.deepEqual(errors,[]);
    console.log("PASS Studio direct variants, learned output, marked fallback and three-way comparison");
  } finally {
    await browser.close();
  }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
