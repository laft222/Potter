const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");

async function main() {
  const out = "runs/phase10.3/browser";
  await fs.mkdir(out, {recursive:true});
  const browser = await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM,args:["--no-sandbox"]});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    page.setDefaultTimeout(120000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const $ = id => page.locator("#"+id);
    const ready = () => page.waitForFunction(() => document.querySelector("#status").textContent.includes("生成完了"));
    const result = () => page.waitForResponse(r => r.ok() && r.url().endsWith("/result"));
    await page.goto(process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000");
    await ready();

    async function learn(pageId, text, append) {
      await $("writer-open").click();
      await $("writer-name").fill("筆記者の確認用");
      await $("writer-license").fill("JaWildText / Apache-2.0");
      await $("writer-transcript").fill(text);
      await $("writer-image").setInputFiles(`runs/phase10.3/crop-${pageId}/input-${pageId}.png`);
      await $("writer-target").selectOption(append ? "0" : "");
      const scan = result();
      await $("writer-ocr").click();
      assert.ok((await (await scan).json()).analysis.regions.length >= 3);
      const request = result();
      await $("writer-learn").click();
      const profile = (await (await request).json()).profile;
      await page.waitForFunction(count =>
        document.querySelector("#writer-list").textContent.includes(count+"原稿"), append ? 2 : 1);
      if (append) await page.screenshot({path:path.join(out,"manuscripts.png")});
      await $("writer-dialog").getByRole("button",{name:"閉じる",exact:true}).click();
      await ready();
      return profile;
    }

    const one = await learn("50", "超えると乱流になるという基準を、管径0.05m、流速2m/s、", false);
    const two = await learn("43", "均一濃度を形成し、濃度を調整する。", true);
    assert.equal(two.documents[0].image_sha256, one.source.image_sha256);
    assert.notEqual(two.documents[0].image_sha256, two.documents[1].image_sha256);
    assert.ok(two.samples.length > one.samples.length);
    await $("text").fill("窓辺でぱっと花が咲きました。\nあたたかいお便りをありがとうございます。");
    const choice = page.locator('[data-setting="legacy_objective"]');
    const rendered = result();
    await choice.selectOption("personal");
    const preview = await (await rendered).json();
    assert.ok(preview.document.glyphs.some(g => g.source_study?.objective === "personal"));
    await ready();
    await $("compare-engine").click();
    await $("engine-compare").waitFor({state:"visible"});
    assert.match(await $("compare-title").textContent(), /仕上げ/);
    assert.equal(await $("compare-grid").locator("img").count(),3);
    assert.match(await $("compare-grid").textContent(), /本人の筆跡を優先.*見栄えを優先/s);
    await page.waitForFunction(()=>[...document.querySelectorAll("#compare-grid img")].every(img=>img.complete&&img.naturalWidth));
    await page.screenshot({path:path.join(out,"modes.png")});
    await page.keyboard.press("Escape");
    await $("user-presets").locator("summary").click();
    await $("preset-name").fill("二原稿・本人優先");
    await $("save-preset").click();
    await page.reload();
    await ready();
    await $("user-presets").locator("summary").click();
    await $("saved-preset").selectOption("二原稿・本人優先");
    await $("apply-preset").click();
    await page.waitForFunction(()=>document.querySelector('[data-setting="legacy_objective"]').value==="personal");
    await $("writer-open").click();
    assert.match(await $("writer-list").textContent(), /2原稿/);
    assert.deepEqual(errors, []);
    console.log("PASS same-writer upload/append, preference comparison and preset reload");
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
