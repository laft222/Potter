const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const path = require("node:path");
const fs = require("node:fs/promises");

async function run() {
  const browser = await chromium.launch({
    executablePath: process.env.PLOTTER_PHASE22_CHROMIUM, args: ["--no-sandbox"],
  });
  const out = process.env.PLOTTER_PHASE101_ARTIFACTS || "runs/phase10.1/browser";
  await fs.mkdir(out, {recursive: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1020}, acceptDownloads: true});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000");
    const ready = () => page.locator("#status").getByText("生成完了", {exact: false}).waitFor();
    await ready();
    const input = page.locator("#project-file");
    const source = process.env.PLOTTER_PHASE101_RESEARCH || "runs/phase2.9/generated/demo.json";
    const original = JSON.parse(await fs.readFile(source, "utf8"));
    const [preview] = await Promise.all([
      page.waitForResponse(r => r.ok() && r.url().endsWith("/result")),
      input.setInputFiles(source),
    ]);
    const imported = await preview.json();
    assert.equal(await page.locator("#text").inputValue(), original.text);
    assert.equal(imported.document.glyphs.length, original.glyphs.length);
    assert.ok(imported.document.glyphs.every(glyph => glyph.source === "edited"));
    const controls = page.locator("#compare-import");
    const modal = page.locator("#engine-compare");
    const comparison = async (trigger, title, filename) => {
      await trigger.click();
      await modal.waitFor({state: "visible"});
      assert.match(await modal.innerText(), title);
      const images = modal.locator("img");
      assert.equal(await images.count(), 2);
      await page.waitForFunction(() => [...document.querySelectorAll("#compare-grid img")].every(img => img.complete && img.naturalWidth));
      assert.notEqual(await images.nth(0).getAttribute("src"), await images.nth(1).getAttribute("src"));
      await page.screenshot({path: path.join(out, filename)});
      await page.keyboard.press("Escape");
    };
    await comparison(controls, /読み込んだ字形[\s\S]+現在のエンジンで生成/, "research-compare.png");

    await page.locator("#user-presets summary").click();
    await page.locator("#preset-name").fill("原稿確認");
    await page.locator("#save-preset").click();
    const setting = page.locator('[data-setting="draw_speed"]');
    const savedSpeed = await setting.inputValue();
    await setting.focus();
    await setting.press("End");
    await ready();
    await comparison(page.locator("#compare-preset"), /現在の設定[\s\S]+原稿確認/, "preset-compare.png");
    await page.locator("#apply-preset").click();
    await page.waitForFunction(speed => document.querySelector('[data-setting="draw_speed"]').value === speed, savedSpeed);
    await ready();
    assert.equal(await page.locator("#text").inputValue(), original.text);

    await page.reload();
    await ready();
    await page.locator("#user-presets summary").click();
    await page.locator("#saved-preset").selectOption("原稿確認");
    assert.ok(await page.locator("#compare-preset").isEnabled());
    await page.locator("#delete-preset").click();
    assert.ok(await page.locator("#compare-preset").isDisabled());
    assert.deepEqual(errors, []);
    const summary = {
      imported_glyphs: imported.document.glyphs.length,
      largest_glyph_segments: Math.max(...original.glyphs.map(glyph =>
        glyph.strokes.reduce((count, stroke) => count + stroke.curve_parameters.segments.length, 0))),
      comparisons: ["imported glyphs / current engine", "current / saved preset"],
      checks: ["original text retained", "preset applied", "preset survived reload", "preset deleted"],
      page_errors: errors,
    };
    await fs.writeFile(path.join(out, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
    console.log("PASS Research Lab artifact, same-page comparisons, preset apply/reload/delete");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
