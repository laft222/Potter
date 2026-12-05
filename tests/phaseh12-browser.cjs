const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

async function main() {
  const browser = await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM,args:["--no-sandbox"]});
  const output = "runs/phaseH1.2/browser";
  await fs.mkdir(output,{recursive:true});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1024},acceptDownloads:true});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const id = name => page.locator("#hw-" + name);
    async function click(button, expected) {
      await button.click();
      await page.waitForFunction(text => document.querySelector("#hw-result").textContent.includes(text), expected);
    }
    await page.goto(process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3059");
    await page.locator("#hardware-open").click();
    await page.waitForFunction(() => document.querySelector("#hw-device").textContent.includes("原点未確立"));
    assert.equal(await id("serial").isVisible(),false);
    await id("cold").check();
    await click(page.locator('[data-hw="fixture"]'), "完了しました");
    await id("view").locator("image").waitFor({state:"visible"});
    await page.locator("#hardware-dialog summary").first().click();
    await click(id("fit"), "完了しました");
    await id("validation").getByText(/独立点最大誤差/).waitFor();
    const download = page.waitForEvent("download");
    await id("save-calibration").click();
    await (await download).saveAs(output + "/profile.json");
    const profile = JSON.parse(await fs.readFile(output + "/profile.json","utf8"));
    assert.ok(profile.holdout_max_mm < 1e-7);
    await click(page.locator('[data-hw="home"]'), "simulated");
    await click(id("capture"), "座標確認・撮影・認識");
    assert.match(await id("paper").textContent(),/104\.91 mm × 高さ 71\.87 mm/);
    assert.equal(await id("view").locator("polygon").count(),1);
    assert.ok(await id("view").locator("polyline").count() > 4);
    await page.locator("#hardware-dialog summary").first().click();
    await page.screenshot({path:output+"/studio-capture.png"});
    await click(id("gcode-run"), "simulated");
    await click(page.locator('[data-hw="frame"]'), "完了しました");
    await click(id("recognize"), "完了しました");
    assert.match(await id("paper").textContent(),/校正と一致しません/);
    await click(page.locator('[data-hw="stop"]'), "rehome required");
    await id("close").click();
    await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("生成完了"));
    assert.deepEqual(errors,[]);
    console.log("H1.2 browser verification passed");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
