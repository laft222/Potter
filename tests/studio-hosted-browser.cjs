/* Verify the public Studio flow using a fresh, signed-out browser. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3001";
const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;

async function check() {
  const browser = await chromium.launch({executablePath,args:["--no-sandbox","--disable-dev-shm-usage"]});
  try {
    const page = await browser.newPage({viewport:{width:1300,height:950},acceptDownloads:true});
    const errors = [];
    page.on("pageerror",error=>errors.push(error.message));
    const at = (id)=>page.locator("#"+id);
    const wait = (text)=>at("status").filter({hasText:text}).waitFor({timeout:60_000});
    const info = await page.request.get(new URL("/api/info",base).href);
    assert.equal(info.status(),200);
    assert.equal((await info.json()).execution,"stream");
    await page.goto(base);
    await wait("生成完了");
    const first = await at("ink").getAttribute("src");
    assert(first.startsWith("data:image/png"));

    await at("text").fill("こんにちは。\nまた会いましょう。");
    await at("generate").click();
    await wait("生成完了");
    assert.notEqual(await at("ink").getAttribute("src"),first);
    console.log("PASS signed-out Studio and request-scoped document rendering");

    await page.locator(".export-menu summary").click();
    const saving = page.waitForEvent("download");
    await page.locator('.export-menu button[data-export="project"]').click();
    const saved = await saving;
    const contents = JSON.parse(await fs.readFile(await saved.path(),"utf8"));
    assert.equal(contents.text,"こんにちは。\nまた会いましょう。");
    await at("project-file").setInputFiles({name:"studio.json",mimeType:"application/json",buffer:Buffer.from(JSON.stringify(contents))});
    await wait("生成完了");
    await page.locator(".export-menu summary").click();
    const pdfTask = page.waitForEvent("download");
    await page.locator('.export-menu button[data-export="pdf"]').click();
    const pdf = await pdfTask;
    assert.match(await fs.readFile(await pdf.path(),"latin1"),/^%PDF-/);
    console.log("PASS project save/reopen and streamed PDF download");

    await at("plotter-open").click();
    await at("plotter-pattern").selectOption("circle");
    await at("plotter-generate").click();
    await at("plotter-summary").filter({hasText:"通過"}).waitFor({timeout:60_000});
    const download = page.waitForEvent("download");
    await at("plotter-download").click();
    const file = await download;
    const code = await fs.readFile(await file.path(),"ascii");
    assert.match(code,/SIMULATION ONLY/);
    assert(code.trim().split(/\r?\n/).every(line=>line.startsWith(";")));
    await at("plotter-close").click();
    console.log("PASS independent verification and inert G-code download");

    await at("text").fill("明日もゆっくり手紙を書きます。\n".repeat(65));
    const started = page.waitForRequest(request=>request.url().endsWith("/api/run"));
    await at("generate").click();
    await started;
    await at("cancel").click();
    await wait("中止しました");
    await at("text").fill("再開します。");
    await at("generate").click();
    await wait("生成完了");
    assert.deepEqual(errors,[]);
    console.log("PASS client abort and subsequent generation");
  } finally {
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
