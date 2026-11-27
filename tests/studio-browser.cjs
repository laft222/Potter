/* Run the actual Studio workflow in Chromium. PLOTTER_STUDIO_URL points to the private/local server. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const output = process.env.PLOTTER_STUDIO_ARTIFACTS || "runs/phase5.0/browser";
const pid = process.env.PLOTTER_PHASE22_CHROMIUM || process.env.CHROMIUM;
const byId = (page, id) => page.locator("#"+id);
const setting = (page, key) => page.locator(`[data-setting="${key}"]`);
const status = (page) => byId(page,"status");
const shots = {};

async function shot(page,name) {
  const target = path.join(output,name+".png");
  await page.screenshot({path:target,fullPage:true,animations:"disabled"});
  shots[name] = target;
}

async function result(page, action) {
  const wait = page.waitForResponse((r) => r.url().endsWith("/result") && r.ok(), {timeout:65_000});
  await action();
  const response = await wait;
  const data = await response.json();
  await page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent));
  return data;
}

async function type(page, text) {
  await byId(page,"text").fill(text);
  return result(page,()=>byId(page,"generate").click());
}

async function exportFile(page, kind, title) {
  const waiting = page.waitForEvent("download",{timeout:150_000});
  await page.locator(".export-menu summary").click();
  await page.locator(`.export-menu button[data-export="${kind}"]`).click();
  const file = await waiting;
  const location = path.join(output,title || file.suggestedFilename());
  await file.saveAs(location);
  return location;
}

function ready(page) {
  return page.waitForFunction(() => /生成完了/.test(document.getElementById("status").textContent), {timeout:35_000});
}

async function main() {
  await fs.mkdir(output,{recursive:true});
  const browser = await chromium.launch({executablePath:pid || undefined,args:["--no-sandbox","--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport:{width:1440,height:960}, acceptDownloads:true});
  const errors = [];
  page.on("pageerror",(e)=>errors.push(e.message));
  try {
    await page.goto(base);
    await ready(page);
    const current = await page.locator("#ink").evaluate((n) => n.complete && n.naturalWidth > 0);
    assert(current);
    await shot(page,"workspace");
    console.log("PASS initial workspace and Phase 3.12 + Phase 4.0 preview");

    const original = await type(page,"森の近くに住んでいます。\nまたお会いできることを楽しみにしています。\n本当にありがとうございました。");
    const gel = await result(page,()=>setting(page,"pen").selectOption("gel"));
    assert.equal(gel.track.motion_sha256,original.track.motion_sha256);
    assert(gel.cache.layout && gel.cache.motion && !gel.cache.film);
    assert.notEqual(gel.image,original.image);
    const pen = setting(page,"pressure");
    const pressed = await result(page,()=>pen.evaluate((n)=>{n.value="1.32"; n.dispatchEvent(new Event("change",{bubbles:true}));}));
    assert(pressed.cache.layout && !pressed.cache.motion);
    assert.equal(pressed.track.centerline_sha256,gel.track.centerline_sha256);
    assert.notEqual(pressed.track.motion_sha256,gel.track.motion_sha256);
    const neat = await result(page,()=>page.locator('[data-style="neat"]').click());
    assert.equal(neat.document.style,"neat");
    assert.notEqual(neat.track.centerline_sha256,pressed.track.centerline_sha256);
    console.log("PASS pen/pressure/style settings invalidate only their downstream stages");

    await byId(page,"motion-details").locator("summary").click();
    await byId(page,"speed").selectOption("2");
    await byId(page,"play").click();
    await page.waitForFunction(() => Number(document.getElementById("seek").value) > .12);
    await page.getByRole("button",{name:"一時停止"}).click();
    const seekTime = byId(page,"seek-time");
    await seekTime.fill("3.28");
    await seekTime.press("Enter");
    assert.equal(await seekTime.inputValue(),"3.28");
    assert.equal(await byId(page,"graphs").locator("svg").count(),3);
    assert.match(await byId(page,"cursor-status").innerText(),/XY .*mm/);
    await shot(page,"motion");
    await byId(page,"show-path").click();
    await byId(page,"show-order").check();
    assert(await byId(page,"page-svg").locator("text").count() > 0);
    assert(await byId(page,"page-svg").locator("polyline").count() > 0);
    console.log("PASS timed motion, pause, exact seek, graphs, flight, ordered centerlines");

    const issues = await type(page,"森の近くに住んでいます。\n明日は晴れ🙂 夜は森で待ち合わせます。\nまたお手紙を書きます。");
    assert(issues.warnings.some((v)=>v.code==="unsupported"));
    await shot(page,"quality");
    const unsupported = byId(page,"warnings").locator('[data-issue="unsupported"]');
    await unsupported.click();
    assert.equal(await byId(page,"edit-char").innerText(),"🙂");
    await byId(page,"add-stroke").click();
    const repaired = await result(page,()=>byId(page,"apply-edit").click());
    assert(!repaired.warnings.some((v)=>v.code==="unsupported"));
    assert.equal(repaired.document.glyphs.find((g)=>g.character==="🙂").source,"edited");
    const unsupportedAgain = await result(page,()=>byId(page,"undo-applied").click());
    assert.equal(unsupportedAgain.track.motion_sha256,issues.track.motion_sha256);
    assert(unsupportedAgain.warnings.some((v)=>v.code==="unsupported"));
    await page.getByRole("button",{name:/森（1文字目）/}).click();
    const board = byId(page,"edit-board");
    const draft = () => board.locator('[data-stroke="0"]').getAttribute("d");
    const before = await draft();
    const point = board.locator('[data-point="0-1"]');
    const rect = await point.boundingBox();
    assert(rect);
    await page.mouse.move(rect.x+rect.width/2,rect.y+rect.height/2);
    await page.mouse.down();
    await page.mouse.move(rect.x+rect.width/2+11,rect.y+rect.height/2-8,{steps:4});
    await page.mouse.up();
    assert.notEqual(await draft(),before);
    await byId(page,"undo-edit").click();
    assert.equal(await draft(),before);
    await byId(page,"redo-edit").click();
    assert.notEqual(await draft(),before);
    await byId(page,"reverse-stroke").click();
    await byId(page,"down-stroke").click();
    await byId(page,"up-stroke").click();
    const existing = await board.locator("path[data-stroke]").count();
    await byId(page,"add-stroke").click();
    assert.equal(await board.locator("path[data-stroke]").count(),existing+1);
    await byId(page,"remove-stroke").click();
    assert.equal(await board.locator("path[data-stroke]").count(),existing);
    await byId(page,"edit-stroke").selectOption("0");
    await byId(page,"join-stroke").click();
    assert.equal(await board.locator("path[data-stroke]").count(),existing-1);
    await byId(page,"undo-edit").click();
    await byId(page,"editor-main").locator("details summary").click();
    await byId(page,"edit-component").selectOption("0");
    await byId(page,"part-x").fill("2");
    await byId(page,"part-a").fill("6");
    await byId(page,"transform-part").click();
    await shot(page,"editor");
    const applied = await result(page,()=>byId(page,"apply-edit").click());
    assert.equal(applied.document.glyphs[0].source,"edited");
    assert.notEqual(applied.track.centerline_sha256,issues.track.centerline_sha256);
    assert(await byId(page,"redo-applied").isDisabled());
    const restored = await result(page,()=>byId(page,"undo-applied").click());
    assert.equal(restored.track.motion_sha256,issues.track.motion_sha256);
    assert.equal(await draft(),before);
    const reapplied = await result(page,()=>byId(page,"redo-applied").click());
    assert.equal(reapplied.track.motion_sha256,applied.track.motion_sha256);
    assert.notEqual(await draft(),before);
    const registered = await result(page,()=>byId(page,"save-glyph").click());
    await byId(page,"edit-alt").selectOption("reference");
    await byId(page,"edit-scope").selectOption("all");
    const alternate = await result(page,()=>byId(page,"apply-alt").click());
    assert.deepEqual(alternate.document.glyphs.filter((g)=>g.character==="森").map((g)=>g.alt),["reference","reference"]);
    assert.equal(alternate.warnings.filter((v)=>v.code==="alternative" && v.character==="森").length,2);
    const beforeAlternate = await result(page,()=>byId(page,"undo-applied").click());
    assert.equal(beforeAlternate.track.motion_sha256,registered.track.motion_sha256);
    await shot(page,"history");
    const reappliedAlternate = await result(page,()=>byId(page,"redo-applied").click());
    assert.equal(reappliedAlternate.track.motion_sha256,alternate.track.motion_sha256);
    await byId(page,"library").locator("summary").click();
    const removed = await result(page,()=>page.getByRole("button",{name:"ライブラリから「森」を削除"}).click());
    assert(!removed.warnings.some((v)=>v.code==="alternative" && v.character==="森"));
    const restoredLibrary = await result(page,()=>byId(page,"undo-applied").click());
    assert.equal(restoredLibrary.track.motion_sha256,alternate.track.motion_sha256);
    await byId(page,"library").locator("summary").click();
    await byId(page,"show-ink").click();
    console.log("PASS quality repair, draft and applied undo/redo, Bézier and stroke editing, all occurrences, alternate and library recovery");

    let ocr = "unavailable";
    if (await byId(page,"ocr").isEnabled()) {
      await byId(page,"ocr-panel").locator("summary").click();
      await byId(page,"ocr").click();
      await byId(page,"ocr-output").waitFor({state:"visible",timeout:60_000});
      assert.match(await byId(page,"ocr-status").innerText(),/文字誤り率/);
      ocr = "checked";
    }

    await page.locator('[data-tab="paper-settings"]').click();
    await result(page,()=>setting(page,"direction").selectOption("vertical"));
    await result(page,()=>setting(page,"paper").selectOption("letter"));
    await result(page,()=>setting(page,"ruling").selectOption("grid"));
    await result(page,()=>byId(page,"background").setInputFiles({
      name:"paper.png",mimeType:"image/png",
      buffer:Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aF1sAAAAASUVORK5CYII=","base64"),
    }));
    await result(page,()=>byId(page,"clear-background").click());
    await shot(page,"vertical");
    const paths = {};
    for (const name of ["project","png","svg","pdf","glyph","motion","film"]) paths[name] = await exportFile(page,name);
    const stored = JSON.parse(await fs.readFile(paths.project,"utf8"));
    const motion = JSON.parse(await fs.readFile(paths.motion,"utf8"));
    const film = JSON.parse(await fs.readFile(paths.film,"utf8"));
    assert.equal(stored.settings.direction,"vertical");
    assert.equal(stored.settings.pressure,1.32);
    assert(stored.library["森"]);
    assert.equal(motion.motion_sha256,film.source_motion_sha256);
    assert.match(await fs.readFile(paths.svg,"utf8"),/width="180mm" height="250mm"/);
    assert((await fs.readFile(paths.pdf)).subarray(0,8).equals(Buffer.from("%PDF-1.4")));
    assert.equal((await fs.readFile(paths.png))[0],137);
    assert(JSON.parse(await fs.readFile(paths.glyph,"utf8")).pen_sequences.length > 0);
    await page.locator(".export-menu summary").click();
    await shot(page,"exports");
    await byId(page,"text").click();
    await page.locator("#project-menu summary").click();
    await result(page,()=>byId(page,"new-project").click());
    assert.equal(await byId(page,"text").inputValue(),"");
    const reopened = await result(page,()=>byId(page,"project-file").setInputFiles(paths.project));
    assert.equal(reopened.track.motion_sha256,motion.motion_sha256);
    assert.equal(await byId(page,"text").inputValue(),stored.text);
    assert(await byId(page,"undo-applied").isDisabled());
    console.log(`PASS project roundtrip, PNG/SVG/PDF/3×JSON downloads and auxiliary OCR (${ocr})`);

    await result(page,()=>setting(page,"paper").selectOption("postcard"));
    await byId(page,"text").fill("雨の日は、手紙をゆっくり書きます。\n".repeat(27));
    const posted = page.waitForResponse((r)=>r.url().endsWith("/api/jobs") && r.status()===202);
    await byId(page,"generate").click();
    await posted;
    await byId(page,"cancel").click();
    assert.match(await status(page).innerText(),/中止/);
    const long = await result(page,()=>byId(page,"generate").click());
    assert(long.count > 4);
    const second = await result(page,()=>byId(page,"next").click());
    assert.equal(second.page,1);
    const allPages = await exportFile(page,"pdf","multi-page.pdf");
    const pdf = await fs.readFile(allPages);
    assert(pdf.toString("latin1").includes(`/Count ${long.count} /Kids`));
    console.log(`PASS cancelled a long job, generated ${long.count} pages and exported all PDF pages`);

    const request = await page.request.post(base+"/api/jobs",{data:{project:{settings:{size:999},text:"あ"}}});
    assert.equal(request.status(),202);
    const invalidId = (await request.json()).id;
    let invalid;
    for (let i=0; i<10; i++) {
      invalid=await (await page.request.get(base+"/api/jobs/"+invalidId)).json();
      if (invalid.state==="error") break;
      await new Promise((resolve)=>setTimeout(resolve,100));
    }
    assert.equal(invalid.state,"error");
    assert.match(invalid.error,/size/);
    assert.deepEqual(errors,[]);

    const mobile = await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,deviceScaleFactor:1});
    await mobile.goto(base);
    await ready(mobile);
    assert(await mobile.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth));
    await shot(mobile,"mobile");
    console.log("PASS invalid input and responsive mobile layout");
    await fs.writeFile(path.join(output,"summary.json"),JSON.stringify({checks:7,ocr,pages:long.count,shots,downloads:Object.keys(paths),errors},null,2)+"\n");
  } finally {
    await browser.close();
  }
}
main().catch((error)=>{console.error(error);process.exitCode=1;});
