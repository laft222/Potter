/* Playwright integration for the file-only A1 mini mode in Plotter Studio. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright");

const base = process.env.PLOTTER_STUDIO_URL || "http://127.0.0.1:3000";
const output = process.env.PLOTTER_PHASE60_ARTIFACTS || "runs/phase6.0/browser";
const executablePath = process.env.CHROMIUM || process.env.PLOTTER_PHASE22_CHROMIUM;

async function scenario() {
  await fs.mkdir(output,{recursive:true});
  const browser = await chromium.launch({executablePath,args:["--no-sandbox","--disable-dev-shm-usage"]});
  const page = await browser.newPage({viewport:{width:1440,height:1060},acceptDownloads:true});
  const browserErrors = [];
  page.on("pageerror",(e)=>browserErrors.push(e.message));
  const id = (x)=>page.locator("#"+x);
  const fit = (x)=>id("plotter-"+x);
  const ready = ()=>page.waitForFunction(()=>/生成完了/.test(document.getElementById("status").textContent));
  const capture = (name)=>page.screenshot({path:path.join(output,name+".png")});
  async function result(action) {
    const waiting=page.waitForResponse((r)=>r.ok()&&r.url().endsWith("/result"),{timeout:65_000});
    await action();
    return (await waiting).json();
  }
  async function plan() {
    const batch=await result(()=>fit("generate").click());
    await page.locator("#plotter-status").filter({hasText:"ページを検査"}).waitFor();
    return batch;
  }
  async function download(which) {
    const next=page.waitForEvent("download");
    await fit(which).click();
    const value=await next;
    const target=path.join(output,value.suggestedFilename());
    await value.saveAs(target);
    return target;
  }
  try {
    await page.goto(base);
    await ready();
    await fit("open").click();
    assert(await fit("panel").isVisible());
    const first=await plan();
    const job=first.jobs[0], check=job.verification;
    assert(check.simulation_ok && !check.release_allowed);
    assert(check.warnings.some(r=>r.code==="paper-overhang"));
    assert(job.max_xy_error_mm<=.036);
    assert(job.stats.seconds>0 && job.ideal_seconds>0);
    assert(Number.isFinite(job.stats.peak_z_mm_s));
    await fit("play").click();
    await page.waitForFunction(()=>document.querySelector("#plotter-time").valueAsNumber>1);
    await fit("play").click();
    assert.match(await fit("cursor").innerText(),/XYZ \d/);
    await fit("metric").selectOption("pressure");
    assert(await fit("chart").locator("polyline").count()===2);
    await capture("studio-plotter");
    const gcode=await download("download");
    const code=await fs.readFile(gcode,"ascii");
    assert(code.includes("SIMULATION ONLY"));
    assert(code.trim().split(/\r?\n/).every(line=>line.startsWith(";")));
    const listing=JSON.parse(await fs.readFile(await download("manifest"),"utf8"));
    assert(listing.simulation_only);
    assert.equal(listing.pages[0].sha256,job.gcode_sha256);
    console.log("PASS Studio document → inert G-code → independent validation → XYZ replay and downloads");

    await fit("machine-settings").locator("summary").click();
    const origin=fit("param-paper_origin_mm-0");
    await origin.fill("165");
    await origin.press("Tab");
    assert(await fit("download").isDisabled());
    const bad=await plan();
    assert(!bad.jobs[0].gcode);
    assert(bad.jobs[0].verification.errors.some(e=>["range","writing-range","contact"].includes(e.code)));
    assert(await fit("download").isDisabled());
    await fit("machine-settings").locator("summary").click();
    await fit("summary").scrollIntoViewIfNeeded();
    await capture("studio-blocked");
    console.log("PASS invalid paper placement blocks G-code export and retains validation details");

    await fit("machine-settings").locator("summary").click();
    await origin.fill("12");
    await origin.press("Tab");
    await fit("machine-settings").locator("summary").click();
    await fit("pattern").selectOption("pressure");
    const patterned=await plan();
    assert.equal(patterned.jobs[0].filename,"pressure.simulation.gcode");
    assert(patterned.jobs[0].verification.simulation_ok);
    assert.equal(patterned.jobs[0].contacts,5);
    await fit("metric").selectOption("pressure");
    await capture("studio-calibration");
    await fit("calibration").locator("summary").click();
    const profileFile=await download("save");
    const saved=JSON.parse(await fs.readFile(profileFile,"utf8"));
    assert.equal(saved.schema,"potter-a1-profile/1");
    assert.deepEqual(saved.surface_points,[]);
    await fit("profile-file").setInputFiles(profileFile);
    await page.locator("#plotter-status").filter({hasText:"読み込みました"}).waitFor();
    console.log("PASS pressure comparison pattern and validated calibration profile save/load");

    await fit("close").click();
    await page.locator('[data-tab="paper-settings"]').click();
    await result(()=>page.locator('[data-setting="paper"]').selectOption("postcard"));
    await ready();
    await id("text").fill("明日は雨です。\n".repeat(15).trim());
    const preview=await result(()=>id("generate").click());
    await ready();
    assert(preview.count>1);
    await fit("open").click();
    await fit("pattern").selectOption("");
    await fit("scope").selectOption("all");
    const batch=await plan();
    assert.equal(batch.jobs.length,preview.count);
    assert(batch.jobs.every(row=>row.gcode && row.verification.simulation_ok));
    assert(batch.jobs[0].verification.timeline.length>0);
    assert.equal(batch.jobs[1].verification.timeline.length,0);
    await fit("job").selectOption("2");
    assert(await fit("play").isDisabled());
    assert(await fit("download").isEnabled());
    const denied=await page.request.post(base+"/api/jobs",{data:{operation:"plotter",project:{plotter:{profile:saved,target:"machine"}}}});
    const deniedID=(await denied.json()).id;
    await page.waitForFunction(async (id)=>{
      const job=await (await fetch("/api/jobs/"+id)).json();
      return job.state==="error" && job.error.includes("ロック");
    },deniedID);
    const blockedDownload=await page.request.get(base+"/api/jobs/"+deniedID+"/result");
    assert.equal(blockedDownload.status(),404);
    assert.deepEqual(browserErrors,[]);
    console.log("PASS multiple page files, current-page replay and machine-mode API denial");
    await fs.writeFile(path.join(output,"summary.json"),JSON.stringify({checks:4,pages:batch.jobs.length,browserErrors,defaultMotion:{seconds:job.stats.seconds,ideal:job.ideal_seconds,maxXY:job.max_xy_error_mm}},null,2)+"\n");
  } finally { await browser.close(); }
}
scenario().catch((error)=>{console.error(error);process.exitCode=1;});
