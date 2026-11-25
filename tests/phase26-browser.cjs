const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main(){
  const browser=await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1180},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const url=process.env.PLOTTER_PHASE26_URL||'http://127.0.0.1:8780/';
    const button=name=>page.getByRole('button',{name,exact:true});
    const response=kind=>page.waitForResponse(r=>r.url().endsWith('/api/phase26/'+kind)&&r.ok());
    const act=async(kind,name)=>{
      const wait=response(kind);
      await button(name).click();
      return (await wait).json();
    };
    await page.goto(url);
    const initial=await act('generate','筆跡展示');
    assert(initial.document.phase26.geometry.repaired_strokes>0);
    await page.getByText('学習元の原稿と学習済み文字',{exact:true}).click();
    await page.getByText(/未学習文字.*先/).first().waitFor();
    assert((await page.request.get(new URL('/phase26/source/handwriting_006',url).href)).ok());
    await page.locator('.exhibit-source img').first().waitFor();
    await page.screenshot({path:'runs/phase2.6/examples/web.png',fullPage:true});
    await page.getByLabel('展示する文章').fill('感謝でA4。');
    await page.getByLabel('書字方向').selectOption('vertical');
    await page.getByLabel('筆跡プリセット').selectOption('daily');
    await page.getByRole('button',{name:'構造',exact:true}).click();
    await page.locator('.exhibit [data-role=structure]').first().waitFor();
    const comparison=await act('compare','A/Bで比べる');
    assert.equal(comparison.refined.phase26.direction,'vertical');
    assert.equal(comparison.legacy.text,comparison.refined.text);
    await page.locator('.exhibit-ab-grid svg').last().waitFor();
    assert.deepEqual(await page.locator('.exhibit-ab-grid svg').evaluateAll(t=>t.map(e=>e.getAttribute('viewBox'))),
      Array(2).fill(await page.locator('.exhibit-ab-grid svg').first().getAttribute('viewBox')));
    await page.screenshot({path:'runs/phase2.6/examples/web-ab.png',fullPage:true});
    for(const k of ['綺麗さ','自然さ','可読性','筆跡の統一感'])await page.getByLabel(k,{exact:true}).selectOption('tie');
    await button('評価を端末に保存').click();
    await page.getByText(/保存しました。Aは/).waitFor();
    const download=page.waitForEvent('download');
    await button('評価JSONを保存').click();
    const ratings=JSON.parse(await fs.readFile(await (await download).path(),'utf8'));
    assert.equal(ratings[0].votes.naturalness,'tie');
    assert.equal(ratings[0].request.text,'感謝でA4。');
    await page.getByText('筆跡特徴を組み合わせる',{exact:true}).click();
    await page.getByLabel('合成を使う').check();
    await page.getByLabel('筆記者 A').selectOption('handwriting_014');
    const repeated=await act('generate','先頭の文字を24回');
    assert.equal(repeated.document.glyphs.length,24);
    assert(repeated.document.glyphs.every(g=>g.character==='感'));
    await page.getByLabel('展示する文章').fill('感謝。');
    await act('generate','筆画を生成');
    await page.getByRole('button',{name:'純粋な線',exact:true}).click();
    const motion=await act('motion','再生');
    assert(motion.motion.gesture.stats.seconds>0);
    await button('一時停止').click();
    await button('完成見本').click();
    await page.locator('[data-track=ink]').first().waitFor();
    await page.screenshot({path:'runs/phase2.6/examples/web-finished.png',fullPage:true});
    for(const ext of ['SVG','JSON','PNG']){
      const saved=page.waitForEvent('download');
      await button(ext+'保存').click();
      assert((await saved).suggestedFilename().endsWith('.'+ext.toLowerCase()));
    }
    const mobile=await browser.newPage({viewport:{width:390,height:844}});
    await mobile.goto(new URL('#exhibit',url).href);
    await mobile.locator('.exhibit .stage path').first().waitFor();
    assert(await mobile.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth + 1));
    await mobile.close();
    assert.deepEqual(errors,[]);
    console.log('Phase 2.6 source previews, seeded A/B, local ratings, mixing, repeat, animated motion, finished view and file exports passed.');
  } finally {
    await browser.close();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1;});
