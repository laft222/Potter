const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function test(){
  const browser = await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page = await browser.newPage({viewport:{width:1380,height:1060},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true});
    const changed=()=>page.waitForResponse(r=>r.url().endsWith('/api/phase25/compose')&&
      r.request().postDataJSON().strength===1&&r.ok());
    const root=process.env.PLOTTER_PHASE25_URL||'http://127.0.0.1:8772/';
    await page.goto(root);
    const init=changed();
    await button('筆跡合成').click();
    await init;
    const preview=page.locator('#composition-new');
    await preview.locator('path').first().waitFor();
    assert(await preview.locator('path[stroke="#000000"]').count()>50);
    await page.getByLabel('字間と内部余白を表示').check();
    assert(await preview.locator('[data-guide=optical-gap]').count()>10);
    await page.getByText('筆記者と特徴ごとの比率',{exact:true}).click();
    const w=page.getByLabel('筆画形状 handwriting_011',{exact:true});
    const control=changed();
    await w.evaluate(el=>{el.value='.5';el.dispatchEvent(new Event('input',{bubbles:true}));});
    assert.equal((await control).request().postDataJSON().recipe.stroke.handwriting_011,.5);
    assert((await page.request.get(new URL('/phase25/source/handwriting_011',root).href)).ok());
    await page.screenshot({path:'runs/phase2.5/examples/studio.png',fullPage:true});
    await page.getByLabel('合成する文章').fill('御礼でA4。');
    const edit=changed();
    await page.getByLabel('書字方向').selectOption('vertical');
    assert.equal((await (await edit).json()).document.phase25.direction,'vertical');
    await page.waitForFunction(()=>document.querySelector('#composition-new metadata')?.textContent.includes('"direction":"vertical"'));
    for(const ext of ['SVG','JSON','PNG']){
      const down=page.waitForEvent('download');
      await button(ext).click();
      const f=await down;
      assert(f.suggestedFilename().endsWith(ext.toLowerCase()));
      if(ext==='JSON'){
        const doc=JSON.parse(await fs.readFile(await f.path(),'utf8'));
        assert.equal(doc.text,'御礼でA4。');
        assert(doc.phase25.trace_sources.A);
      }
    }
    const save=page.waitForEvent('download');
    await button('プリセットを保存').click();
    const saved=await save;
    const reload=changed();
    await page.getByLabel('プリセットを読み込む',{exact:true}).setInputFiles({
      name:saved.suggestedFilename(),mimeType:'application/json',
      buffer:await fs.readFile(await saved.path())
    });
    assert((await (await reload).json()).document.phase25.recipe.stroke.handwriting_011);
    assert.deepEqual(errors,[]);
    console.log('Composition, live weights, spacing overlay, both orientations, presets and SVG/JSON/PNG passed.');
  } finally {
    await browser.close();
  }
}

test().catch(error=>{console.error(error);process.exitCode=1;});
