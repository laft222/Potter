const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function check(){
  const browser=await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page=await browser.newPage({viewport:{width:1400,height:1050},acceptDownloads:true,locale:'ja-JP'});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const wait=path=>page.waitForResponse(r=>r.url().endsWith('/api/'+path)&&r.ok(),{timeout:120000});
    const url=process.env.PLOTTER_PHASE29_URL||'http://127.0.0.1:8789';
    const inspecting=wait('phase29/inspect');
    const source=wait('phase29/source');
    await page.goto(url+'/#component-style');
    const data=await (await inspecting).json();
    assert.equal(data.document.phase29.method,'e');
    assert.equal(data.nodes.find(n=>n.element==='身').depth,2);
    assert((await (await source).json()).image.startsWith('data:image/png;base64,'));
    await page.getByLabel('筆記者',{exact:true}).selectOption('jawild_8');
    await page.getByLabel('生成方式').selectOption('f');
    await page.getByLabel('基準座標への依存').selectOption('0.67');
    await page.getByLabel('部品形状の学習方式').selectOption('cluster');
    const settings=wait('phase29/inspect');
    await page.getByRole('button',{name:'漢字を比較'}).click();
    const tuned=await (await settings).json();
    assert.equal(tuned.document.phase29.anchor,.67);
    assert.equal(tuned.document.phase29.policy,'cluster');
    await page.locator('[data-parts-overlay] rect').waitFor();
    await page.getByLabel('文章',{exact:true}).fill('謝意をお伝えします。');
    await page.getByLabel('書字方向').selectOption('vertical');
    const generating=wait('phase29/generate');
    await page.getByRole('button',{name:'文章を生成'}).click();
    const doc=(await (await generating).json()).document;
    assert.equal(doc.phase29.method,'f');
    assert.equal(doc.coordinate_system.writing_direction,'vertical');
    assert(doc.glyphs.some(g=>g.phase27));
    for(const [name,extension] of [['SVG','svg'],['JSON','json'],['PNG','png']]){
      const saved=page.waitForEvent('download');
      await page.getByRole('button',{name,exact:true}).click();
      const file=await saved;
      assert(file.suggestedFilename().endsWith('.'+extension));
      if(name==='JSON'){
        const payload=JSON.parse(await fs.readFile(await file.path(),'utf8'));
        assert.equal(payload.phase29.model_sha256,doc.phase29.model_sha256);
      }
    }
    await page.screenshot({path:'runs/phase2.9/examples/web.png',fullPage:true});
    const previous=wait('phase28/inspect');
    await page.getByRole('button',{name:'漢字の部品',exact:true}).click();
    assert.equal((await (await previous).json()).document.phase28.method,'d');
    assert.deepEqual(errors,[]);
    console.log('Phase 2.9 inspected projected component geometry and sample images, switched backend, exported all formats and retained Phase 2.8.');
  } finally {
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
