const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function check(){
  const browser=await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const p=await browser.newPage({viewport:{width:1360,height:1080},acceptDownloads:true});
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    const wait=path=>p.waitForResponse(r=>r.url().endsWith('/api/phase28/'+path)&&r.ok(),{timeout:60000});
    const inspecting=wait('inspect');
    const original=wait('source');
    await p.goto(process.env.PLOTTER_PHASE28_URL||'http://127.0.0.1:8785/#kanji-parts');
    const data=await (await inspecting).json();
    assert.equal(data.document.phase28.method,'d');
    const nested=data.nodes.find(n=>n.element==='身');
    assert.equal(data.nodes[nested.parent].element,'射');
    assert((await (await original).json()).image.startsWith('data:image/png;base64,'));
    const options=p.getByLabel('構成要素・筆画');
    await options.selectOption(String(nested.id));
    await p.locator('[data-parts-overlay] rect').waitFor();
    assert.equal(await p.locator('[data-parts-overlay] path').count(),nested.stroke_indexes.length);
    await options.selectOption(String(data.nodes.find(n=>n.provenance.sample).id));
    await p.locator('.phase28-crop img').waitFor();
    await p.screenshot({path:'runs/phase2.8/examples/web.png',fullPage:true});
    await p.getByLabel('生成方式').selectOption('e');
    const changed=wait('inspect');
    await p.getByRole('button',{name:'漢字を比較'}).click();
    assert.equal((await (await changed).json()).document.phase28.method,'e');
    await p.getByLabel('文章',{exact:true}).fill('謝意をお伝えします。');
    await p.getByLabel('書字方向').selectOption('vertical');
    const rendered=wait('generate');
    await p.getByRole('button',{name:'文章を生成'}).click();
    const doc=(await (await rendered).json()).document;
    assert.equal(doc.coordinate_system.writing_direction,'vertical');
    assert(doc.glyphs.some(g=>g.phase28)&&doc.glyphs.some(g=>g.phase27));
    for(const [name,ext] of [['SVG','svg'],['JSON','json'],['PNG','png']]){
      const done=p.waitForEvent('download');
      await p.getByRole('button',{name,exact:true}).click();
      const file=await done;
      assert(file.suggestedFilename().endsWith('.'+ext));
      if(name==='JSON'){
        const saved=JSON.parse(await fs.readFile(await file.path(),'utf8'));
        assert.equal(saved.phase28.model_sha256,doc.phase28.model_sha256);
      }
    }
    assert.deepEqual(errors,[]);
    console.log('Phase 2.8 tree, sample crop, highlighting, GNN switch, mixed vertical text, SVG/JSON/PNG verified.');
  } finally {
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
