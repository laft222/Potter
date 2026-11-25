const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function check(){
  const browser=await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const p=await browser.newPage({viewport:{width:1380,height:1100},acceptDownloads:true});
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    const wait=()=>p.waitForResponse(r=>r.url().endsWith('/api/phase27/compare')&&r.ok(),{timeout:60000});
    const initial=wait();
    await p.goto(process.env.PLOTTER_PHASE27_URL||'http://127.0.0.1:8783/#stroke-study');
    assert.equal((await (await initial).json()).right.phase27.method,'auto');
    await p.locator('.exhibit-ab-grid svg').last().waitFor();
    assert(await p.locator('.exhibit details img').evaluate(img=>img.complete&&img.naturalWidth>0));
    const views=await p.locator('.exhibit-ab-grid svg').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('viewBox')));
    assert.equal(views[0],views[1]);
    for(const name of ['綺麗さ','自然さ','可読性','本人の筆跡への忠実度']){
      await p.getByLabel(name,{exact:true}).selectOption('tie');
    }
    await p.getByRole('button',{name:'評価を端末に保存'}).click();
    await p.getByText(/^保存しました。A/).waitFor();
    await p.screenshot({path:'runs/phase2.7/examples/web.png',fullPage:true});
    const selected=p.getByLabel('方式 1');
    await selected.selectOption('b');
    await p.getByRole('button',{name:'別の礼状'}).click();
    await p.getByLabel('比較する文章').fill('手紙をありがとう。');
    const changed=wait();
    await p.getByRole('button',{name:'A/Bで比べる'}).click();
    assert.equal((await (await changed).json()).left.phase27.method,'b');
    for(const [name,ext] of [['A SVG','svg'],['A JSON','json'],['A PNG','png'],['評価JSONを保存','json']]){
       const done=p.waitForEvent('download');
       await p.getByRole('button',{name,exact:true}).click();
       const file=await done;
       assert(file.suggestedFilename().endsWith('.'+ext));
       if(name==='評価JSONを保存'){
          const rows=JSON.parse(await fs.readFile(await file.path(),'utf8'));
          assert.equal(rows[0].prefs.fidelity,'tie');
       }
    }
    assert.deepEqual(errors,[]);
    console.log('Phase 2.7 original scan, shared viewport, A/B, local ratings, backend switch and SVG/JSON/PNG exports passed.');
  }finally{await browser.close();}
}
check().catch(e=>{console.error(e);process.exitCode=1;});
