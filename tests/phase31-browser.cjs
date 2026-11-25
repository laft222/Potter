const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function main() {
  const url = process.env.PLOTTER_PHASE31_URL || 'http://127.0.0.1:8765';
  const sample = '61-46';
  const browser = await chromium.launch({executablePath: process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1040},acceptDownloads:true,locale:'ja-JP'});
    const errors=[];
    page.on('pageerror', error=>errors.push(error.message));
    await page.goto(url + '/#stroke-audit');
    await page.getByRole('heading',{name:'ストローク抽出監査',exact:true}).waitFor();
    const caseArea=page.locator('#phase31-case');
    await page.getByLabel('筆記者',{exact:true}).selectOption('jawild_8');
    await page.getByLabel('原稿',{exact:true}).selectOption('61');
    await page.getByLabel('文字',{exact:true}).selectOption('子');
    await page.getByLabel('監査する文字領域',{exact:true}).selectOption(sample);
    await caseArea.getByRole('heading',{name:/jawild\/61\/46/}).waitFor();
    await caseArea.getByText('原稿・ページ補正・OCR配置',{exact:true}).click();
    await caseArea.getByText('工程・方式別の誤差',{exact:true}).click();
    await caseArea.getByRole('columnheader',{name:'原稿インクIoU'}).first().waitFor();
    await caseArea.getByRole('checkbox',{name:'Bézier制御点'}).check();
    const zoom=caseArea.getByRole('slider',{name:'拡大倍率'});
    await zoom.focus();
    await zoom.press('ArrowRight');
    assert(Number(await zoom.inputValue())>1);
    assert.equal((await page.request.get(url+'/phase31/tables/strokes.csv')).status(),200);
    const pngDownload=page.waitForEvent('download');
    await caseArea.getByText('比較画像 PNG',{exact:true}).click();
    assert.match((await pngDownload).suggestedFilename(),/61-46-stages\.png$/);
    const jsonDownload=page.waitForEvent('download');
    await caseArea.getByRole('button',{name:'座標 JSON',exact:true}).click();
    assert.match((await jsonDownload).suggestedFilename(),/coordinates\.json$/);
    const screen=process.env.PLOTTER_PHASE31_SCREENSHOT;
    if(screen)await page.screenshot({path:screen,fullPage:true});
    const original=await (await page.request.get(url+'/phase31/cases/'+sample)).json();
    assert.equal(original.revision,0);
    if(process.env.PLOTTER_PHASE31_TEST_EDITS==='1'){
      await caseArea.getByText('OCRラベル・切り出し・筆画対応を修正',{exact:true}).click();
      const label=caseArea.getByLabel('修正する文字ラベル');
      const left=caseArea.getByLabel('左 x',{exact:true});
      await label.fill('字');
      await left.fill(String(original.case.box[0]+1));
      let next=page.waitForResponse(r=>r.url().endsWith('/api/phase31/review')&&r.ok());
      await caseArea.getByRole('button',{name:'枠・ラベルを保存'}).click();
      const edited=await (await next).json();
      assert.equal(edited.case.character,'字');
      assert.equal(edited.case.box[0],original.case.box[0]+1);
      await caseArea.getByLabel('順に通る骨格の枝').fill('1');
      const canvas=caseArea.locator('.audit-draw svg');
      await canvas.scrollIntoViewIfNeeded();
      const bounds=await canvas.boundingBox();
      await page.mouse.move(bounds.x+bounds.width*.45,bounds.y+bounds.height*.4);
      await page.mouse.down();
      await page.mouse.move(bounds.x+bounds.width*.56,bounds.y+bounds.height*.61,{steps:8});
      await page.mouse.up();
      next=page.waitForResponse(r=>r.url().endsWith('/api/phase31/review')&&r.ok());
      await caseArea.getByRole('button',{name:'対応・参照ストロークを保存'}).click();
      const checked=await (await next).json();
      assert.equal(checked.case.methods.D.review,'draft');
      assert.equal(checked.case.methods.D.ids.length,1);
      assert(checked.case.methods.C.routing.some(r=>r.mode==='manual'));
      await caseArea.getByRole('checkbox',{name:'人手で確認済み'}).check();
      next=page.waitForResponse(r=>r.url().endsWith('/api/phase31/review')&&r.ok());
      await caseArea.getByRole('button',{name:'対応・参照ストロークを保存'}).click();
      assert.equal((await (await next).json()).case.methods.D.review,'human_confirmed');
      const stale=await page.request.post(url+'/api/phase31/review',{data:{id:sample,revision:0,...original.edits}});
      assert.equal(stale.status(),409);
    }
    assert.deepEqual(errors,[]);
    console.log('Phase 3.1 filters, OCR panels, layers, zoom, exports, and review edits verified.');
  } finally {
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
