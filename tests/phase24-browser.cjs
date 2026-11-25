const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function check() {
  const browser=await chromium.launch({executablePath:process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1160},acceptDownloads:true});
    const click=(name)=>page.getByRole('button',{name,exact:true}).click();
    const wait=(name)=>page.getByRole('heading',{name,exact:true}).waitFor();
    const root=process.env.PLOTTER_PHASE24_URL || 'http://127.0.0.1:8768/';
    page.on('pageerror', error=>{throw error;});
    await page.goto(root);
    await click('画像から学習');
    await page.getByLabel('学習済みプロフィール',{exact:true}).selectOption('handwriting_011-18');
    await wait('基準（緑）と推定筆画（黒）');
    await click('文章を生成');
    await wait('生成結果');
    assert.equal(await page.locator('svg[aria-label="原画像上の文字領域"] polygon').count(),35);
    assert(await page.locator('path[data-track=center][stroke="#000000"]').count()>25);
    await page.screenshot({path:'runs/phase2.4/examples/web.png'});
    await page.getByLabel('手書き画像',{exact:true}).setInputFiles('runs/phase2.4/sources/handwriting_006.jpg');
    await click('OCRを実行');
    await page.locator('svg[aria-label="原画像上の文字領域"] polygon').first().waitFor();
    await page.getByLabel('学習から除外',{exact:true}).check();
    await click('修正を反映');
    await click('推定・学習する');
    await page.getByRole('button',{name:'プロフィール保存',exact:true}).waitFor();
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('button')).find(e=>e.textContent==='プロフィール保存'&&!e.disabled));
    for (const name of ['プロフィール保存','学習記録を保存']) {
      const down=page.waitForEvent('download'); await click(name);
      const result=await down;
      assert(result.suggestedFilename().endsWith('.json'));
      if(name==='プロフィール保存') {
        await result.saveAs('/tmp/plotter-phase24-browser-profile.json');
        await page.getByLabel('プロフィール読込',{exact:true}).setInputFiles('/tmp/plotter-phase24-browser-profile.json');
      }
    }
    await page.getByLabel('生成する文章',{exact:true}).fill('未知の文字を学びます。');
    await click('文章を生成');
    await page.getByText(/未学習.*未/).waitFor();
    for(const extension of ['SVG','JSON','PNG']){
      const down=page.waitForEvent('download'); await click(extension);
      assert((await down).suggestedFilename().endsWith('.'+extension.toLowerCase()));
    }
    console.log('Preset and real image upload → OCR → manual exclusion → fit → unknown text → profile, replay record and SVG/JSON/PNG exports passed.');
  } finally {
    await browser.close();
  }
}
check().catch(error=>{console.error(error);process.exitCode=1;});
