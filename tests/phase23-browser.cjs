const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function test() {
  const root = process.env.PLOTTER_PHASE23_URL || 'http://127.0.0.1:8767/';
  const browser = await chromium.launch({ executablePath: process.env.PLOTTER_PHASE22_CHROMIUM });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1150 }, acceptDownloads: true });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(root);
    await page.getByRole('button',{name:'モデル比較',exact:true}).click();
    await page.getByRole('heading',{name:'独立した比較字の計測'}).waitFor();
    assert.equal(await page.locator('.panel svg').count(), 8);
    assert(await page.locator('.panel path[stroke="#000000"][stroke-width="3.2"]').count() > 20);
    await page.screenshot({path:'runs/phase2.3/examples/comparison-web.png'});
    await page.getByLabel('見本文字数').selectOption('12');
    await page.getByText(/共通の見本12字/).waitFor();
    await page.getByLabel('学習元').selectOption('tegomin');
    await page.getByText(/New Tegomin · 共通の見本12字/).waitFor();
    await page.getByLabel('比較する文章').fill('感謝カナ');
    await page.getByRole('button',{name:'同文を比較'}).click();
    const sdt = page.locator('.panel').filter({has: page.getByRole('heading',{name:'SDT',exact:true})});
    await sdt.getByRole('button',{name:'筆順を再生'}).click();
    await page.waitForFunction(()=>document.querySelectorAll('.panel path[stroke-dasharray]').length>0);
    for (const ext of ['SVG','JSON','PNG']) {
      const saved = page.waitForEvent('download');
      await sdt.getByRole('button',{name:ext,exact:true}).click();
      assert((await saved).suggestedFilename().endsWith('.'+ext.toLowerCase()));
    }
    await page.getByRole('button',{name:'反復筆記を表示'}).click();
    await page.getByRole('heading',{name:/SDT・各回15字を再抽出/}).waitFor();
    assert.deepEqual(errors, []);
    console.log('Compared seven stroke documents and overlay, changed writer and support count, played strokes and exported SVG/JSON/PNG.');
  } finally {
    await browser.close();
  }
}

test().catch(error => { console.error(error); process.exitCode = 1; });
