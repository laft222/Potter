const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function main() {
  const url = process.env.PLOTTER_PHASE33_URL || 'http://127.0.0.1:8765';
  const browser = await chromium.launch({ executablePath: process.env.PLOTTER_PHASE22_CHROMIUM });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, locale: 'ja-JP' });
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(url + '/#stroke-audit');
    await page.getByRole('button', {name:'原寸骨格の復元を比較'}).click();
    await page.getByRole('heading', {name:'原寸骨格のストローク復元'}).waitFor();
    await page.getByLabel('筆記者', {exact:true}).selectOption('jawild_3');
    await page.getByLabel('領域', {exact:true}).selectOption('prior');
    await page.getByLabel('復元対象', {exact:true}).selectOption('63-4-5');
    await page.getByText(/jawild_3 · 63-4-5/).waitFor();
    await page.getByRole('img', {name:'原寸骨格・分岐点'}).waitFor();
    await page.getByRole('img', {name:'正規化後に得た骨格'}).waitFor();
    const layer = page.getByLabel('比較レイヤー', {exact:true});
    const method = page.getByLabel('復元方式', {exact:true});
    await layer.selectOption('paths');
    await page.getByText(/経路ごとに色分け/).waitFor();
    await method.selectOption('E');
    await layer.selectOption('diff');
    await page.getByText(/未被覆インク・赤/).waitFor();
    assert.equal((await page.request.get(url+'/phase33/tables/stages.csv')).status(), 200);
    assert.equal((await page.request.get(url+'/phase33/cases/unexpected')).status(), 404);
    await page.getByLabel('筆記者', {exact:true}).selectOption('all');
    await page.getByLabel('領域', {exact:true}).selectOption('all');
    await page.getByLabel('並び順', {exact:true}).selectOption('gain');
    const sample = page.getByLabel('復元対象', {exact:true});
    const best = await sample.locator('option').first().getAttribute('value');
    await page.getByText(new RegExp(' · '+best+' · OCR')).waitFor();
    const screen = process.env.PLOTTER_PHASE33_SCREENSHOT;
    if (screen) await page.screenshot({path:screen, fullPage:true});
    assert.deepEqual(errors, []);
    console.log('Phase 3.3 original pixels, overlays, graph filters, and CSV verified.');
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
