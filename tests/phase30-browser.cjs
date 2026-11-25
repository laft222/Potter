const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function check() {
  const browser = await chromium.launch({executablePath: process.env.PLOTTER_PHASE22_CHROMIUM});
  try {
    const page = await browser.newPage({viewport: {width: 1400, height: 950}, locale: 'ja-JP'});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const url = process.env.PLOTTER_PHASE30_URL || 'http://127.0.0.1:8765';
    await page.goto(url + '/#writer-analysis');
    await page.getByRole('heading', {name: '筆跡の工程分析'}).waitFor();
    const detail = page.locator('#analysis-case');
    await detail.getByRole('img', {name: 'F 構造補正後', exact: true}).waitFor();
    await page.getByLabel('筆記者', {exact: true}).selectOption('jawild_3');
    const index = await (await page.request.get(url + '/phase30/index.json')).json();
    const candidate = index.cases.find(item => item.fold === 'test' &&
      item.writer === 'jawild_3' && item.elements.length > 0);
    assert(candidate);
    const char = candidate.character;
    await page.getByLabel('文字', {exact: true}).selectOption(char);
    await page.getByLabel('部品', {exact: true}).selectOption(candidate.elements[0]);
    await detail.locator('.analysis-sub').first().filter({hasText: /jawild_3/}).waitFor();
    assert((await detail.getByRole('table').count()) === 1);
    await detail.getByRole('img', {name: char + 'の手書き原稿', exact: true}).waitFor();
    const selectedNode = detail.getByLabel('表示する構成要素');
    assert((await selectedNode.inputValue()).length > 0);
    assert.equal((await page.request.get(url + '/phase30/tables/writer-stages.csv')).status(), 200);
    const example = index.cases.find(item => item.sample === 'jawild/61/40');
    const observed = await (await page.request.get(url + '/phase30/cases/' + example.id + '.json')).json();
    const donor = observed.nodes.find(node => observed.parts[node.key]?.donor);
    assert(donor);
    await page.getByLabel('筆記者', {exact: true}).selectOption(example.writer);
    await page.getByLabel('文字', {exact: true}).selectOption(example.character);
    await page.getByLabel('評価領域', {exact: true}).selectOption(String(example.id));
    await detail.locator('.analysis-sub').first().filter({hasText: example.sample}).waitFor();
    await selectedNode.selectOption(donor.key);
    await detail.getByRole('img', {name: '元の正規化部品', exact: true}).waitFor();
    await page.getByText('筆記者ごとの学習量を比較', {exact: true}).click();
    await page.getByRole('columnheader', {name: '異なる字数'}).waitFor();
    await page.getByRole('heading', {name: /書きの比較/}).first().waitFor();
    await page.screenshot({path:'runs/phase3.0/examples/web.png', fullPage:true});
    assert.equal((await page.request.get(url + '/phase30/cases/99999.json')).status(),404);
    await page.getByRole('button', {name: '生成スタジオ', exact: true}).click();
    await page.getByRole('button', {name: '生成スタジオ', exact: true}).waitFor();
    assert.deepEqual(errors, []);
    console.log('Phase 3.0 filters, case views, tables, paragraph comparison and existing navigation verified.');
  } finally {
    await browser.close();
  }
}
check().catch(error => { console.error(error); process.exitCode = 1; });
