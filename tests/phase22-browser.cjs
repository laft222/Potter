const assert = require('node:assert/strict');
const { mkdir, readFile } = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

const output = process.env.PLOTTER_PHASE22_BROWSER_OUT || 'runs/phase2.2';
const url = process.env.PLOTTER_PHASE22_URL || 'http://127.0.0.1:8765/';
const executablePath = process.env.PLOTTER_PHASE22_CHROMIUM;
const heading = (page, name) => page.getByRole('heading', { name, exact: true });
const click = (page, name) => page.getByRole('button', { name, exact: true }).click();
const visible = (locator, timeout = 80000) => locator.waitFor({ timeout });
const artifact = (name) => path.join(output, name);

async function testStudio() {
  await mkdir(output, { recursive: true });
  const browser = await chromium.launch({ executablePath, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1030 }, acceptDownloads: true });
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const screenshot = (name) => page.screenshot({ path: artifact(name) });
    async function save(button, name) {
      const download = page.waitForEvent('download', { timeout: 14000 });
      await click(page, button);
      await (await download).saveAs(artifact(name));
    }

    await page.goto(url);
    await visible(page.locator('.stage path[data-track=center]').first());
    assert(await page.locator('.stage path[stroke="#000000"]').count() > 100);
    assert.equal(await page.locator('.stage path[data-track="center"]:not([stroke-width="3.2"])').count(), 0);
    assert.equal(await page.locator('.stage [opacity], .stage image, .stage text').count(), 0);
    await screenshot('studio.png');
    await save('SVG保存', 'browser-export.svg');
    await save('PNG保存', 'browser-export.png');
    await save('JSON保存', 'browser-export.json');
    const doc = JSON.parse(await readFile(artifact('browser-export.json'), 'utf8'));
    assert.equal(doc.phase22.request.model, 'klee');
    assert.match(doc.model_sha256, /^[a-f0-9]{64}$/);
    const segments = doc.glyphs[0].strokes[0].curve_parameters.segments;
    const point = (p) => p.map((x) => Number(x.toFixed(6))).join(',');
    const coordinates = `M ${point(segments[0][0])} ${segments.map((s) => `C ${s.slice(1).map(point).join(' ')}`).join(' ')}`;
    assert.equal(await page.locator('.stage path[data-track=center]').first().getAttribute('d'), coordinates);

    await click(page, '構造');
    await visible(page.locator('.stage [data-role=structure]').first());
    await click(page, '拡大');
    assert.equal(await page.locator('.stage svg').evaluate((svg) => svg.style.width), '118.75%');

    await click(page, '未学習文字');
    await visible(heading(page, '評価専用 · Klee One推定軌跡'));
    assert.equal(await page.locator('.panel svg').count(), 3);
    await screenshot('few-studio.png');
    await click(page, '筆跡転移');
    await visible(heading(page, '適当ポエム · 教師50字 · 変種'));
    assert.equal(await page.locator('.panel svg').count(), 4);
    await click(page, '階層の変形');
    await visible(heading(page, '局所曲線 · 制御点'));
    assert.equal(await page.locator('.panel svg').count(), 6);

    await click(page, '運筆シミュレーション');
    await visible(page.locator('.stage line[data-track=ink]').first());
    assert.equal(await page.getByRole('table').locator('tbody tr').count(), 2);
    await page.getByLabel('運筆方式', { exact: true }).selectOption('a1');
    await page.getByLabel('再生速度', { exact: true }).selectOption('4');
    await click(page, '再生');
    await visible(page.getByRole('button', { name: '一時停止', exact: true }));
    await page.waitForFunction(() => Number(document.querySelector('[aria-label="時間"]').value) > 0.15);
    await click(page, '一時停止');
    await page.getByLabel('時間', { exact: true }).fill('3.5');
    assert.match(await page.locator('.telemetry').innerText(), /A1 mini.*XY.*Z /s);
    await screenshot('motion-studio.png');

    await click(page, '反復筆記');
    await visible(heading(page, '全100字 · 強度2'), 100000);
    assert.equal(await page.locator('.repeated [data-track=center]').count(), 1300);
    assert.match(await page.locator('[role=status]').innerText(), /うち [1-9]\d* 字の字形が変化/);
    await screenshot('repeat-studio.png');
    await click(page, '実験結果');
    await page.waitForFunction(() => document.querySelector('figure img')?.naturalWidth > 0);

    const svgResponse = await page.request.post(new URL('/api/svg', url).href, { data: { text: '感謝' } });
    assert(svgResponse.ok());
    assert.match(await svgResponse.text(), /stroke="#000000" stroke-width="3.2"/);
    assert.deepEqual(errors, []);
    console.log('7 screens, 100 repeated glyphs, both motion modes, seek, zoom, pause, SVG/JSON/PNG verified.');
  } finally {
    await browser.close();
  }
}

testStudio().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
