const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function main() {
  const url = process.env.PLOTTER_PHASE32_URL || 'http://127.0.0.1:8765';
  const browser = await chromium.launch({ executablePath: process.env.PLOTTER_PHASE22_CHROMIUM });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1040 }, locale: 'ja-JP' });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url + '/#stroke-audit');
    await page.getByRole('button', { name: '認識・文字領域の比較' }).click();
    await page.getByRole('heading', { name: '手書き認識・文字領域の監査' }).waitFor();

    const id = '22-1-11';
    await page.getByLabel('筆記者', { exact: true }).selectOption('jawild_7');
    await page.getByLabel('原稿', { exact: true }).selectOption('22');
    await page.getByLabel('確認対象', { exact: true }).selectOption('changes');
    await page.getByLabel('評価領域', { exact: true }).selectOption(id);
    const area = page.locator('#phase32-case');
    await area.getByRole('heading', { name: 'E 文脈と領域探索 · 場', exact: true }).first().waitFor();
    const originalPage = area.getByRole('img', { name: '補正後の原稿全体と選択領域' });
    await originalPage.waitFor();
    await area.getByRole('checkbox', { name: 'ページ上の文字枠を表示' }).check();
    assert(await originalPage.locator('rect').count() > 50);
    await area.getByRole('columnheader', { name: '切り出し再認識確率' }).waitFor();
    await area.getByRole('img', { name: 'A 既存OCRの教師ストローク' }).waitFor();
    const selector = area.getByLabel('比較する方式');
    await selector.selectOption('B');
    await area.getByRole('heading', { name: 'B ver.2 · 流', exact: true }).first().waitFor();
    await selector.selectOption('F');
    await area.getByRole('heading', { name: 'F 既知転記 · 場', exact: true }).first().waitFor();
    await area.getByText('元原稿を開く', { exact: true }).click();
    await area.getByRole('img', { name: '補正前の元原稿' }).waitFor();
    await area.getByText('元原稿を開く', { exact: true }).click();
    const slider = area.getByRole('slider', { name: '教師ストロークの透明度' });
    await slider.press('ArrowLeft');
    assert(Number(await slider.inputValue()) < .88);
    assert.equal((await page.request.get(url + '/phase32/tables/characters.csv')).status(), 200);

    await selector.selectOption('E');
    if (process.env.PLOTTER_PHASE32_SCREENSHOT) {
      await page.screenshot({ path: process.env.PLOTTER_PHASE32_SCREENSHOT, fullPage: true });
    }
    if (process.env.PLOTTER_PHASE32_TEST_EDITS === '1') {
      const initial = await (await page.request.get(url + '/phase32/cases/' + id)).json();
      assert.equal(initial.revision, 0);
      await area.getByText('ラベルと文字領域を人手確認', { exact: true }).click();
      await area.getByRole('button', { name: '選択方式の値を入力欄に移す' }).click();
      const label = area.getByLabel('人手確認の文字');
      assert.equal(await label.inputValue(), '場');
      const left = area.getByLabel('左 x', { exact: true });
      await left.fill(String(Number(await left.inputValue()) + 1));
      const save = async () => {
        const post = page.waitForResponse(response =>
          response.url().endsWith('/api/phase32/review') && response.ok()
        );
        await area.getByRole('button', { name: 'レビューを保存' }).click();
        return (await post).json();
      };
      const draft = await save();
      assert.equal(draft.case.methods.G.status, 'draft');
      assert.equal(draft.case.teacher.G, undefined);
      await area.getByRole('checkbox', { name: '原稿を見て確認済み' }).check();
      const confirmed = await save();
      assert.equal(confirmed.case.methods.G.status, 'confirmed');
      assert.deepEqual(confirmed.case.teacher_box, confirmed.review.box);
      assert(confirmed.case.teacher.G.scores.ink_iou >= 0);
      const stale = await page.request.post(url + '/api/phase32/review', { data: {
        id, revision: 0, character: '場', box: confirmed.review.box, confirmed: true
      } });
      assert.equal(stale.status(), 409);
    }
    assert.deepEqual(errors, []);
    console.log('Phase 3.2 OCR comparison, filters, overlays, exports, and review verified.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
