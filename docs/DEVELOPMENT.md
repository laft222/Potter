# 開発・再現工程書

対象：Potter/main `6bf6852`、2026-11-25。実行例は原報・CLIから転記・整理したもので、本調査中に実行していない。環境と外部データの入手可否によって再現性が変わる。

## 1. 現在の再現性の阻害要因

Gitツリーでは243ファイル、274エントリ。`runs/` の追跡済みファイルはPhase 2.9の48件のみ。`data/` は注釈3件のみ。`.gitignore` に `data/` と `runs/` があり、旧中間成果物とダウンロード資産は収録されていない。

| 不足物・確認箇所 | 影響 |
|---|---|
| `data/kanjivg.zip`、フォント等 | 基準・学習元・ブラウザパッケージの再現 |
| `runs/phase1.3/models/klee.json` | 仮名生成 |
| `runs/phase2/models/klee.json.gz` 等 | 漢字・Studioの基盤 |
| `runs/phase2.1/writers/` | 旧筆記者適応・Web |
| `runs/phase2.8/sources/manifest.json`, `fit.json.gz`, `test.json.gz`, `split.json` | Phase 2.9 prepare/trainの前提 |
| `runs/phase2.9/query.json.gz` | evaluate再実行（trainで再構築） |
| `runs/phase2.9/extra/pages/*/teachers.json.gz`、元画像 | 追加原稿の学習・出所表示 |
| OCR、SDT、Torch等の追加依存 | 画像学習・比較・階層GNN |

既に学習済みの `model.json.gz` 等があることと、クリーンなcloneから生成・学習・Webの全機能が動くことは別。手元に旧成果物が残る場合は、権利を確認して復元する。なければ下記のPhase順に再構築。保存済み結果は上書きしないように退避する。

## 2. 環境

- Python 3.11以上、setuptools>=69、venv。
- 基本依存：numpy>=1.26,<3、scipy>=1.12,<2、Pillow>=10,<14、fonttools>=4.49,<5、matplotlib>=3.8,<4、scikit-image>=0.25,<0.27、svgpathtools>=1.6,<2。
- `.[phase28]` はTorch>=2.3,<3。Phase 2.3の原報はCPU Torch 2.7.1・torchvision 0.22.1・einops 0.8.1を指定。両条件が同一環境で動くかは未検証。
- Phase 2.4はONNX Runtime、PyYAML、ordered-set、lxml、OpenCV、dill、tqdmを別途導入。PNG生成の一部はInkscape。ブラウザ試験はNode.js/PlaywrightとChromiumが必要。
- 完全なlockfile、CI設定、ルートLICENSEはツリー上で確認できない。環境の固定・ライセンス整理は要対応。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip freeze > environment-local.txt
plotter --help
```

## 3. Phase順の再現工程

### 3.1 Phase 1：基盤

```bash
plotter fetch
plotter inspect
plotter --config smoke.toml run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter run
plotter generate 'ぎドゕ' --variants 4 --seed 2026
```

`run` はprepare→fit→train→evaluate。`reference` は基準出力。学習・取り置き分割を先に固定し、フォントの由来、ハッシュ、モデルを保存する。既定 `runs/phase1/`。ボールペン字の別実験は `ballpoint.toml` と [原報](https://github.com/laft222/Potter/blob/main/docs/ballpoint.md)。

### 3.2 Phase 1.1〜1.4：中心線・適応・仮名・運筆

```bash
d=runs/phase1.1/marker
plotter --config experiment.toml estimate-strokes --out "$d/targets"
plotter --config experiment.toml evaluate-strokes --targets "$d/targets" --out "$d/replay"
plotter validate-stroke-estimation --out runs/phase1.1/synthetic
plotter --config experiment.toml train-strokes --targets "$d/targets" --out "$d/retrained"
plotter --config experiment.toml evaluate-strokes --targets "$d/targets" --model "$d/retrained/model.json" --out "$d/retrained"
plotter phase12 prepare
plotter phase12 benchmark
plotter phase13 build
plotter phase13 showcase
plotter phase14 showcase
plotter phase14 simulate --text 'いしノトずつり' --size 8 --out runs/phase1.4/custom
```

Phase 1.1は中心線評価と再学習、1.2は共有モデル、1.3は実用仮名、1.4は時間・運動モデル。各Phaseの出力先の変更時は後続設定も確認。

### 3.3 Phase 2〜2.2：漢字、揺らぎ、Web

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter phase2 prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter phase2 benchmark
plotter phase2 showcase
plotter phase2 generate --text 'いつもありがとうございます。心より感謝申し上げます。' --motion --out runs/phase2/custom
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter phase21 benchmark
plotter phase21 generate --preset natural --text '感感感感感感' --variation 1.5 --baseline-variation 0.8 --correlation 0.6 --motion --out runs/phase2.1/custom
plotter phase22 figures
plotter phase22 serve --port 8765
```

Studioの基盤と旧評価資料を作成する。サーバーは前景で動作するため、その後の工程は停止後または別端末で実行する。ポートを明示できる。

### 3.4 Phase 2.3〜2.4：外部方式、原稿画像

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install einops==0.8.1
plotter phase23 fetch-sdt
OPENBLAS_NUM_THREADS=1 plotter phase23 fit
OPENBLAS_NUM_THREADS=1 plotter phase23 infer
OPENBLAS_NUM_THREADS=1 plotter phase23 evaluate
plotter phase23 ablation
python -m pip install onnxruntime==1.23.2 PyYAML ordered-set lxml opencv-python-headless dill tqdm
plotter phase24 fetch-data
plotter phase24 fetch-ocr
plotter phase24 prepare
OPENBLAS_NUM_THREADS=1 plotter phase24 experiment --sdt
```

外部重み・データの取得許可を確認してから実行。新しい画像については `plotter phase24 recognize memo.jpg --writer writer01 --name memo` と `plotter phase24 learn runs/phase2.4/uploads/memo --name writer01` が原報の例。OCRの誤認識や欠落を確認して学習へ進む。

### 3.5 Phase 2.5〜2.7：配置・軌跡再利用

```bash
plotter phase25 train
plotter phase25 experiment
plotter phase26 prepare
plotter phase26 external
plotter phase26 train
plotter phase26 evaluate --full
plotter phase27 prepare
plotter phase27 train
plotter phase27 fetch-sdt
plotter phase27 evaluate
plotter phase27 generate '先日はありがとうございました。' --method auto
```

Phase 2.5は濁点・半濁点、余白・文章配置。2.6は接線整形と英数字配置、2.7は原稿由来方式とSDT比較。注釈 `data/phase25-mark-annotations.json`, `phase26-mark-annotations.json`, `phase27-crop-audit.json` は追跡されている。

### 3.6 Phase 2.8〜2.9：部品生成

```bash
python -m pip install -e '.[phase28]'
plotter phase28 prepare
plotter phase28 train
plotter phase28 evaluate
plotter phase28 audit
plotter phase28 gallery
plotter phase29 prepare --workers 3
plotter phase29 train
plotter phase29 evaluate
plotter phase29 audit
plotter phase29 gallery
```

`phase29.toml` は `seed=22926`、`settings=phase21.toml`、出力 `runs/phase2.9`。旧Phase 2.8成果物がない状態ではこの工程を開始しない。追加原稿のpopulation/support/testページが設定内で区別され、目視除外の資源は `plotter/phase29/resources/crop-review.json`。条件変更時は別出力とし、保存された分割・ハッシュ・選択を比較する。

## 4. 生成・GUIの受入確認

```bash
plotter phase29 inspect 議 --method e --writer jawild_8 --anchor 0
plotter phase29 generate '感謝をお伝えします。' --method auto --name stable
plotter phase29 generate '御礼申し上げます。' --method f --writer jawild_8 --direction vertical --variation 0.2 --motion --name experimental
plotter phase22 serve --port 8765
```

<http://127.0.0.1:8765/#component-style> を開き、方式、筆記者、部品の展開、元原稿、依存度、横／縦書き、エクスポートを確認。Aを比較基準とし、EとFで部品の変化・修復を調べる。部品をクリックした際の元画像が欠ける場合はローカル原稿資産を確認する。`--motion` の結果は物理機器にそのまま送信しない。

## 5. 試験工程

```bash
python -m unittest discover -s tests -v
```

保存済み `runs/phase2.9/tests.log` は74件、92.057秒、OK。新規実行ではskipped件数も確認する。`tests/test_phase29.py` の転移試験はTorchとモデルファイルの有無に依存する。単にコマンドが成功したことだけでフル試験成功と判断しない。

ブラウザ試験は依存を用意し、別端末でサーバーを起動して実施。

```bash
# Nodeの依存導入方法は使用環境に合わせる
# テスト既定URLは8789。8765で起動した場合は上書き。
PLOTTER_PHASE29_URL=http://127.0.0.1:8765 node tests/phase29-browser.cjs
```

`tests/phase29-browser.cjs` は階層・元原稿、anchor=.67、cluster、F縦書き、各形式、Phase 2.8機能の維持、JSエラーなしを検査。実行ログとスクリーンショットを保存する。

## 6. 変更時の推奨手順（新規提案）

1. 現状の基準SHA、データ分割、入力ハッシュ、設定、依存バージョン、乱数シードを固定。
2. 変更範囲と仮説、成功条件を記録。既定モデルAを同じデータで再比較。
3. 学習と評価を分離し、評価用の対象字や筆記者の情報が漏れないことを試験。
4. 絶対距離、構造、筆記者識別、フォールバック率、文字単位の失敗を併記。
5. 旧Phase・CLI・GUIの回帰試験を実施。スキーマ変更は互換性を確認。
6. 設定、コード、レポート、失敗例、データ出所、テストログを同じ変更単位で記録。
7. 成果物の配布前にデータ・モデルのライセンスを確認。

現行GitHubではPhaseごとのコミットがない。将来はPhaseや機能単位のブランチ／PRを利用し、根拠のない過去コミットを人工的に復元しない。
