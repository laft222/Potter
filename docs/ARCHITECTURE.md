# 技術設計書

基準：2026-11-25 / Potter `6bf6852`。原資料へのリンクは [調査記録](AUDIT_SCOPE.md) を参照。現行実装の説明であり、新機能の仕様決定ではない。

## 1. 目的と技術境界

テキストを、筆記者の特徴を反映した筆順付きの中心軌跡に変換し、文章として配置する。出力を画像だけに限定せず、各筆画の区分三次Bézier制御点を保持するため、筆順再生、運動計画、構造評価を分離できる。標準字形を先験的な構造として使うことで画数・方向を保持しやすい。一方、本人固有の筆順、連筆、筆圧、速度を静止画像から一意に復元できない。現時点では実物の自動筆記システムの完成を意味しない。

## 2. システムの分層

| 層 | 役割 | 主な場所 |
|---|---|---|
| CLI | 準備、学習、生成、評価、Phase切替 | `plotter/cli.py`, 各 `cli.py` |
| 基準・入力 | フォント、KanjiVG、座標変換、固定ハッシュ | `data.py`, `geometry.py`, `raster.py`, `phase2/data.py` |
| 中心軌跡推定 | 静的輪郭・骨格から基準の筆画へ対応付け | `fitting.py`, `stroke_data.py`, `phase12/estimation.py` |
| 学習 | アフィン・画種・局所変位・階層・適応 | `model.py`, `phase12/model.py`, `phase2/model.py`, `phase24/model.py` |
| 文字生成 | 基準変位、実例再利用、部品合成、構造検査 | `phase2/output.py`, `phase27/shape.py`, `phase28/inference.py`, `phase29/inference.py` |
| 文章処理 | 仮名、余白、字間、縦横、揺らぎ | `phase13/letter.py`, `phase21/model.py`, `phase25/layout.py`, `phase27/layout.py` |
| 時間・運動 | 理想運筆とA1 mini想定、荷重・線幅 | `phase14/motion.py`, `phase14/pipeline.py` |
| 評価 | 輪郭・中心軌跡・構造・原稿・筆記者転移 | `evaluation.py`, `stroke_metrics.py`, `phase29/evaluate.py`, `phase29/audit.py` |
| GUI | ローカルHTTP・JS・SVG表示 | `phase22/server.py`, `phase22/service.py`, `phase22/web/` |
| 配布実験 | Pyodide Worker、ブラウザ資産パッケージ | `deploy/browser/` |

Phase 1〜2.9は独立したアプリの集合ではない。後段は前段のデータやサービスを継承する。特にPhase 2.9は `phase28` の構造木・グラフ・部品生成・Documentsと、`phase24` のStyleEngine、`phase22` のStudioを再利用する。

## 3. 初期の学習・推論

1. KanjiVGのSVGを左上原点、右／下正の109×109書字枠で解釈し、画ID・順序・方向・構成要素を保持する。
2. フォントのcmapと基準の交差を取り、文字群（濁音、小書き等を含む）を分割する。輪郭をラスタ化して骨格を推定し、正則化を使って基準筆画を変形する。
3. 学習側のアフィン、筆画の平行移動、回転・拡縮、三次局所変位を推定。統計的縮約、RBFカーネルリッジ、構造補正、後続のGNN等を比較。
4. 評価用の輪郭・推定教師は推論モデルと分離する。学習後は保存モデルと基準ストロークのみで生成する方式を用意。
5. Phase 1.3のKlee One仮名は181字のうち167字が当該字の直接推定、14字が補正済み推定。未知文字の汎化モデルの性能と区別する。

Phase 2で常用漢字へ拡張し、文字・部品・画の階層に変位を分配。階層RBFとGNNが近い成績を記録した。Phase 2.1以降では字形平均と揺らぎを分離し、シード、字形、配置、速度・荷重を操作可能とした。Phase 2.4〜2.6では原稿画像をOCRで切り出し、推定ストロークと配置情報を学習する。Phase 2.7では基準変位に加え、原稿由来の実例、SDTの直接座標列、併用を比較。既知字と未知字で適する方式が異なった。

## 4. Phase 2.9 のコード構成

| ファイル | クラス／関数例 | 責務 |
|---|---|---|
| `phase29/corpus.py` | `Study`, `Extraction`, `prepare`, `partitions` | 設定、旧Phase成果物、追加ページ、分割、切り出し確認 |
| `phase29/train.py` | `train` | 学習・support・query分離、部品観測、階層モデル／グラフ学習、モデルとハッシュ保存 |
| `phase29/parts.py` | `describe`, `feature_metrics`, `observations`, `Bank.retrieve` | 部品の形状記述、特徴距離、実例・クラスタ・条件付き選択 |
| `phase29/layout.py` | `pose`, `effects`, `fit`, `allocate`, `plan` | 親相対座標、縮約した筆記者・部品効果、兄弟間の配分 |
| `phase29/inference.py` | `Control`, `Documents`, `glyph`, `assemble`, `isolated_repair` | A〜F・内部Gの実行、修復、部品由来情報、前Phase継承 |
| `phase29/evaluate.py` | `measure`, `choose`, `same_component`, `stages`, `evaluate` | 複数評価指標、検証集合での選択、識別、基準依存度、工程診断 |
| `phase29/audit.py` | `audit`, `select_prompts` | 常用漢字監査、部品カバレッジ、練習用文字列選択 |
| `phase29/gallery.py` | — | 比較例、図表、生成結果の出力 |
| `phase29/cli.py` | `add_phase29`, `dispatch_phase29` | 各工程のCLI、入力制約、出力 |

### 4.1 部品の形状

階層木は `phase28/tree.py` から得る。部品名・画数・筆画種・文脈・配置を手がかりに、元の縦横比を保持する筆画列を検索する。同じ筆記者の別漢字を優先し、対象字そのものの実例を転移に使用しない設計を持つ。見本が足りない場合、下位部品・類似画種・変位へのフォールバックがある。`conditional` は全体傾向と本人の残差を見本量に応じて混合する。`example` は実例、`cluster` は代表形。

### 4.2 部品の配置

親の幅・高さ・中心に対する比率を推定する。左右・上下の兄弟部品では主軸の共有予算を調整する。囲み構造では重なりを許す。部品を枠に写像すると本来の比率が変わるため、部品形状のみの評価と配置後評価を分ける。`anchor=0` は明示された標準位置・サイズを使わない設定で、構造、筆順、画種および不足時のフォールバックまで排除する意味ではない。

### 4.3 推論と安全弁

`Documents` が保存済み `model.json.gz`, `fit.json.gz`, `support.json.gz`, `components.json.gz` を読み、モデルの入力ハッシュを検証する。変更された場合は再学習を要求する。`selection.json` が方式選択の根拠になる。Fは候補の構造を検査し、問題の画を置換、必要なら形状を混ぜるかAに戻す。FがAに戻った出力を「新方式による生成成功」と混同しないこと。

### 4.4 CLI契約（確認済み）

| コマンド | 動作 |
|---|---|
| `plotter phase29 prepare --workers 3` | 追加原稿準備。workersは1〜8 |
| `plotter phase29 train` | 学習と分割・モデル保存 |
| `plotter phase29 evaluate` | 検証方式選択、テスト集計 |
| `plotter phase29 audit` | 常用漢字監査と練習文字選定 |
| `plotter phase29 gallery` | 比較ギャラリー |
| `plotter phase29 inspect 議 --method e --anchor 0` | `generated/inspection.json` |
| `plotter phase29 generate '感謝' --method auto --name sample` | `generated/`へ文書出力 |

`--config`, `--out` は `phase29` のオプション。`inspect` と `generate` は `--writer`, `--policy`, `--anchor` を受け付ける。生成側のみ `--direction horizontal|vertical`, `--variation`, `--motion`, `--name`。運筆付き生成は75 glyphsまで。内部参考方式gは `METHODS` にないためCLIで通常選択できない。

## 5. 出力データ契約

Phase 1の基本ストロークJSON v1（`docs/design.md`）を出発点とする。

| フィールド | 意味 |
|---|---|
| `kind`, `character`, `unicode`, `writer_id` | 基準・推定・生成の区分と識別子 |
| `coordinate_system` | 109単位の書字枠・原点・軸。文章では配置情報も扱う |
| `components` | 構成要素ID、親、部首、属性 |
| `strokes` | 画ID、順序、方向、始終点、祖先、三次Bézier P0〜P3 |
| `pen_events` | `move` → `lower` → `trace_curve` → `lift` |
| `deformation_parameters` | アフィン、筆画変位、局所変位 |
| `ink_radius_profile` | 表示用の半径プロファイル、実測荷重ではない |
| `structural_relationships`, `confidence`, `metadata` | 接続・交差、推定信頼度、モデル・分割・シード・帰属 |

三次Bézierは B(t)=(1−t)^3P0+3(1−t)^2tP1+3(1−t)t²P2+t³P3。区分間の位置連続性と接線連続性は別に検査する。SVGは中心線可視化、PNGは線幅付き表示、JSONは構造・座標・運筆の再利用に適する。後段の文章JSONは初期単字JSONと同一スキーマではない。Phase 2.9の文書には `phase29` メタデータと、継承した `glyphs` 等がある。厳密な全フィールド仕様は各出力コードと保存例を参照。

## 6. Web構成

`ThreadingHTTPServer` が127.0.0.1にbindし、既定8765。外部向け認証付き本番APIではない。HTML/CSS/JavaScriptからJSONを送受信し、SVGとして表示。`Studio` はPhase 2.1設定・モデルを起点に各後続サービスを接続する。`/api/info` とモデルファイルの存在判定でUIを有効化する。

| エンドポイント | メソッド・責務 |
|---|---|
| `/api/info` | GET、構成情報 |
| `/phase29/library` | GET、方式・筆記者・ポリシー等のライブラリ |
| `/phase29/metrics.png`, `/phase29/families.png` | GET、保存済み比較画像 |
| `/api/phase29/inspect` | POST、部品木、生成線、設定の検査 |
| `/api/phase29/generate` | POST、文章生成 |
| `/api/phase29/source` | POST、元原稿表示 |
| `/api/phase28/inspect`, `/api/phase28/generate`, `/api/phase28/source` | POST、従来比較 |
| `/api/phase27/compare`, `/api/phase26/generate`, `/api/phase26/compare`, `/api/phase26/motion` | POST、旧Phase比較 |
| `/api/phase25/compose`, `/api/phase24/recognize`, `/api/phase24/learn`, `/api/phase24/generate` | POST、合成・画像学習 |
| `/api/generate`, `/api/motion`, `/api/svg`, `/api/hierarchy` | POST、基盤機能 |

`deploy/browser/worker.js` はPyodide 0.28.3をCDNから読み込む。パッケージャはPhase 1.3、2、2.1、2.2、2.3等の資産を参照する。Phase 2.9の全学習資産・APIをブラウザ単体で実行できるとは確認していない。

## 7. 物理出力への境界

Phase 1.4のA1 mini制約は暫定シミュレーション。8mm/39字の例で理想約66秒、暫定機械制約約180秒。実機測定ではない。G-code生成器、実機座標変換、ペン接地校正、衝突防止、実際の紙の比較評価の実装は本調査で確認していない。物理運動命令に変換する際は、mm座標、原点、ペンアップ／ダウン、移動速度、加速度、範囲制限を別層で扱う必要がある（提案）。
