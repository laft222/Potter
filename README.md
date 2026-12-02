# plotter

可読性と筆記らしい個性を備えた日本語の手書き文字・文章を、筆順付きのベクトルストロークとして生成するPythonプロジェクトです。書体、複数原稿の変形統計、筆画・部品の階層生成を比較し、漢字・仮名・数字・記号を横書きと縦書きで出力できます。 [実際の生成例と新しい評価方針](docs/natural-handwriting.md)

文章の字配りを試す場合は `python -m plotter.natural_hand --text '春の便りが届きました。' --rhythm balanced --output runs/paragraph-rhythm/example` を使えます。回転・せん断・筆画の変形に加え、隣接するインクの形と実原稿の行内相関から配置を調整します。 [手紙・長文・縦書きの新旧比較と評価](docs/paragraph-rhythm.md)

実測の筆記座標を使う別の生成方式を追加しました。`python -m plotter.observed_hand --text '駅の近くへ。' --method hybrid --output runs/observed-hand/example` で、筆順と進行方向付きの中心軌跡を出力できます。 [実原稿・手紙・縦書きの比較と利用条件](docs/observed-handwriting.md)

後続実験では公開の実測ひらがな・英数字と筆記動画を追加し、字形と配置を別々に組みました。漢字・仮名・英数字を含む手紙と文章を、実原稿・現行方式・新方式で見比べられます。 [追加データによる文章生成と評価](docs/online-composition.md)

実測の反復から基本字形を選び、共通する筆記習慣と制約付きの軌跡最適化を加えた書体を選択できます。`python -m plotter.mature_hand --text 'ありがとうございました。' --layout cells --output runs/mature-hand/example` で揺らぎなしの画像と順序付きベクトルを出力します。 [20回の反復、手紙、実原稿、認識評価](docs/mature-hand.md)

ひらがなと頻出漢字の基本字形を直接設計し、部品を学習して未設計字へ展開する方式も利用できます。`python -m plotter.designed_hand --text 'いつもお世話になっております。' --output runs/designed-hand/example` で、揺らぎなしの筆順付きSVG・JSONを生成します。 [フェーズ報告・全文字一覧・未設計字と文章の比較](docs/designed-hand.md)

従来のコマンドでは、手書き由来の書体とKanjiVGから変位を学び、ひらがな・カタカナを区分三次Bézier曲線として出力します。

Phase 3.12では、書体ごとの筆画構成、漢字部品の役割、GiNZAの文節に基づく字配りを比較しました。 [3書体の一覧と実験報告](docs/phase3.12.md) · [フェーズ一覧](docs/INDEX.md) · [開発履歴](docs/CHANGELOG.md)

Phase 4.0では、中心軌跡から相対筆圧・時間・速度を生成し、同じ動作を油性ボールペンとゲルで描画できます。 `python -m plotter.phase40 --text '林の道を歩きます。' --pen oil` で時系列JSONと比較用の画像を出力します。 [Phase 4.0の画像・評価・再現手順](docs/phase4.0.md)

## Plotter Studio

日本語の文章を用紙に配置し、字形の修正と筆記再生を行い、実寸PDFや時間付きの筆記データに書き出せます。旧来の監査GUIはResearch Labとして引き続き利用できます。 [Studioの画面と検証](docs/phase5.0.md) · [Research Lab](docs/phase2.2.md)

```sh
python -m pip install -e .
plotter-studio prepare
plotter-studio serve
```

起動したマシンのブラウザで `http://127.0.0.1:3000/` を開きます。Studioの起動にはKanjiVGとPython依存パッケージだけが必要です。

### Phase 7.0 構造条件付き字形

「書体・筆記」の字形エンジンをPhase 7.0に切り替えると、熟練スタイルで役割別の部品や筆画モーションを試せます。「新旧比較」で同じ文書を確認でき、字形編集から同じ役割の部品に変更を転用できます。既定はPhase 3.12です。 [常用漢字2,136字の監査、全文字と文章の比較](docs/phase7.0.md)

### Phase 8.0 運筆主導の字形とインク

「書体・筆記」でPhase 8.0を選べます。とめ・はね・左右の払いを軌跡と運動に反映し、選択筆画の終筆と離筆をスロー再生できます。「新旧比較」はPhase 3.12・7.0・8.0を並べます。 [比較画像、アニメーション、実測評価](docs/phase8.0.md)

### Phase 8.1 非等速運筆と動的字形

「Phase 8.1（非等速・試験）」では、筆画の役割と次画から速度の緩急を計画します。低速・通常・高速の比較、中心軌跡を固定する対照モード、速度マップ、選択筆画の荷重・速度・ジャーク・インクの同期グラフがあります。 [実験結果とStudioの画面](docs/phase8.1.md)

### Phase 9.0 学習元と文字の空間構成

「Phase 9.0（空間構成・試験）」では字形の学習元を選べます。「配置」では外接矩形・固定枠・統合配置などを比較し、文字枠、重心、送り量を確認して、選択した文字の位置を個別に調整できます。 [縦書き、原稿、学習元の比較と検証](docs/phase9.0.md)

### Phase 10.0 実測筆跡とニューラル生成

実測座標の直接描画と文字・書体条件付きモデルを比較できます。学習後にStudioで選択できます。 [比較画像、評価と再現手順](docs/phase10.0.md)

### Vercelでの公開

FastAPIエントリーポイントは `app.py`、Vercel設定は `vercel.json` です。ビルド時に固定版KanjiVGを取得・検証します。公開版は生成リクエストごとに進捗とファイルをストリーミングします。公開版の入力上限は4 MBです。任意のOCRは日本語モデルとTesseractがある環境で利用できます。

## A1 mini 筆記シミュレーション

Studioの「プロッター」から用紙と筆記経路を確認し、検証済みのシミュレーションG-codeを書き出せます。CLIは `python -m plotter.phase60 --pattern circle` で再現できます。実機用出力はロックされています。 [Phase 6.0の画面・比較・サンプル](docs/phase6.0.md)

## 実行

Python 3.11 以上。以下はプロジェクトのルートで実行します。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
plotter fetch
plotter inspect
plotter --config smoke.toml run
plotter run
plotter generate 'ぎドゕ' --variants 4 --seed 2026
```

`fetch` は固定リビジョンの KanjiVG と「たぬき油性マジック」1.22 を取得し、SHA-256 を検証します。利用条件を含む付属テキストも `data/` に保存します。初回は 36 字のスモーク設定から実行できます。無指定の `experiment.toml` は対応する標準仮名ブロック全体を使います。CLI は `python -m plotter` でも起動できます。用いたフォントと筆者の由来の根拠は調査記録に記載しています。[データと先行研究](docs/research.md)

`generate` の各文字は独立した筆記枠を持ちます。空白を区切りとして扱い、入力は Unicode NFC に正規化します。各文字の `v00` が標準形で、`v01` 以降がシードで再現できる変形です。上記の例では「ぎ」「ド」を検証用に取り置き、「ゕ」は対象フォントの cmap にありません。生成に必要な入力は保存済みモデルと基準ストロークです。

## コマンドと成果物

| コマンド | 入出力 |
| --- | --- |
| `fetch`、`inspect` | データ取得、ライセンス・由来・仮名の収録範囲の確認 |
| `prepare` | 座標枠、基準のハッシュ、分割、除外理由を `split.json` に記録 |
| `fit` | 学習側だけの輪郭を対応付け、変位・線幅・信頼度を `alignments.json` に保存 |
| `train` | 統計モデルとハイブリッドモデルを `model.json` に保存。`--statistics-only` で `stats-model.json` |
| `reference 'あア'` | 基準の SVG・JSON・PNG |
| `generate 'ぎドゕ'` | 生成ストロークの SVG・JSON・PNG と `index.json` |
| `evaluate` | `evaluation/report.json`、`metrics.csv`、`failures.json`、比較 PNG と例示 SVG |
| `run` | `prepare` → `fit` → `train` → `evaluate`。`--example 'ぎドゕ'` で追加出力 |

既定の出力先は `runs/phase1/` です。`generate --method` で段階を選べます。生成・評価の `--model` で保存済みモデルを指定できます。生成・基準出力は `--formats json,svg,png` で選択できます。各コマンドの `--help` に引数の一覧があります。

JSON の `pen_events` は `move` → `lower` → `trace_curve` → `lift` を筆順で並べます。`trace_curve` は同じ `stroke_id` の三次 Bézier セグメントを始点から順にたどります。PNG は推定した線幅プロファイルを使い、SVG は各ストロークに代表幅を設定した中心軌跡プレビューです。[座標、スキーマ、設計](docs/design.md)

## ローカルのフォント

`experiment.toml` を複製して `writer` を次のように設定し、`plotter --config my.toml inspect` と `plotter --config my.toml run` を実行します。パスは設定ファイルからの相対パスか絶対パスです。`origin`、`source`、`license`、`license_url` の指定を実験に記録できます。

```toml
[writer]
preset = "local"
path = "data/my-handwriting.otf"
id = "writer-01"
em = 100
baseline = 92
```

Unicode cmap を持つ TTF または OTF を使えます。`em` と `baseline` は 109 単位の筆記枠内の大きさとベースライン位置です。実験を作り直すときは `output.path` を変更して条件を区別できます。`training.holdout` に文字を指定すると、同書体内の濁音・半濁音・小書きの仲間もまとめて取り置きます。

## 検証済みの範囲

原稿の傾き・曲率・部品配置を保てるか、同じ紙面座標で保存教師、StyleEngine、新しい筆画・部品モデルを比較しました。学習済み文字と未学習文字で改善幅が異なります。 [比較画像・転移評価](docs/generation-geometry.md)

原寸骨格から教師を選び直し、既存の筆記者プロファイルを再学習しました。未学習の文字・原稿の行・新規文章で、従来教師、原寸教師、縦横比と字間を調整した生成を比較しています。 [比較画像・評価結果・生成コマンド](docs/teacher-retraining.md)

Phase 3.3では、既定のOCRラベル・文字枠を固定し、元原稿のピクセル上で抽出した骨格から教師ストロークを復元しました。ローカルWebの「原寸骨格の復元」で、分岐・連結・曲線・インクの過不足を比較できます。 [実験結果と再実行手順](docs/phase3.3.md)

Phase 3.2では、9原稿でNDLOCR-Lite 2.0.0、文脈による候補再評価、文字領域の再探索、既知転記との対応を比較しました。ローカルWebの「認識・文字領域」で原稿・候補・教師ストロークを重ね、ラベルと領域を確認できます。独立評価で文脈補正による誤り削減を確認できなかったため、既定方式は維持しました。[評価結果と再実行手順](docs/phase3.2.md)

Phase 3.1では、元の手書き原稿から教師ストロークまでを259領域で監査し、認識・切り出し・骨格・位置合わせの誤差を測りました。`plotter phase31 audit` で成果物を生成し、ローカルWebの「ストローク抽出監査」で原稿に重ねて比較・修正できます。[実験結果と再実行手順](docs/phase3.1.md)

Phase 3.0では、原稿から文章配置までの筆跡変化を追い、本人への近さ、筆記者間の区別、構造を個別に測定しました。Webの「筆跡の工程分析」から原稿と工程ごとの形を比較できます。`plotter phase30 prepare` と `plotter phase30 evaluate` で再構成できます。[評価結果と再実行手順](docs/phase3.0.md)

Phase 2.9では、同じ筆記者が別の漢字で書いた部品から形状と相対配置を学習しました。Webの「部品の筆跡」で基準への依存度と学習方式を切り替えられます。[実験と再実行手順](docs/phase2.9.md)

Phase 2.8では、手書き原稿から漢字部品の形と配置を別々に学び、従来方式を含む6方式を比較しました。ローカルWebの「漢字の部品」で階層、元原稿、生成線を確認できます。[実験と再実行手順](docs/phase2.8.md)

Phase 2.7では、原稿由来の軌跡の再利用・部品合成と、実原稿に適応させたSDTを従来方式と比較しました。「実筆跡比較」から原稿と生成結果をA/B評価できます。[実験と再実行手順](docs/phase2.7.md)

Phase 2.6では、実際のボールペン原稿を追加し、筆画の継ぎ目と文章内の英数字の配置を改善しました。ローカルUIの「筆跡展示」で同じ文章のA/B評価、学習元の確認、運筆再生ができます。[比較と再実行手順](docs/phase2.6.md)

Phase 2.5では、手書きメモから配置を学習し、筆画・構成要素・内部余白・字間を筆記者ごとに混ぜられます。ローカルUIの「筆跡合成」で横書き・縦書きの比較と座標の保存ができます。[実験結果と起動手順](docs/phase2.5.md)

Phase 2.4では実際の日本語手書き画像をOCRで領域に分け、筆跡を既存ストロークに転移します。ローカルの「画像から学習」から試せます。[学習元・未学習字の評価・実行手順](docs/phase2.4.md)

Phase 2.3では公式の日本語SDTを実行し、共通の見本12・50・100字で既存方式と比較しました。Web UIの「モデル比較」から生成済みの座標を確認できます。[比較結果と再実行手順](docs/phase2.3.md)

Phase 2.2では、既存モデルが出力した座標、筆順、制御点と模擬運筆をブラウザで確認できます。リポジトリのルートで `plotter phase22 serve` を実行して `http://127.0.0.1:8765/` を開きます。[デモの操作・再現手順と描画監査](docs/phase2.2.md)

Phase 2.1では、文字・筆画・配置・筆圧の揺らぎを個別に調整できます。同じ文字を30回繰り返す試験と、同じ礼状の6プリセット比較を収録しました。[Phase 2.1の結果と実行手順](docs/phase2.1.md)

Phase 2 は常用漢字2,136字に対応します。文字・構成要素・筆画ごとの変位学習を比較し、未学習の漢字を含む礼状と運筆付きの出力を検証しました。[Phase 2 の実験と再実行手順](docs/phase2.md)

Phase 1.4 では、仮名のBézier曲線に速度・荷重と運筆に応じた線幅を加えます。A1 miniの暫定制約との比較、実時間の動画、仮名181字の比較表を収録しました。[Phase 1.4 の運筆シミュレーション](docs/phase1.4.md)

Phase 1.3 では、礼状向けに仮名181字の中心線を作り、直接推定と学習モデルを字ごとに使い分けます。全字一覧、文章例、変動強度の比較、`plotter phase13` の再実行手順を掲載しています。[Phase 1.3 の手紙向け仮名](docs/phase1.3.md)

Phase 1.2 では、複数筆記者の仮名の変位を共有モデルで学習し、別の筆記者の見本から未学習の文字を生成しました。実験の結果、比較画像、仮名だけのお礼状、`plotter phase12` の実行手順を掲載しています。[Phase 1.2 の仮名実験](docs/phase1.2.md)

中心軌跡を直接比較した [Phase 1.1 の評価と再実行手順](docs/phase1.1.md) には、保存済みモデルの再評価、線幅なしでの再学習、既知軌跡からの復元実験があります。

ボールペン字の「みかちゃん」での再学習は、[別設定と短報](docs/ballpoint.md) にまとめています。

実データで学習138字、取り置き35字を評価しました。取り置き字の輪郭 IoU は共通の線幅で基準形状 **0.281**、筆画別幾何 **0.305**、ハイブリッド **0.313** でした。検証時に字形を直接参照した当てはめは **0.763** で、形状の転移に改善余地があります。本人の軌跡、筆圧、速度、反復筆記は静的フォントから観測できず、筆順・筆記方向は基準由来です。個体差は字種をまたいだ変位残差から推定しています。[実験結果と失敗例](docs/experiment.md)

```bash
python -m unittest discover -s tests -v
```

自動テストには、TTF・OpenType CFF、筆順・曲線の連続性、取り置きの分離、モデルの保存と読込、フォントなしの生成、3種の出力およびシード再現性を含みます。
