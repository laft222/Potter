# Phase 2.8 漢字を部品から組み立てる

手書き原稿から漢字の部品を集め、部品の書き方と置き方を別々に学ぶ方式を実装した。「謝」の言と射、射の中の身と寸までたどれる。従来の部品組み立てより原稿に近づいたが、全体では従来の階層変位が最も正確だった。14〜17画の小規模な比較では新方式の距離が短くなった。18画以上での改善は確認できていない。既定方式は階層変位とし、新方式はCLIとWebの「漢字の部品」で選べる。

[単純字から複雑字までの6方式](../runs/phase2.8/examples/complexity/comparison.png) · [「謝」の部品分解](../runs/phase2.8/examples/hierarchy.png) · [部品配置の前後](../runs/phase2.8/examples/placement.png) · [手書き原稿と生成線](../runs/phase2.8/examples/heldout-comparison.png) · [複雑な漢字を含む文章](../runs/phase2.8/examples/complex-paragraph/comparison.png) · [同じ礼状の比較](../runs/phase2.8/examples/letter/comparison.png)

## 学習とデータ

- KanjiVGのグループを親子関係ごと読み取り、同じ「木」が複数回出ても筆画番号の異なる部品として保持した。見本の曲線を部品内の座標で保存し、親から見た中心・幅・高さは、左右・上下・囲み、親の大きさ、兄弟との余白や密度を入力とする別の回帰で学んだ。辞書には筆画、部品の密度・余白、元画像の座標、筆記者、信頼度、利用条件を記録した。未知の部品は下位部品や筆画を探し、方式Cでは画数の一致する類似部品も候補にした。観測が足りない場合は階層変位を利用する。[モデル](../runs/phase2.8/model.json.gz) · [部品辞書](../runs/phase2.8/component-dictionary.json.gz) · [原稿画像から推定した学習用曲線](../runs/phase2.8/fit.json.gz) · [部品と元原稿の対応](../runs/phase2.8/examples/component-trace.json)
- JaWildTextの15ページを追加し、公表された行の文字列を文字領域へ割り当て、既存の中心線推定処理を適用した。タブレット等で書かれた文字を画像として使用した。IngCrowdの紙のボールペン原稿には既存OCRとPhase 2.7の評価用切り出し監査を用いた。線と画像骨格の合致、筆画ごとの支持を確認して学習候補を絞った。自動で切り出した学習領域には誤ラベル・部品の欠けが残り得る。筆順・画数はKanjiVGの構造を利用するため、実際の運筆・省略・連筆の再現は検証していない。[JaWildText・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext) · [追加原稿とハッシュ](../runs/phase2.8/sources/manifest.json) · [IngCrowd・CC BY-NC 4.0](https://huggingface.co/datasets/IngCrowd/japanese-handwriting-office-memo/tree/1dc3f80b0ef2845fb48ee2e084d870e3f1f4f30c) · [KanjiVG・CC BY-SA 3.0](https://kanjivg.tagaini.net/)
- 筆記者単位で学習405領域・158字・40人、方式選択47領域・33字・1人、評価158領域・87字・11人に固定した。未知文字の字形は学習から取り置き、既知文字も別の人の原稿で評価した。JaWildTextの評価用123領域は元画像を目視し、誤ラベルや主要部品が切れた20領域を除いた138領域でも再集計した。モデルや選択規則は再集計に合わせて変更していない。ETLは取得条件を確認したが、この実験では利用していない。IngCrowdを含むモデル・辞書・見本は非商用研究用として管理する。[分割](../runs/phase2.8/split.json) · [切り出し確認の記録](../runs/phase2.8/crop-review.json) · [ETL配布条件](https://etlcdb.db.aist.go.jp/download2/)

## 比較結果

画像Chamferは、生成した中心線と原稿の画像骨格を平行移動と等方拡大縮小で揃えて測った。部品形状・部品中心・余白・交差は推定ストロークを参考に算出した。数値は小さいほど参考に近い。

| 方式 | 画像Chamfer・138領域 | 部品形状誤差・138領域 | 新しい交差／字・138領域 | 画像Chamfer・元158領域 |
|---|---:|---:|---:|---:|
| A 階層変位 | **3.979** | **2.473** | **0.101** | **4.214** |
| B Phase 2.7の部品組み立て | 4.430 | 3.120 | 1.304 | 4.710 |
| C 再帰的な部品組み立て | 4.211 | 2.893 | 1.109 | 4.418 |
| D 部品配置を先に決定 | 4.185 | 2.845 | 1.058 | 4.371 |
| E 階層GNN | 4.128 | 2.537 | 0.319 | 4.343 |
| F 部品生成＋構造最適化 | 4.053 | 2.606 | 0.109 | 4.271 |

- Bは部品形状・中心・余白のすべてで誤差が大きかった。親子関係と配置を取り入れたC・Dで部品形状の誤差が下がったが、交差は多かった。Eは文字・部品・筆画を別種のノードとし、親子・余白・重なり・接続・交差を伝播する。Fは部品間の移動を制約付きで解き、離れるべき線と接するべき線を点検した。AからFへの平均の画像Chamfer差は **+0.073**、筆記者単位の再標本化による95%区間は **−0.143〜+0.132**。Fの全体改善は確認できなかった。[方式別](../runs/phase2.8/reviewed-methods.csv) · [全指標と区間](../runs/phase2.8/report.json)
- 目視確認後の14〜17画は8領域でA 3.581、D 3.510、E 3.500、F 3.526。18画以上は6領域でA 3.205、F 3.238。元158領域ではAの部品形状誤差が1〜5画の2.11から18画以上の3.68へ、失われた接続・交差が1字平均0.46から8.29へ増えた。全体の画像距離は画数とともに一貫して増えず、局所形状と接続を別々に測る必要がある。未知文字で全ての部品が既知の45領域はA 4.21・F 4.25、未知部品を含む30領域はA 4.11・F 4.16。取り置き字75領域に対し、教師40・80・158字のDは4.471・4.418・4.304、Aは4.213・4.147・4.168だった。[複雑さ別](../runs/phase2.8/reviewed-complexity.csv) · [学習済み文字・未知文字・未知部品](../runs/phase2.8/coverage-cohorts.csv) · [教師字数別](../runs/phase2.8/budgets.csv) · [文字別](../runs/phase2.8/characters.csv) · [部品別](../runs/phase2.8/components.csv)
- 常用漢字2,136字の全字を分類し、A・Dの筆画を生成して構造を監査した。名前と画数で区別した部品は1,002種類中280種類（28%）、配置つきでは1,742種類中328種類（19%）を観測した。全構成要素が既知の文字は867字。Dの構造差と基準字の筆画密度・接続数の順位相関は0.51・0.69。Aでは0.16・0.19。監査ではA・Dとも画数の欠落0件。ここでの交差・接続の基準はKanjiVGで、全字に手書き原稿があるわけではない。評価者による綺麗さ・自然さ・可読性や本人の筆跡への忠実度は未評価。[全字の構造監査](../runs/phase2.8/joyo-audit.csv) · [網羅率・筆記者別件数](../runs/phase2.8/coverage.json) · [部品と配置別の観測数](../runs/phase2.8/component-observations.csv)

## 先行研究から取り入れた考え方

| 研究 | 今回参照した点と利用条件 |
|---|---|
| LF-Font | 少数見本から部品別のスタイルを学ぶ考え方を参照。出力は字体画像。公式コードのライセンスはMIT相当。 [論文](https://ojs.aaai.org/index.php/AAAI/article/view/16340) · [実装と公開モデル](https://github.com/clovaai/fewshot-font-generation) |
| MX-Font | 固定の部首IDに依存しない局所対応をCの類似部品検索の設計に利用。出力は字体画像。公式コードのライセンスはMIT相当。 [論文](https://openaccess.thecvf.com/content/ICCV2021/html/Park_Multiple_Heads_Are_Better_Than_One_Few-Shot_Font_Generation_With_ICCV_2021_paper.html) · [実装と公開モデル](https://github.com/clovaai/mxfont) |
| VQ-Font | 局所的な形の再利用と字全体の構造を別に扱う考え方を比較。画像モデルの重みは今回導入していない。 [論文](https://ojs.aaai.org/index.php/AAAI/article/download/29577/30970) |
| Stroke2Font | 筆画とベクトルの階層を比較。公式リポジトリはMIT。今回の対象は画像原稿からの中心線推定と転移。 [論文](https://www.mdpi.com/1999-4893/19/3/231) · [実装](https://github.com/aylqs2025/stroke2font) |
| SDA-Font | 画像生成における骨格と局所形状の整合を比較。学習済み重みの再利用条件を確認できなかった。 [論文](https://www.mdpi.com/2073-431X/15/7/411) |
| SDT | 筆記者・文字特徴を分離する座標列生成。公式コードはMIT。Phase 2.7の直接生成比較を保持し、今回の部品組み立てへの組み込みは見送った。 [論文](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html) · [実装と公開モデル](https://github.com/dailenson/SDT) |

## 再実行

リポジトリのルートで実行する。既存の基準とPhase 2.7までのデータ・モデル、Python 3.11以上、PyTorch（CPU可）、Inkscapeが必要。保存済みのモデルを使う場合は `prepare` と `train` を省ける。方式は `--method a|b|c|d|e|f|auto`、縦書きは `--direction vertical`、揺らぎは `--variation`、学習元の指定は `--writer`。運筆をシミュレーションするには `--motion` を付ける。

```bash
python -m pip install -e '.[phase28]'
plotter phase28 prepare
plotter phase28 train
plotter phase28 evaluate
plotter phase28 audit
plotter phase28 gallery
plotter phase28 inspect 謝 --method d
plotter phase28 generate '謹んで御礼申し上げます。' --method f --variation 0.35 --motion
python -m unittest discover -s tests -v
plotter phase22 serve
```

起動したコンピューターのブラウザから `http://127.0.0.1:8765/#kanji-parts` を開く。一字の比較では構成要素を選ぶと、対応する線、親の中での位置、観測数、参照した原稿の切り出しを確認できる。文章は横書き・縦書きで生成でき、SVG・JSON・PNGに保存できる。単一部品の強調色は構造表示専用で、生成した文章と書き出しは白背景・黒一色・一定線幅。[Web画面の見本](../runs/phase2.8/examples/web.png) · [設定](../phase28.toml) · [テスト結果](../runs/phase2.8/tests.log) · [互換性の確認に使った過去成果物のハッシュ](../runs/phase2.8/legacy-sha256.txt)
