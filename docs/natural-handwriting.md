# 自然で個性のある日本語の手書き

Phase 3.6 · [フェーズ一覧](INDEX.md)

日本語の文章を、文字内の筆順と進行方向を持つ三次Bézierで生成する。可読性、自然さ、スタイル内の一貫性と変動、文章全体の品質、軌跡の構造を順に確認した。筆記者識別率と原稿へのChamfer距離は方式選定から外した。

続く実験では字形と配置を分け、実原稿の行内相関と隣り合う字のインク形状から字配りを調整した。手紙・長文・縦書きで現行を含む方式を比較できる。 [文章の字配りと行のリズム](paragraph-rhythm.md)

## 生成例

**端正（clear）** はKlee Oneに基づく均整のある線。**丸み（round）** はYomogiをもとに曲線を柔らかくし、横にやや広い字形にした。**力強い（brisk）** はYusei Magicをもとに傾きと太さ、長い筆画の先端の細まりを強めた。筆画、部品、字全体の変形と、行内の小さな上下動をシード付きで生成する。線幅は表示用に設計した筆記の強弱。

![同じ短文を端正・丸み・力強い筆致で生成](natural-hand-results/styles.png)

### 長文・縦書き・反復

![漢字・ひらがな・カタカナ・数字・句読点を含む94文字の横書き](natural-hand-results/long.png)

![右から左に列を読む縦書き。長音符とかぎ括弧の向きを変えている](natural-hand-results/vertical.png)

![同じ「春」「の」「ラ」をそれぞれ6回生成した例](natural-hand-results/repeats.png)

### 筆順付き中心軌跡

赤点は各筆画の始点。JSONは順序、ID、方向付き三次Bézier、線幅プロファイルを保存する。印刷用のインクSVGと、編集用の中心線SVGを別々に出力した。筆順はKanjiVGと記号テンプレートに基づく推定。

![短文の中心軌跡と筆画の始点](natural-hand-results/centerlines.png)

[端正の中心線SVG](natural-hand-results/style-clear-center.svg) · [丸みの中心線SVG](natural-hand-results/style-round-center.svg) · [力強いの中心線SVG](natural-hand-results/style-brisk-center.svg) · [縦書きの中心線SVG](natural-hand-results/vertical-center.svg) · [短文の筆順JSON](natural-hand-results/style-clear.json)

## 比較した生成方式

| 方式 | 学習と生成 |
| --- | --- |
| 標準形 | KanjiVGの順序付き中心軌跡 |
| 従来モデル | [前の実験](teacher-retraining.md)で公開したStyleEngineと縦横比補正 |
| 書体の輪郭 | Klee Oneの輪郭を画像に描く視覚対照 |
| 書体ベース | KanjiVGの筆順と書体の骨格を対応づける。適合が低い字は標準軌跡を使用 |
| 統計 | 書体ベースに、複数原稿から学んだ字全体の共分散による変形を追加 |
| 階層 | 統計に、筆画方向別の局所変形と部品の共有変位を追加。端点への変形を減らして接続を保つ |
| 深層 | 同じ原稿から2隠れ層のMLPで筆画の局所変形を回帰。同じ組版・線幅で比較 |

統計・深層の対象はJaWildTextの学習分割に属する4筆記者の486領域・4,510筆画。CC BY-NCの混合データは学習対象から外した。MLPは固定シードで24エポックを実行した。新方式の出力に、従来モデルの筆記者再現の目的は持たせていない。 [JaWildText固定版・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa)

SDTは筆記者単位と文字単位の情報を分けて座標列を生成する。過去の日本語SDT実験では、長い余分な線と文字の組み立てに課題があり、公開チェックポイントの新たな実行や再配布は今回行っていない。FontRNNはオンラインの中国語筆跡を単調アテンション付きRNNで学ぶ。静止日本語画像から抽出した推定筆順でこの学習を代用すると、観測された運筆との違いが混ざる。今回は日本語の同条件比較が可能なMLPを学習し、推定した筆画上に変形を限定した。 [SDT論文](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html) · [プロジェクト内の日本語SDT実験](phase2.7.md) · [FontRNN](https://doi.org/10.1111/cgf.13861)

![標準形、従来モデル、書体、統計・階層・深層を同じ短文で比較](natural-hand-results/methods.png)

## 視覚上の改善と評価

初回生成では、書体全体を同時に中心線へ合わせると、Klee Oneの「で」の濁点が本文の線に近づきすぎた。無声仮名の本文を先に合わせ、その後に濁点・半濁点の隙間を確認する方式に切り替えた。端正の「で」の中心線間隔は3.71→7.62、力強いスタイルの「が」は3.11→7.70。丸みの「で」では間隔が12.36→6.38と縮んだ。離隔は大きいほど良い指標ではないため、位置と見え方も画像で確認した。3種の短文・長文・縦書きのすべてで隣り合う文字の中心線は分離し、三次Bézierの筆画内継ぎ目は測定上0。交差や接続の読みやすさをこれだけで保証することはできない。 [濁点・半濁点の測定](natural-hand-results/marks.csv) · [構造指標](natural-hand-results/structure.csv)

固定書体ベースの反復は平行移動分を除くとほぼ同一だった。階層方式では「春」「の」「ラ」の各6回で筆画上の平均変動は0.79〜1.46単位。点の位置と輪郭が小さく変化し、同一スタイルを維持した。独立した評価原稿145領域に対して、縦横比、斜め方向の形状分布、主軸の強さ、広がり、重心のWasserstein距離を各方式で計測した。階層方式は標準形より斜め方向の分布が近かったが、縦横比は遠かった。これらの形状指標は、自然さを一意に順位づけできる状態にない。 [反復](natural-hand-results/repeats.csv) · [原稿と生成の分布](natural-hand-results/distributions.csv)

### 読めるか

生成候補の選別にOCRは使用していない。評価時に既存のNDLOCR-Liteと、独立したTesseract 5.5.0の日本語モデルを実行した。Tesseractは横書きと縦書きの専用モデルを使う。文字誤り率はNFKCと空白除去後の編集距離／文字数。句読点を除いた値と、別の文を正解にした対照も記録した。

| 原稿・方式 | NDLOCR-Lite | Tesseract |
| --- | ---: | ---: |
| 端正の短文。標準・従来・書体・統計・階層・深層のすべて | 0% | 0% |
| 同文・丸み | 0% | 0% |
| 同文・力強い | 0% | 3.6% |
| 長文・従来モデル | 0% | 6.4% |
| 長文・書体ベース | 0% | 1.1% |
| 長文・階層 | 0% | 2.1% |
| 長文・深層 | 0% | 3.2% |
| 縦書き・丸み | 0% | 7.0% |
| 別の短文・端正 | 0% | 0% |

横書き長文では階層方式が従来方式より誤りを減らし、変動を加えない書体ベースが最も少なかった。独立OCRでは階層長文の「窓」を「宏」、縦書きの「春」を「者」にするなどの読み違いが出た。 [従来モデルの長文](natural-hand-results/long-prior.png) · [書体ベースの長文](natural-hand-results/long-font.png) · [深層方式の長文](natural-hand-results/long-neural.png) · [原稿対照22](natural-hand-results/manuscript-22.png) · [原稿対照63](natural-hand-results/manuscript-63.png)

短文では大半の方式が両OCRで0%となり、自然さの順序を決められなかった。独立の日本語OCRは手書き原稿2行で90〜108%、NDLOCR-Liteも5〜32%の誤りだった。誤った文を正解にした対照を区別することはできたが、実手書きへの適用にはこの差がある。単独のOCRを自然さの判定には使わない。正式な盲検の読みやすさ・自然さ評価は未収集で、掲載画像はそのための比較材料にもなる。 [OCRの出力と編集距離](natural-hand-results/recognition.csv) · [Tesseract日本語モデル](https://github.com/tesseract-ocr/tessdata_best)

### 今回の採否

文章生成の実験用既定は書体ベースに筆画・部品・文字全体の変動を加える階層方式。濁点のつぶれを抑えられ、同じ字の反復を少しずつ変えられるため採用した。深層回帰は比較に残した。短文の認識と形状分布で一貫した優位がなく、全方式の出力に使う理由は十分でない。読みやすさを優先する用途には変動を抑えた書体ベースも用意した。難しい字の自然な連綿、句読点の細い線、縦書きの読み違いは引き続き課題。次の実験では、文字の自然さと文章を読む負荷を分けて目視評価し、鑑賞用の線幅に引きずられないよう中心軌跡も比較する。文章で見える差が小さい場合は、全体の乱れを増やす代わりに、払いと丸みを構造を保って変えられる筆画へ適用する。

## 再生成

KanjiVGは固定版を取得し、リポジトリ内のPhase 2.9の分割済み学習データを使う。書体と評価モデルはコミットとSHA-256を固定して取得する。

    python -m pip install -e '.[phase28]'
    plotter fetch
    python -m plotter.natural_hand --text '春のノート：4月12日。' --style brisk --output runs/natural-hand/example

`--direction vertical`、`--seed`、`--variation`、`--text-file` を指定できる。公開した重みで生成できる。ローカルから学習し直す場合は `python -m plotter.natural_hand.experiment --quick`。実験全体とOCR評価は固定版の[Phase 3.0の原稿](phase3.0.md)を用意し、日本語モデルを使えるTesseractと[既存のNDLOCR-Lite](phase3.1.md)を環境に置いて `python -m plotter.natural_hand.experiment --ocr --ndl` を実行する。

追加テスト4件と、文章のPNG、筆順JSON、インクSVG、中心線SVGの出力を確認した。全体テストは116件を実行し、20件スキップ。旧Kleeチェックポイントの欠落で既存のPhase 2.9テスト1件に初期化エラーが残る。

Klee One、Yomogi、Yusei Magicは各作者のSIL OFL 1.1。KanjiVGの筆画はUlrich Apelと貢献者のCC BY-SA 3.0。 [Klee One](https://github.com/fontworks-fonts/Klee) · [Yomogi](https://github.com/satsuyako/YomogiFont) · [Yusei Magic](https://github.com/tanukifont/YuseiMagic) · [KanjiVG](https://kanjivg.tagaini.net/)
