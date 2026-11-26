# 手書き文章の字配りと行のリズム

Phase 3.7 · [フェーズ一覧](INDEX.md)

実測した筆記座標から字形を組む後続実験では、同じ文章を現行の字形と字配り方式でも生成して比較した。 [実測軌跡を使った生成](observed-handwriting.md)

手紙で、漢字の間に入る仮名を小さめに描き、前後の筆画に合わせて余白を変え、行ごとに傾きと高さを少し変えた。横書きの独立原稿では、生成結果の幾何分布・相関の差が現行方式の 0.823 から 0.625 に縮まった。英数字混じりのメモには認識誤りが残り、縦書きの独立原稿では配置の指標が悪化したため、生成時に明示的に選べる方式として公開した。

## 同一文章の比較

各組の現行方式と改善方式は、元の筆画、筆順、線幅プロファイル、描画倍率を共有する。行を折り返す位置も共通。横方向の行長が異なるのは字形と字間を変えたため。縦書きは各段を右から読む。

![手紙。現行方式が上、balanced が下](paragraph-rhythm-results/letter-comparison.png)

手紙では「ありがとうございました。」の仮名の大きさと行内の高さに差が出る。「午後3時」などの短い並びは字間を保護した。横書きの長文では、仮名の割合が異なる行で余白の密度も変わる。

![94字の横書き。現行方式と balanced](paragraph-rhythm-results/long-comparison.png)

![右から読む縦書き。左が現行方式、右が balanced](paragraph-rhythm-results/vertical-comparison.png)

![英字・数字・カタカナ・記号が混じるメモ。現行方式と balanced](paragraph-rhythm-results/mixed-comparison.png)

![同じ文字を各6回。現行方式と balanced](paragraph-rhythm-results/repeat-comparison.png)

重心の移動を除いた筆画上の点の平均変動は、「春」で1.18から2.21、「の」で1.46から3.35、「ラ」で0.85から1.77に増えた。いずれも1文字の基準幅80単位に対する変動。 [反復の計測](paragraph-rhythm-results/repeats.csv)

`clear` は折れと端点の位置を控えめに変える。`round` は曲線を柔らかくして仮名をやや広げる。`brisk` はせん断と長い筆画の払いを強める。同じスタイルの新旧比較では線幅を固定し、スタイル間では従来の線幅差を引き継いだ。

![clear、round、brisk の3スタイルで同じメモを生成。各スタイルで現行方式と balanced を比較](paragraph-rhythm-results/styles.png)

赤点は筆画の始点。生成例5件で新旧の筆画数が一致し、三次Bézierの区分間の位置のずれはすべて 0。手紙の筆画数は312。文字内の順序と進行方向はKanjiVGと記号テンプレートに由来する。交差点や筆記者が実際にどう運筆したかは静止原稿から確定できない。 [手紙の中心線SVG](paragraph-rhythm-results/letter-balanced-center.svg) · [縦書きの中心線SVG](paragraph-rhythm-results/vertical-balanced-center.svg) · [メモの中心線SVG](paragraph-rhythm-results/mixed-balanced-center.svg) · [メモの座標と筆画順序](paragraph-rhythm-results/mixed-balanced.json)

![線幅を外した軌跡と各筆画の始点](paragraph-rhythm-results/centerlines.png)

## 字形から字配りまで

1. 字の中心を基準に回転とせん断を独立に計算する。仮名、漢字、数字、英字、記号の字面と位置を別に扱い、濁点を含む筆画の配置を保つ。
2. 曲率、折れ、始終点、払いにスタイルごとの変化を加える。接続端や他の筆画に近い点では変形を弱め、曲線の継ぎ目を共有する。
3. 隣接するインク形状を横切る帯ごとに距離を調べて配置する。線幅を含めた離隔の下限を設け、句読点、英数字と日本語の境目、明示的な空白に余裕を残す。
4. 文字サイズ、斜め方向の形状、基準線からの上下位置、光学的字間を相関のある系列としてサンプリングする。行ごとの傾斜、字下げ、行間は実原稿から得た分布で調整する。

![現行方式に、傾き、サイズ、字間、行の揺らぎを順に適用](paragraph-rhythm-results/stages.png)

最初の `compact` は短い仮名が続くと字間が詰まった。次の `full` で光学的字間の下限と記号の余白を広げた。最後の `balanced` は縦書きや英数字の前後で現行配置を一部残し、局所変形も弱めている。手紙の仮名の詰まりは和らいだ。英数字混じりのメモでは「AIの資料」の周辺に詰まりが残った。

![手紙。現行、初期の詰めた字間、余白調整後、英数字の間隔を保護した版](paragraph-rhythm-results/iteration.png)

## 原稿から測定した相関

固定版のJaWildTextをページ単位で分割した。学習13ページ72行、検証4ページ23行、独立評価9ページ41行。筆記者が分割をまたぐ場合がある。転記と行ポリゴンで既存の切り出しを行い、行順のインク座標から特徴を算出した。行内の切り出しが成立しない行は除外した。斜め方向の形状はインク座標の共分散を用いた指標で、各文字の回転角そのものは観測していない。筆順、筆圧、速度も観測していない。 [データと利用条件](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa) · [分割別集計](paragraph-rhythm-results/corpus.csv) · [追加縦書き原稿の固定マニフェスト](paragraph-rhythm-results/vertical-manifest.json)

| 独立原稿 | サイズと基準線からの位置の相関 | サイズと字間の相関 | サイズの1字ラグ | 字間の1字ラグ |
| --- | ---: | ---: | ---: | ---: |
| 横書き36行 | −0.213 | 0.132 | 0.211 | 0.155 |
| 縦書き5行 | 0.109 | 0.086 | 0.004 | −0.006 |

文字種ごとの中央値を引いた後の相関。基準線からの変位の正方向は横書きで下、縦書きで右。横と縦で符号や強さが異なり、縦の独立原稿は1ページなので傾向の再確認が必要。 [特徴の相関とラグ0〜3](paragraph-rhythm-results/correlations.csv)

横書き原稿の評価ページ22と縦書き原稿の評価ページ61の一部。原稿のインク幅と縮尺は資料のまま異なり、行や列の抑揚を目視するための対照。生成結果との数値比較では別に文字列を揃えた。

![実原稿の横書き3行。JaWildText 22](paragraph-rhythm-results/manuscript-horizontal.png)

![実原稿の縦書き5列。JaWildText 61](paragraph-rhythm-results/manuscript-vertical.png)

## モデルと指標の比較

同じ4変数を同時生成する独立標本、正則化したVAR(1)、ガウス過程、1/f型変動、14ユニットの自己回帰GRUを比較した。目的値は各特徴の標準化Wasserstein距離、異なる特徴同士の相関誤差、ラグ1〜3の自己相関誤差の和で、小さいほど原稿の統計に近い。検証分割で横・縦ともGRUを選び、独立評価は各条件6シードで実行した。

| 系列モデル | 横書き 検証 | 横書き 独立評価 | 縦書き 検証 | 縦書き 独立評価 |
| --- | ---: | ---: | ---: | ---: |
| 独立標本 | 0.521 | 0.414 | 0.737 | **0.530** |
| VAR(1) | 0.501 | 0.385 | 0.726 | 0.549 |
| ガウス過程 | 0.822 | 0.679 | 0.893 | 0.919 |
| 1/f型 | 0.546 | 0.435 | 0.706 | 0.651 |
| GRU | **0.441** | **0.320** | **0.653** | 0.636 |

横書きの独立評価ではGRUの自己相関誤差が0.059、VARの0.112より小さい。縦書きでは検証時の改善を再現できなかった。原稿中の字の順序だけをシャッフルすると、分布と同時相関を保ったままラグ誤差が横0.055、縦0.130増えた。過剰変形の系列対照は外れ値率が横・縦とも約44％で、実原稿の横0.9％、縦0％から離れた。 [モデル別の成分と6シード間の標準偏差](paragraph-rhythm-results/models.csv)

評価原稿と同じ文字列を生成できる区間に絞り、横8行190字と縦5列91字でも比較した。原稿側はインク領域、ベクトル方式側は中心線、書体対照は輪郭画像から特徴を得た。描画方法が違うため、書体とベクトルの比較には線幅などの差も含まれる。

| 可視形状の方式 | 横書きの差 | 縦書きの差 |
| --- | ---: | ---: |
| 現行生成 | 0.823 | 0.752 |
| 等間隔 | 1.104 | 0.718 |
| 初期の字間 | **0.488** | 0.753 |
| full | 0.517 | **0.647** |
| balanced | 0.625 | 0.776 |
| 過剰変形 | 0.564 | 0.689 |
| Klee One 書体 | 1.195 | 0.919 |
| Noto Sans CJK 標準書体 | 0.980 | 0.713 |

横書きで過剰変形が `balanced` より原稿に近く出るなど、この指標では視覚上の不自然さを十分に検出できない。最小値だった初期版も手紙では窮屈に見えた。横書きの採否には画像、可読性、筆画の継ぎ目と隣接距離を合わせて使った。書体としての個性と一貫性はスタイル比較で確認した段階で、人によるブラインド評価は未実施。 [文字列を揃えた評価](paragraph-rhythm-results/visible-test.csv) · [各生成例の分位点・自己相関・筆画構造](paragraph-rhythm-results/documents.csv)

![標準書体、手書き書体、等間隔、balanced、過剰変形。書体画像は各書体の線幅で表示](paragraph-rhythm-results/controls.png)

### 読みづらさが残る例

生成時にOCRで候補を選ばず、同じ画像を独立した2系統で認識した。表は記号を含むCER。この3文書は版の調整にも使っており、結果は掲載例に限る。縦書きの `balanced` ではTesseractの誤りが減った。手紙は記号を除くとTesseractでは新旧とも1.3％、NDLOCR-Liteではともに0.0％だった。メモでは `balanced` でも両認識器が「AI」を取り違え、Tesseractでは「資料」にも誤りが残った。人間による読みやすさの順位は未確認。 [認識全文・記号除外CER・入力画像ハッシュ](paragraph-rhythm-results/recognition.csv)

![英数字混じりの失敗例を含む3方式。上から現行、変形を強めた full、balanced](paragraph-rhythm-results/mixed-iteration.png)

| サンプル・評価器 | 現行 | full | balanced |
| --- | ---: | ---: | ---: |
| 手紙・Tesseract | 1.2% | 4.9% | 3.7% |
| 手紙・NDLOCR-Lite | 1.2% | 0.0% | 0.0% |
| 縦書き・Tesseract | 7.0% | 18.6% | 4.7% |
| 縦書き・NDLOCR-Lite | 0.0% | 4.7% | 0.0% |
| メモ・Tesseract | 12.5% | 50.0% | 18.8% |
| メモ・NDLOCR-Lite | 3.1% | 6.2% | 3.1% |

## 先行研究と次の検証

OLHWGの字形生成と配置生成の分離を参照し、既存の日本語の順序付き軌跡に、別に学習した配列モデルを組み合わせた。公開リポジトリには中国語オンライン筆跡向けの配置LSTMの重みがある。リポジトリ内で利用条件を確認できず、日本語の縦書きにも対応範囲が異なるため、今回は日本語の行で小型GRUを学習した。過去の日本語SDT実験で課題となった長い余分な線を避けるため、既存の筆画数を保った。 [OLHWG論文](https://arxiv.org/abs/2410.02309) · [公開コードと配置LSTM](https://github.com/singularityrms/OLHWG/tree/e1bed55e0a664e7ebac3279323419c1b94e75dfb/bonibox_gen) · [日本語SDTの実験](phase2.7.md)

My Text in Your Handwritingを字形と文書全体の配置を統合する先例とし、重心間隔に関する日本語の横書き・縦書き研究をもとに方向別に変動を観測した。認識を利用する近年の評価研究も参照し、OCRと目視、形状統計、中心線の構造を並記した。 [My Text in Your Handwriting](https://doi.org/10.1145/2886099) · [日本語横書きの重心間隔](https://search.ieice.org/bin/summary.php?category=A&id=j80-a_9_1572&lang=J&year=1997) · [日本語縦書きの重心間隔](https://search.ieice.org/bin/summary.php?category=A&id=j82-a_2_294&lang=J&year=1999) · [Rethinking HTG Evaluation](https://arxiv.org/abs/2409.02683)

横書きは形状と字間の組み合わせを試せる `balanced` を公開した。既定方式の変更は見送った。次の比較では縦書きと英数字混じりの手紙を評価用に増やし、文字種の境目で回転・せん断・字間を別々に弱めた版を、文書単位の人の判読と自然さ評価で比べる。縦書きの小標本で優位性を確認できなかった系列モデルを置き換える判断は、その評価後に行う。

## 再現方法

リポジトリのルートで実行する。Python 3.11以上。追加原稿と書体の初回取得にはネットワークが必要。標準書体の対照にNoto Sans CJK、日本語OCRの評価にTesseractと日本語データ、既存NDLOCR-Liteを使った。原稿資料の利用は固定版JaWildTextのApache 2.0、書体はそれぞれのOFL、中心軌跡の構造参照はKanjiVGのCC BY-SAに従う。

```bash
python -m pip install -e '.[phase28]'
python -m pip install onnxruntime==1.23.2 PyYAML ordered-set lxml opencv-python-headless dill tqdm
plotter phase30 prepare --workers 3
plotter phase24 fetch-ocr
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m plotter.rhythm.experiment --workers 4 --ocr --ndl
python -m unittest discover -s tests -p test_rhythm.py -v
```

成果物は `runs/paragraph-rhythm` に出力する。原稿・認識結果はキャッシュできる。既存の文字生成器を用いて、新しい配置だけを選ぶ例。

```bash
python -m plotter.natural_hand --text '春の便りが届きました。4月12日に会いましょう。' \
  --style clear --rhythm balanced --output runs/paragraph-rhythm/example
```

`--direction vertical`、`--seed`、`--rhythm-process ar|gp|pink|gru|iid`、`--rotation`、`--shear`、`--local` を指定できる。配布済みのパラメータで生成する場合はPyTorch不要。生成の出力はPNG、インクSVG、中心線SVG、筆順付きJSON。
