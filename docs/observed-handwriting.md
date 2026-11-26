# 実測した筆記軌跡から日本語の文章を生成する

Phase 3.8 · [フェーズ一覧](INDEX.md)

後続実験では、実測ひらがな・英数字を追加し、漢字の筆記動画からも画線を復元した。独立の手紙・縦書きを含む比較を掲載した。 [実測座標と筆記動画から文章を組む](online-composition.md)

「駅の近くへ。水を飲んでから、旅に出よう。」の20字中12字に、実際に書かれた座標列を使った。選択した筆記者を変えると、「駅」の右側の運びや「近」のしんにょうの終点が変わる。実測字では筆画の数・順序・進行方向を記録から引き継ぐ。字形辞書、筆画を組み直す方法、座標とペン状態を直接生成する方法を比較した。

![横書きの一例。従来の字形と字配り、実測辞書、実測辞書と筆画転移の順](observed-hand-results/observed-line-comparison.png)

![同じ文章を、別々の筆記者の観測から生成。違いが明瞭なのは実測字形のある漢字](observed-hand-results/styles.png)

![色付きの軌跡。赤点は各筆画の始点](observed-hand-results/centerlines.png)

同じ文章の比較には、固定線幅3.9、漢字の目安80単位、共通の描画倍率0.70を使った。字配りによる行長の違いが見えるように、各ペアで同じ座標枠に置いた。中心線SVGは座標の進行方向を保持する。JSONには文字ごとの出典と、筆画ごとの順序、曲線、転移元が入る。 [短文の中心軌跡](observed-hand-results/observed-line-hybrid-center.svg) · [縦書きの中心軌跡](observed-hand-results/vertical-hybrid-center.svg) · [短文の順序付き座標](observed-hand-results/observed-line-hybrid.json)

## 文章の比較

![手紙。上から現行の字形と字配り、実測辞書、辞書と筆画転移](observed-hand-results/letter-comparison.png)

![94字の横書き。上から現行の字形と字配り、実測辞書、辞書と筆画転移](observed-hand-results/long-comparison.png)

![仮名の連続。同じ線幅で字形と字配りを比較](observed-hand-results/kana-comparison.png)

![複雑な漢字。筆画が密な部分の形やつぶれ方を比較](observed-hand-results/complex-comparison.png)

![縦書き。左から現行の字形と字配り、実測辞書、辞書と筆画転移。各段は右の列から読む](observed-hand-results/vertical-comparison.png)

![英数字混じりのメモ。実測の英字はなく、日本語部分の一部に筆記座標を使用](observed-hand-results/mixed-comparison.png)

![「駅」「の」「練」の反復。利用できる筆記候補の形の違いを比較](observed-hand-results/repeat-comparison.png)

### 原稿と対照

JaWildTextの評価用ページ22から1行を取り、同じ転記を2方式で生成した。原稿の線幅は原画像に由来する。同一縮尺・線幅の比較条件は下2段に適用した。

![上が手書き原稿の1行、下2段が同じ文の現行生成と実測ベース生成](observed-hand-results/held-manuscript.png)

次の図の最上段はTegakiの評価セッションで個別に記録された字を同じ文字枠に置いたもの。元から一続きで書かれた文ではない。手書き書体Klee Oneの輪郭、現行方式、過剰変形、筆記者を無秩序に混ぜた方式、筆記者を選んだ実測辞書、GRUで直接生成した座標を同じ文字列で比較した。

![実筆記、Klee One、現行、過剰変形、筆記者混合、選択した筆記者、直接生成の比較](observed-hand-results/controls.png)

## データと利用条件

| データ | 取得・用途 | 利用条件と制約 |
| --- | --- | --- |
| Tegaki Lab | 2筆記者×50漢字×5回のXYと筆画区切り。学習300、検証100、独立評価100。学習・検証・評価は筆記回で分離 | パッケージのGPL v2。日本語母語話者の記録と日本語学習者の記録を個別に扱う。文章の字間、時刻、筆圧はこの記録から得ていない |
| Handwritten Stroke LOD | 公開エクスポート100記録・ひらがな37種。学習62、検証11、取り置き27。筆記者IDは公開項目にない | CC BY 4.0。再現用スナップショットには出典IDと順序付きXYだけを保存。取り置きは記録単位であり筆記者独立は確認できない |
| Tomoe | Hiroyuki Komatsuの順序付き座標3,009字種。観測不足を補うテンプレート | CC BY 4.0を選択。元作者が公開した筆画座標で、採録手段や反復筆記の観測は確認できない |
| HANDS-kuchibue、nakayosi、kondate | 収録内容と利用手続を確認。kuchibue縮小版も申請方式。kondateは文章・数式等の筆記を収録 | 申請・利用範囲・再配布条件があり、kondateは使用料も明記。今回の公開成果物の学習・比較に含めていない |

元の形状を寄せて描く際は平行移動と等方拡縮を行い、同じ位置で続く点を整理して区分三次Bézierで補間した。書いた順序を使えるのは実測した文字の内部。文字間と行間は生成器が置いた。実測のペン圧や連綿の速度は出力していない。追加した濁点などの出典も区別する。 [Tegaki Lab 固定版とCOPYING](https://github.com/tegaki/tegaki/tree/7a74e442c4130cccc226a7e7c2b683ac94c0cccb/tegaki-lab) · [Handwritten Stroke LODとCC BY 4.0](https://strokelod.watneru.com/export) · [配布XYの変更済みスナップショット](observed-hand-results/strokelod-xy.json) · [Hiroyuki Komatsuのtomoe_data](https://github.com/hiroyuki-komatsu/tomoe_data/tree/eb972ca751cc6c2dc6c7250a8ce29f08975876e4) · [HANDS配布案内](https://web.tuat.ac.jp/~nakagawa/database/index.html) · [Kondate利用条件](https://web.tuat.ac.jp/~nakagawa/database/en/kondate_proc.html) · [集計](observed-hand-results/corpus.csv)

KanjiVGはCC BY-SA 3.0。該当する補完軌跡とその変更に適用する。固定版JaWildTextの比較原稿はApache 2.0、Klee OneはSIL OFL。画像と座標の各部分にはそれぞれの出典を適用する。 [KanjiVG](https://github.com/KanjiVG/kanjivg) · [JaWildText固定版](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa) · [Klee One](https://github.com/fontworks-fonts/Klee)

## 生成と評価

| 方式 | 実行した処理 |
| --- | --- |
| A 実測辞書 | 選んだTegaki筆記者の候補から、前の筆画の終点との位置関係、候補の形、同じ見本の連続を考慮して行を組む。個人を特定できない仮名は別の出典として扱い、記録がない字はTomoe、補助テンプレートの順で埋めた |
| B 筆記動作 | 学習記録を筆画の始終点を基準にした座標系で比較し、別の文字から形と向きが近い筆画の内部経路を移した。短い点、閉路、対応の弱い筆画は元の形を使う |
| A＋B 選択転移 | 実測字形は辞書の形を保ち、観測のない字の候補に限って近い実測筆画を適用する。短文では77画のうち25画を転移した |
| C 直接GRU | 文字と筆記者に別の埋め込みを与え、2層GRUでXYと、書き続ける・離す・終了の3状態を予測。学習300字、検証100字、CPUで110エポックを試し、検証損失で108エポックを選んだ |
| 補完を絞った比較 | 字面全体の粗いインク分布で、極端に違う候補を除く。残った実測候補は座標を保持する。候補が尽きた字は従来の書体適合軌跡を使い、濁点が未観測の仮名には基準から点だけを補う |

字間を詰めた仮名では文字が連結したように見える箇所があった。同じ辞書と候補選択で字間だけを見直し、一番近い筆画の間と字面に余白を確保した。仮名の掲載例ではTesseractの文字誤り率が62.9％から37.1％に下がった。変形前から記録にあるくずれや、濁点などの小さい筆画には課題が残る。

![仮名の同一字形で比較。上が最初の字間、下が筆画の離隔を広げた後](observed-hand-results/spacing-iteration.png)

Tegakiの別筆記回100字では、AとBは全字で観測画数が一致し、順序を揃えた始終点方向の誤差の中央値は5.53度。Cは全字で終了イベントを生成したが、画数一致は68字、画数が合った字で方向誤差中央値17.53度。Cで学習していない文字には辞書が使われ、実測短文20字のうちCの出力は4字だった。別筆記回の画数が一致しても、それだけで人間らしさや字の正しさは判定できない。 [取り置き筆記の測定](observed-hand-results/held-strokes.csv) · [直接生成が使われた範囲](observed-hand-results/direct-line-coverage.json)

![同じ文章で辞書と直接GRUを比較。GRUが使える文字は4字](observed-hand-results/direct-line-comparison.png)

各方式のBézierの継ぎ目の位置誤差は0。新方式は短文で文字間の最近接中心線間隔が8.45単位、線幅は3.9単位だった。筆画内で急に向きが変わる割合、静止に近い画、画数、最近接距離を別々に記録した。静止点の少なさやカーブの滑らかさは、折れ・はねが正しいことを保証しない。機器の運動試験に相当する評価は含めていない。 [文書別の品質と出典集計](observed-hand-results/documents.csv)

### 読みやすさと自然さ

生成時の候補選びにOCRを使わず、TesseractとNDLOCR-Liteで画像を別々に読んだ。表は同一条件の画像で記号も含めたCER。比較例は調整にも使ったため、数値は掲載例の結果。Tesseractでは字形辞書と選択転移による可読性の低下が広く現れ、NDLOCR-Liteでは差が小さかった。複雑な漢字を含む例ではTesseractが1行の大部分を取りこぼした。

| 掲載例・認識器 | 現行＋字配り | A 辞書 | A＋B 選択転移 |
| --- | ---: | ---: | ---: |
| 短文・Tesseract | 0.0% | 30.0% | 45.0% |
| 短文・NDLOCR-Lite | 0.0% | 15.0% | 0.0% |
| 仮名・Tesseract | 8.6% | 57.1% | 42.9% |
| 仮名・NDLOCR-Lite | 0.0% | 11.4% | 5.7% |
| 英数字・Tesseract | 7.1% | 32.1% | 60.7% |
| 英数字・NDLOCR-Lite | 3.6% | 3.6% | 3.6% |

Tesseractは輪郭Klee Oneの8字を全て読めた一方、実際の評価用筆記を並べた8字は87.5％の誤り、過剰変形した同じ並びは50.0％だった。この順位から自然さは決められない。字形の個性は別筆記者の画像、反復の変動は同字の候補、文章のまとまりは行全体の比較で点検した。ブラインド選好は未収集。集計は軸別の得票を入力でき、得票した方式は生成CLIから選択できる。 [OCR全文と入力画像ハッシュ](observed-hand-results/recognition.csv) · [ブラインド比較](observed-hand-preferences.md)

### 実測字形と補完の両立

同じ文書の同じ座標枠で補完を強めた版を再比較した。短文のTesseract誤り率は40.0％から20.0％、複雑な漢字の例は76.7％から26.7％に下がった。短文のNDLOCR-Liteは5.0％から0.0％。その代わり、短文で使えた実測の字形は12字から7字に減り、1字には実測の仮名に濁点だけを補った。英数字混じりでは全28字が従来の補完に戻り、新方式の優位を示せなかった。行画像の座標枠や字間が変わると認識結果も変わるため、上表とは別の比較として集計した。

![短文。上が実測字形を優先した版、下が補完を強めた版](observed-hand-results/guarded-observed-line.png)

![仮名。実測の線と濁点の補完を組み合わせた例](observed-hand-results/guarded-kana.png)

![複雑な漢字。補完すると判読しやすくなる一方、字形の個性が減る例](observed-hand-results/guarded-complex.png)

実測字形を使った箇所には異なる筆致が現れた。普通の長文でその筆致を保ちながら現行と同程度に読める段階には届かなかった。次の比較では、字形だけを増やすよりも、同じ筆記者による全文のXY・ペン状態・時刻があるデータを優先する。候補の選別には字単位の比較、採否には未使用の文書による人の判読と自然さの比較を用いる。 [補完方式の出典別集計](observed-hand-results/guarded-documents.csv) · [補完方式の認識結果](observed-hand-results/guarded-recognition.csv)

## 公開モデルを使った検証

| 研究 | 実行、適用範囲、制約 |
| --- | --- |
| SDT | 日本語チェックポイントをCPUで実行。実測筆記を描いた各14枚を筆記者条件とし、各10字の座標とペン状態を出力。20字中19字で終了、Tegakiで画数を比較できる12字は一致0字。10字の処理は約31秒と76秒。短い線の脱落と過長線を画像で確認した |
| DiffInk | MIT版コードのInkVAEに実測「漢」の座標差分と3状態を入力。CPUで入力 (1×5×144) →潜在 (1×384×18) →出力 (1×123×144) を確認した。未学習の重みでの入出力検証。公開学習済み重みはCASIA由来の利用条件を継承し、公開例の適用対象は英語・中国語。公開構成のDiTにはCUDA固定箇所があり、日本語の行生成と品質は未検証 |
| CASHG / BoundInk | 文字境界をまたぐ文脈を学習する英語・中国語のオンライン方式。公開コードと学習設定を確認。READMEの再開先はローカルのチェックポイント。日本語用の学習済みモデルと実行に必要な利用条件を確認できず、生成比較には使っていない |
| FontRNN | 中国語の順序付き点列を単調アテンションRNNで生成。公開リポジトリは学習手順と研究用フォントデータを提供し、配布データには商用不可の記載がある。日本語重みは確認できず、この環境では実行していない |
| Sigma-Lognormal | 単一の対数正規速度パルスを使い、同じ軌跡の時間割当をCPUで比較。等速比のピークは2.00倍。時刻付きの学習例が必要なため、重なる複数パルスの推定と実運動の再現は未検証 |
| 日本語DPO | 日本語4スタイルの画像に対する人の選好を学習する研究。実行可能な公表済み重みは確認できなかった。画像の生成方式なので、筆順・中心線に適用するには別のモデルが必要。本実装は文書ペアの選好記録と選択への反映を実行可能にした |

![日本語SDTのCPU出力と辞書の同じ文字列。画数の欠落や長く伸びた線を確認できる](observed-hand-results/sdt-comparison.png)

[SDT](https://github.com/dailenson/SDT) · [SDTの実行時間](observed-hand-results/sdt-runtime.json) · [字別のペン状態](observed-hand-results/sdt.csv) · [DiffInk論文](https://arxiv.org/abs/2509.23624) · [DiffInk固定版](https://github.com/awei669/DiffInk/tree/65055545fbef5e22fbee0811a1ef3855ca242c22) · [DiffInk入出力](observed-hand-results/diffink-smoke.json) · [BoundInk論文](https://arxiv.org/abs/2604.02103) · [BoundInkコード](https://github.com/jinsu0000/cashg-official) · [FontRNNコードと配布条件](https://github.com/ShusenTang/FontRNN) · [Sigma-Lognormal研究](https://www.sciencedirect.com/science/article/pii/S0167865512001924) · [速度パルスの測定](observed-hand-results/lognormal.json) · [日本語DPO論文](https://arxiv.org/abs/2610.14743)

## 再現

リポジトリのルートで実行する。実測辞書と転移はNumPy/SciPyで生成できる。再学習にはPyTorchを使う。最初の実行で固定版の座標データを取得する。実原稿の比較には `plotter phase30 prepare --workers 3` で用意した評価用画像を使う。

```bash
python -m pip install -e '.[phase28]'
plotter phase30 prepare --workers 3
python -m plotter.observed_hand --text '駅の近くへ。水を飲んでから、旅に出よう。' \
  --style native --method hybrid --output runs/observed-hand/example
python -m plotter.observed_hand.study --retrain
python -m plotter.observed_hand.study --guarded-trial
python -m unittest discover -s tests -p test_observed_hand.py -v
```

生成はPNG・インクSVG・中心線SVG・順序付きJSONを出力する。`--direction vertical`、`--style learner`、`--method dictionary|motion|hybrid|direct|guarded` で切り替える。 `--ocr` はTesseractで評価し、`--ndl` を使う場合はNDLOCR-Liteの依存と固定版を用意する。SDTの追加検証にはPyTorchと対応するTorchVision、einops、日本語Noto Sans CJKを用意して `python -m plotter.observed_hand.external --sdt`。DiffInk固定版を展開して `--diffink-source` に渡すとInkVAEの検証を再実行できる。 [NDLOCR-Liteの環境](phase3.1.md)
