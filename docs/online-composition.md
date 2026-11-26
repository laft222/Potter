# 実測座標と筆記動画から日本語の文章を組む

Phase 3.9 · [フェーズ一覧](INDEX.md)

同じ実測の反復から代表字形を選び、省力化まで比較した後続実験も公開している。 [揺らぎのない基本書体と評価](mature-hand.md)

前回の実測辞書では、判読を助ける補完を強めると、英数字を含むメモの全28字が従来字形に戻った。今回はひらがなの実測を462件に増やし、英数字の実測座標と漢字の筆記動画を追加した。メモでは28字中11字を実測から、7字を動画から作った。既存の行配置に置いた新方式は、独立に用意した3文書でNDLOCR-Liteの文字誤り率が0〜2.9％だった。Tesseractでは現行方式との可読性の差が残った。

![短文。上から現行方式、前回の実測辞書と補完、追加軌跡を用いた方式](online-composition-results/observed-line-comparison.png)

## 同じ文章での比較

各図の生成部分は固定線幅3.9、共通座標枠、同じ描画倍率0.70で表示した。上段の「現行」は前回の字形・行配置方式、中段は前回の実測候補を補完して描く方式、下段は今回の実測・復元座標を使う方式。縦書きは左から同じ順で、それぞれ右の列から読む。

![手紙。上から現行、前回の実測と補完、今回の生成](online-composition-results/letter-comparison.png)

![94字の横書き。同一文章・線幅・縮尺](online-composition-results/long-comparison.png)

![仮名が続く文章。実測字形のある箇所の曲線や折れを比較](online-composition-results/kana-comparison.png)

![複雑な漢字。練・議・機などの画線と並びを比較](online-composition-results/complex-comparison.png)

![縦書きの比較。各文は右から読む](online-composition-results/vertical-comparison.png)

![英数字混じりのメモ。新方式ではA・I・B・3の運筆を実測から再描画](online-composition-results/mixed-comparison.png)

![反復文字。候補の異なる駅・の・練を比較](online-composition-results/repeat-comparison.png)

「駅」「近」「水」の字形の違いは、Tegakiの二人の実測筆記に由来する。匿名の仮名と、筆記者IDのない動画は別の出典。英数字は一つの文書で同じUJI筆記者の座標を使う。日本語・英数字をまたいで一人が書いた記録は得られていない。

![Tegakiの二つの筆記者条件。同じ文の「駅」「近」「水」「練」などで実測軌跡の違いが見える](online-composition-results/writer-styles.png)

![ベクトルの中心軌跡。赤点は筆画の始点](online-composition-results/centerlines.png)

[短文の中心線SVG](online-composition-results/observed-line-expanded-center.svg) · [縦書きの中心線SVG](online-composition-results/vertical-expanded-center.svg) · [筆画順・進行方向・出典付きの短文JSON](online-composition-results/observed-line-expanded.json)

### 原稿との比較

JaWildTextの取り置き原稿と、その転記から生成した文章。生成結果の線幅と縮尺を揃えた。原稿の線幅・字配りは原画像に由来する。 [JaWildText固定版・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa)

![取り置き横書き原稿と同一転記の現行・今回の生成](online-composition-results/manuscript-horizontal.png)

![取り置き縦書き原稿と同一転記の現行・今回の生成](online-composition-results/manuscript-vertical.png)

## 収集データと扱い

| 出典 | 使った記録 | 区分 |
| --- | --- | --- |
| Tegaki Lab | 2筆記者×50漢字×5回。学習300、検証100、評価100 | 実測XYと画順 |
| Handwritten Stroke LOD | ひらがな46種462件。学習335、検証54、評価73。前回の分割を維持 | 実測XYと画順。匿名記録同士の筆記者の一致は分からない |
| UJI Pen Characters v2 | ASCII英字52種と数字10種。公開の筆記者分割で学習側4,960件、評価側2,480件 | 実測XYと画順。文書のラテン字に学習側の一人を選ぶ。評価側の座標は選択に使っていない |
| Kanji alive | 1,235本を処理し、1,092字の復元を採用 | 手書き動画と各筆画終了時の図から推定した中心線・方向 |
| Tomoe・KanjiVG | 観測・復元データのない字、記号、濁点、部品の枠を補う | 作成済みの順序付き形状。今回の実測件数に含めていない |

Stroke LODを公開の文字別エクスポートで取得し直した。追加スナップショットにはCC BY 4.0の出典IDとXYを収録し、利用しない付帯属性を省いた。再取得した観測は内容が同じIDを除き、前回の評価記録は学習に移していない。UJIは公開の学習筆記者を字面の構造で順位づけし、新方式の筆記者条件ごとに一人を固定した。新方式に利用した素材は、TegakiがGPL v2、Stroke LOD・UJI・Kanji aliveがCC BY 4.0、Tomoeが選択可能なCC BY 4.0、KanjiVGがCC BY-SA 3.0。HANDSの配布条件と有料データの扱いは前回の調査を引き継いだ。 [Tegaki Lab固定版](https://github.com/tegaki/tegaki/tree/7a74e442c4130cccc226a7e7c2b683ac94c0cccb/tegaki-lab) · [Stroke LOD](https://strokelod.watneru.com/export) · [追加の公開XY](online-composition-results/strokelod-additions.json) · [UJI Pen Characters v2](https://doi.org/10.24432/C5FG8S) · [Kanji alive固定版と利用条件](https://github.com/kanjialive/kanji-data-media/tree/e1e24d39fc43e839948a8c7e99743b0994dedad5) · [前回のデータ監査](observed-handwriting.md)

### 動画で筆順・進行方向を補う

筆画ごとの累積画像を差し引き、動画で新しいインクが現れた順を使って画の向きを決める。すでに見えていたインクの縁を除く処理を追加したところ、試行26字の採用が9字から21字になった。全体の1,092採用字では、復元線を描いた画素の近くに最終フレームのインクがある率の中央値は99.97％、復元線が元インクを覆う率の中央値は95.65％。それぞれ2画素と3画素の許容を使い、画素幅の異なる資料を比較した。長い欠落区間の補間やフレーム順の逆転があった字は除外した。採用した字にも方向の時間差が小さい58画があり、向きは映像に基づく推定。タブレットの生の時刻・筆圧は含まない。 [改良前の26字](online-composition-results/video-audit-before.csv) · [実装後の1,235字](online-composition-results/video-audit.csv)

![動画の途中・最後・復元中心線。字と電は採用し、春は交差をまたぐ推定区間が長く除外](online-composition-results/video-audit-preview.png)

## 生成方式と比較

- **辞書と独立した組版**。実測候補の構造を粗い字面分布で確認し、同字の候補の反復と前の筆画との位置関係を考慮して行を選ぶ。字形を先に決め、既存の行配置から原点と字面の大きさだけを受け取る。配置する際は平行移動と等方拡縮を行う。
- **部品を使う筆画転移**。図形のない漢字では他の文字に含まれる同一部品を取り出し、部品全体を同じ筆記者の実測で置き換える。KanjiVGから借りるのは部品名、画の所属、部品を置く位置。複雑漢字の例30字では3字に使用した。対象字自身をドナーから外した比較では、Tegaki 100記録中62件で部品を転移できた。そのうち60件が画数一致。進行方向の誤差が100度を超える画が4画あり、単独で読める字形が保てるかは追加の確認が要る。
- **座標とペンリフトを直接予測するTransformer**。96字種、635実測記録、検証154記録でCPU学習した。各筆画の11点と最後の筆画位置を出す。前回のGRUに比べ、同じTegaki評価100字で画数一致は68字から100字、画数一致字で画順を揃えた方向誤差の中央値は17.53度から7.10度。辞書では4.94度。仮名の取り置き73件では辞書・Transformerともに72件が画数一致。文字ラベルが学習済みの条件で、未知文字や行単位の筆順予測は評価していない。仮名文のTesseract誤り率は辞書系17.1％に対してTransformer 42.9％で、文章の主方式には採用していない。 [軌跡評価](online-composition-results/held-pen.csv) · [学習結果](online-composition-results/transformer.json)

![同じ仮名文。上が選んだ実測候補、下がTransformerによる直接生成](online-composition-results/neural-comparison.png)

並べ方の比較では、同じ仮名の実測字形で光学的な字間から既存配置の字枠に変えると、Tesseractの文字誤り率は34.3％から17.1％になった。短文と英数字では逆方向の差が出た。代表生成11文書の新方式ではBézier区分の最大継ぎ目誤差は0で、隣の中心線との最小間隔は6.43単位。折れ、交差、急な折り返しは個別に残り、物理装置の動作を検証した値ではない。 [出典別・文書別・方式別の集計](online-composition-results/documents.csv)

![同じ仮名字形。上が光学的な字間、下が共通の行配置](online-composition-results/layout-ablation.png)

英字の `I` は元の字枠に合わせると縦画まで小さくなった。両隣の中心までの距離を使って字面を収める `cells` では、同じ実測軌跡の縦画を長く保てた。同じ枠で比べた英数字メモのTesseractの誤り率は35.7％から21.4％。NDLOCR-Liteはどちらも3.6％だったが、従来の枠で起きた `AI` → `A1` の誤りは解消し、残った1件は句点だった。仮名文のTesseractは20.0％のまま。独立縦書きでは35.3％から29.4％になった。4文書の試行に基づき選択式で公開する。 [字枠実験の評価](online-composition-results/cell-recognition.csv) · [画線の間隔と出典](online-composition-results/cell-documents.csv)

![同じ英数字の実測軌跡。上は従来の字面枠、下は隣との空きで収めた版](online-composition-results/cell-mixed.png)

### 可読性と自然さ

二つのOCRを生成とは独立に実行し、あらかじめ用意した文を基準に句読点を含む文字誤り率を出した。表の「独立」は途中の比較に使った前回の文例と異なる3文書。仮名文の指標は手法を調整するための参考値。人による自然さは別の評価が必要。

| 文書 | NDLOCR-Lite 現行 / 今回 | Tesseract 現行 / 今回 |
| --- | ---: | ---: |
| 短文 | 0.0 / 0.0％ | 0.0 / 45.0％ |
| 仮名 | 0.0 / 0.0％ | 5.7 / 17.1％ |
| 複雑な漢字 | 3.3 / 3.3％ | 10.0 / 36.7％ |
| 英数字 | 3.6 / 3.6％ | 7.1 / 39.3％ |
| 独立メモ | 0.0 / 2.7％ | 0.0 / 27.0％ |
| 独立手紙 | 0.0 / 0.0％ | 5.7 / 25.7％ |
| 独立縦書き | 0.0 / 2.9％ | 5.9 / 35.3％ |

NDLOCR-Liteは独立メモの「ノート」を「ソート」、独立縦書きの閉じかぎ括弧を「し」と読んだ。前回の原稿・手書きフォント・過剰変形・無秩序な混合の対照では、実筆記をTesseractが強く誤認識した。今回は画像・出典・軌跡の継ぎ目・文単位の両認識結果を併記し、自然さを単独のスコアで順位づけなかった。人によるブラインド評価は未収集。 [全認識出力と入力画像ハッシュ](online-composition-results/recognition.csv) · [前回の対照と選好評価の仕組み](observed-hand-preferences.md)

![独立メモ。新方式でノとソの誤認識が残った](online-composition-results/held-note-comparison.png)

![独立手紙。NDLOCR-Liteでは同じ本文が読めた](online-composition-results/held-letter-comparison.png)

![独立縦書き。閉じかぎ括弧の読みに課題が残った](online-composition-results/held-column-comparison.png)

## 公開モデルの追加実行

DiffInkの公開チェックポイントInkVAEをCPUに読み込み、取り置き漢字6字とひらがな3字の入力軌跡を再構成した。最も確率の高い混合成分を選ぶ簡易デコードで画数一致は5/9、4字には早すぎる終了イベントが出た。再構成は元のXYとペン状態を入力する実験。公開語彙2,648項目にひらがな・カタカナの文字は含まれず、この比較の日本語文11件で全文を渡せる例は0件だった。文章を出すDiTはGPU構成で約2.71 GBの重みが公開されている。今回のCPU検証はVAEまで。CASIAの学術利用条件を継承する重みはローカルの研究実行に使い、公開成果物には測定値を掲載した。 [DiffInk論文](https://arxiv.org/abs/2509.23624) · [ソースと重みの条件](https://github.com/awei669/DiffInk/tree/65055545fbef5e22fbee0811a1ef3855ca242c22) · [CASIA利用条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html) · [重みと語彙の確認](online-composition-results/diffink-audit.json) · [文別の語彙表](online-composition-results/diffink-vocabulary.csv) · [VAEの実測値](online-composition-results/diffink-vae.csv)

日本語SDTのCPU実行、CASHGの公開設定、FontRNNのデータ、Sigma-Lognormalの単一速度パルス、日本語DPOの選好学習については前回の比較を参照できる。CASHG、FontRNN、日本語DPOの日本語文章を用いた実行比較は未達。 [公開研究の実行条件と前回の比較](observed-handwriting.md#公開モデルを使った検証)

## 再現

リポジトリのルートで実行する。OpenCVで動画を復号し、CairoSVGで各画の図を読み込む。CPUで実行できる。固定版データは初回に取得する。独立原稿の比較にはPhase 3.0の準備が要る。

```bash
python -m pip install -e '.[online,phase28]'
plotter phase30 prepare --workers 3
python -m plotter.observed_hand.video --workers 4
python -m plotter.observed_hand.online_study --train
python -m plotter.observed_hand.online_study --cell-trial
python -m plotter.observed_hand.composition --text '駅の近くへ。水を飲んでから、旅に出よう。' \
  --style native --mode expanded --output runs/online-composition/example
python -m unittest discover -s tests -p test_online_composition.py -v
```

生成モードは `expanded`、`cells`、`optical`、`transformer`。PNG・インクSVG・中心線SVG・出典付きJSONを出力する。研究の認識比較は既存TesseractとNDLOCR-Liteを用意し `python -m plotter.observed_hand.online_study --ndl`。DiffInkの実行は固定版コードと公開の `vae_epoch_100.pt`、`All_zi.json` を指定する。ハッシュは実行時に照合する。 [NDLOCR-Liteの準備](phase3.1.md)

```bash
python -m plotter.observed_hand.diffink_audit --source /path/to/DiffInk \
  --weights /path/to/vae_epoch_100.pt --vocabulary /path/to/All_zi.json
```

実測と動画の筆致が分かる文章を生成できた。実測不足の片仮名、複数文字を同じ筆記者が書いたときのつながり、二つの認識器の結果が大きく異なる文書が残る。次に効くデータは、同じ筆記者が片仮名と英数字を含む文章を書いた順序付きXYである。人の判読と自然さの比較は、これまで使っていない文書で分けて行う。
