# 反復筆記から作る、揺らぎのない基本書体

Phase 3.10 · [フェーズ一覧](INDEX.md)

基本字形から設計し直し、未設計字への展開と文章生成を評価した後続実験を公開した。 [基本書体の設計と学習](designed-hand.md)

実測から選んだ基本字形に、複数の文字に共通する運筆と、字形を守る制約付きの軌跡最適化を加えた。指定の四文を揺らぎなしで生成し、仮名の連続、手紙、日常メモ、未使用の文章3件でも比較した。単字の取り置き122件では画数を維持し、弧長上の細かな屈曲を表す指標が約21％下がった。文章では読み誤りが増えた例があり、熟練の日常筆記と同等の品質は確認できていない。この方式は選択式で使える。

![揺らぎなし・共通字枠で「ありがとうございました。」「いつもお世話になっております。」「またお会いできることを楽しみにしています。」「これからもよろしくお願いします。」](mature-hand-results/layout-target-cells.png)

[中心軌跡SVG](mature-hand-results/zero-style-cells-center.svg) · [線幅付きSVG](mature-hand-results/zero-style-cells.svg) · [筆順・進行方向・軌跡の出典を含むJSON](mature-hand-results/zero-style-cells.json) · [光学配置の画像](mature-hand-results/zero-style.png)

![共通字枠に置いた四文の中心軌跡。赤点は各画の始点](mature-hand-results/zero-style-cells-center.png)

## 元の筆記から文章まで

1. **元の筆記。** 学習分割の最初の実測を比較用に置く。実測のない文字は、前回の方式で選べる復元・補完字形を使う。
2. **基本形。** 頻出の画数に絞り、画順を揃えた形状距離と、書体の筆記習慣への近さから反復の代表を選ぶ。代表に採用するのは一回の観測。既知の同じ筆記者の記録がある漢字では実測枠に対する文字固有の大きさを保持する。拡縮は等方で、字形の縦横比、傾き、内部余白が残る。
3. **筆記習慣。** 同じ筆記者の1,262筆画から、横・縦画、左右の払い、折れ、はね、弧の7種類を推定した。横画340例、縦画152例、左右の払い152・169例、折れ236例、はね187例、弧26例。接触近傍を固定し、筆画の向きと反りを共通の運筆へ少量だけ寄せる。同定済み筆記者では閉路に分類した画が1例、点が6例だった。これらの共通運筆は学習していない。部品間にすき間がある場合は、同じ筆記者の部品比率を使える4役割で幅と間隔を調整する。構造ラベルはKanjiVG由来。代表の7文書に部品調整の発動例がなく、別に「化・妄・忘・想・神」で可視化した。
4. **省力化。** 弧長等間隔のXYを使い、原型との差、線長、空間3階差分、次画の始点に向かう終筆の方向を考慮して最大4回反復する。折れ、画同士の接触部、始終点を固定する。元の画に沿って折り返す短い重なりのみ例外的に省略できる。独立したはね・点・画数を維持し、逆走や急な字形変化を避ける。終筆の方向コストが許容差を超えた場合は終筆を固定して再計算する。取り置きでは画に沿う短い折り返しの除去が延べ2件あった。
5. **限定変動。** 基本形に近い実測候補との差を、画順を揃えた状態で少量だけ加える。字形枠に対する各点の最大変位は0.026。揺らぎを切るとシードを変えても同一の曲線になる。
6. **文章配置。** 現行の順序付きBézier出力とインクの近さを見る字間計算を利用する。比較用に、同じ字形を共通字枠へ等方拡縮と平行移動だけで配置する `--layout cells` も用意した。

運動モデルの設計では、Flash と Hogan の最小ジャーク、Plamondon と Djioua のシグマ対数正規モデル、その動態を使った筆記技能研究を参照した。今回の入力には時刻が揃っていないため、弧長で等間隔にした空間3階差分を使う。実際の速度・加速度・筆圧・運動時間や、書きやすさの改善はこの測定から確定できない。 [Minimum Jerk](https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985) · [Sigma-Lognormal](https://doi.org/10.1016/j.humov.2006.07.004) · [筆記と運動学習](https://pmc.ncbi.nlm.nih.gov/articles/PMC3867641/) · [年齢と筆記の流暢さ](https://doi.org/10.1007/s11145-022-10308-z)

![上から最初の筆記、代表形、共通の筆記習慣、省力化、限定変動](mature-hand-results/stages.png)

![横画・縦画・左右の払い・折れ・はね・弧を異なる文字で比較。赤が始点](mature-hand-results/habits.png)

![化・妄・忘・想・神で共通の部品比率の適用前後を比較](mature-hand-results/components.png)

[選択した実測IDと補完元](mature-hand-results/glyph-selection.csv) · [筆画別の傾きと横変位](mature-hand-results/habits.csv) · [運筆プロファイル](mature-hand-results/habit-profile.json) · [学習した部品の配置比](mature-hand-results/components.csv)

## 反復と省力化

Tegakiの同定済み筆記者で学習150件、検証50件、評価50件。匿名のひらがなStrokeLODは335・54・73件。閾値選定に使った検証103件と、以下の取り置き122件は、代表形と同じ画数の記録。照合距離は画に沿って順に点を対応付け、縦横比を残す等方枠で比較した。検証で基準からの移動量の95パーセンタイルが0.027以下、実測反復との差の中央値の増加が0.003以下の条件で、空間3階差分を最も下げた強度1.8を採用した。強度5.4は移動量0.02788で除外した。 [分割の件数](mature-hand-results/corpus.csv) · [強度の選択](mature-hand-results/effort.csv) · [取り置きの筆記別データ](mature-hand-results/held-pen.csv)

| 方法 | 実測反復との差の中央値 ↓ | 空間3階差分の平均 ↓ | 基本形からの端点移動 p95 ↓ |
| --- | ---: | ---: | ---: |
| 最初の実測 | 0.0761 | 0.01824 | 0.2204 |
| 基本形 | 0.0745 | 0.02002 | 0 |
| 筆記習慣の統一 | 0.0740 | 0.01880 | 0.0253 |
| 省力化 | 0.0736 | 0.01486 | 0.0253 |
| 強い無制約平滑化 | 0.0787 | 0.00407 | 0.0841 |

省力化前後で総線長の平均は3.1164から3.0798へ減った。終筆と次画の始点方向のずれは1.096から1.100へ微増し、移行を効率化したという証拠は得られなかった。無制約平滑化は空間3階差分を最も下げた一方、終筆が移動し、折れも大きく丸まったため採用しなかった。検査した新方式の7文書ではBézier区間の最大継ぎ目誤差はすべて0。 [文書別の軌跡と出典](mature-hand-results/documents.csv)

「の」「近」を、それぞれ揺らぎ0と0.28で20回ずつ生成した。揺らぎ0はどちらも平行移動を引くと一種類で、別のシードでも同一。0.28では「の」が3種、「近」が2種で、最初の字との平均変位はそれぞれ1.23、0.75座標単位だった。 [20反復の測定](mature-hand-results/repeat.csv)

![の20回。左が揺らぎなし、右が実測候補に基づく限定変動](mature-hand-results/repeat-kana.png)

![近20回。左が揺らぎなし、右が実測候補に基づく限定変動](mature-hand-results/repeat-kanji.png)

## 文例と取り置き結果

各比較の生成部分を固定線幅3.9、描画倍率0.72、共通の座標枠で表示した。上段は現行方式、中段は前回の実測・動画方式、下段は今回の方式で揺らぎなし。

![指定の四文の現行・前回・今回の比較](mature-hand-results/requested-comparison.png)

![仮名の連続を含む二文の比較](mature-hand-results/kana-comparison.png)

![漢字混じりの手紙の比較](mature-hand-results/letter-comparison.png)

![日常メモの比較](mature-hand-results/memo-comparison.png)

OCRは生成や強度選択に使わず、生成後の可読性を認識器2種類で検査した。文章3件は字形・強度の選択に使った文例と別に固定した。表は句読点込みの文字誤り率。画像内の光学配置と、同じ軌跡を共通字枠に置く方式を比較している。 [認識結果、転記との差、画像ハッシュ](mature-hand-results/recognition.csv)

| 文書 | NDLOCR-Lite 前回 / 光学配置 / 共通字枠 | Tesseract 前回 / 光学配置 / 共通字枠 |
| --- | ---: | ---: |
| 指定の四文 | 1.6 / 6.2 / —％ | 23.4 / 59.4 / —％ |
| 仮名の連続 | 3.6 / 3.6 / 0.0％ | 25.0 / 75.0 / 28.6％ |
| 取り置き「雨」 | 0.0 / 5.6 / 0.0％ | 22.2 / 38.9 / 22.2％ |
| 取り置き「春」 | 2.5 / 10.0 / 0.0％ | 35.0 / 30.0 / 10.0％ |
| 取り置き「週末」 | 2.9 / 2.9 / 0.0％ | 22.9 / 54.3 / 17.1％ |

光学配置では「ゆっくり」の小書きや「帰ります」、画の密集した「少」「知」に読み誤りが出た。共通字枠では、同じ字形で仮名文と取り置き3文書のNDLOCR-Liteの誤りが消え、Tesseractもすべて改善した。配置が可読性に効く一方、Tesseractの残存誤りから、字形も引き続き検証が必要。

![仮名文の配置比較。字形を保って光学配置と共通字枠に置いた](mature-hand-results/kana-layout.png)

![取り置き「雨が上がったので」。帰りますの誤認識例](mature-hand-results/held-rain-comparison.png)

![取り置き「春の風が入るように」。同じ字形を共通字枠に置いた比較](mature-hand-results/held-window-layout.png)

![取り置き「週末は家で本を読みました」の比較](mature-hand-results/held-meeting-comparison.png)

### 共通字枠の追試

配置だけを変更する比較を、新たな仮名文・お礼・メモに実施した。独立3文書とも共通字枠でNDLOCR-Liteの文字誤りは0件。Tesseractの誤り率は2件で改善、1件で同率だった。指定の四文も、この比較の共通座標枠で描画し直した。同じ光学配置でも描画枠が変わると認識率が動く。共通字枠を生成コマンドの例に選んだが、均一に見える箇所と、字形に由来する誤りが残る。 [追試の全認識結果](mature-hand-results/layout-confirmation.csv)

| 文書 | NDLOCR-Lite 光学 → 共通字枠 | Tesseract 光学 → 共通字枠 |
| --- | ---: | ---: |
| 指定の四文（再試行） | 1.6 → 1.6％ | 53.1 → 32.8％ |
| 郵便のメモ | 0.0 → 0.0％ | 48.4 → 35.5％ |
| 本を返すお礼 | 3.2 → 0.0％ | 32.3 → 32.3％ |
| お茶の仮名文 | 4.3 → 0.0％ | 73.9 → 34.8％ |

![指定四文の光学配置と共通字枠](mature-hand-results/layout-target.png)

![独立した郵便メモの配置比較](mature-hand-results/layout-note.png)

![独立したお礼の二文の配置比較](mature-hand-results/layout-thanks.png)

![独立した仮名文の配置比較](mature-hand-results/layout-kana.png)

## 実筆記との比較と残る課題

夏目漱石の中川芳太郎宛書簡を、実際に使われた成人の書簡の参考として掲載した。右は現代文で生成した縦書き。文章と筆記具が異なるので、余白や続け書きの見え方の定性的な対照に限る。早稲田大学図書館蔵、文庫14 C0019、Public Domain Mark。 [書簡の原本と利用条件](https://commons.wikimedia.org/wiki/File:WUL-bunko14_c0019_夏目漱石書簡.pdf)

![左は夏目漱石の書簡の一部、右は生成した縦書きの手紙](mature-hand-results/skilled-reference.png)

JaWildTextは、取り置き原稿の同一転記を使って比較した。上段は原稿の字配りと線幅。下の2段は共通の表示条件。 [JaWildText固定版・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa)

![JaWildText 22番の取り置き原稿と、同じ本文の現行・今回の生成](mature-hand-results/manuscript.png)

![Klee One、現行方式、無制約平滑化、意図的に字間を詰めた合成対照、今回の基本書体](mature-hand-results/controls.png)

![Tegakiの日本語母語話者と学習者の取り置き単字、それに対応する生成](mature-hand-results/real-pen-controls.png)

Tegakiの学習者やJaWildTextの筆記者の熟練度は未確認。字間を詰めた対照は合成で、走り書きの実測速度や熟練度を測ったものではない。四文64字のうち50字は匿名の仮名実測、4字は実測に記号を付加、1字は実測の小書きへの縮小、5字は筆記動画から復元、4字は構造補完を使った。文全体を一人の実測に統一できていない。仮名の個性と一貫性、成人の熟練筆記としての自然さ、時間面の省力化は未確定。次の検証は、同一筆記者の連続仮名と日常文の反復が得られる条件で、字形と字配りの組み合わせを固定し、人による盲検の選好と読字を測る。 [実測と動画の利用条件](online-composition.md#収集データと扱い)

図と軌跡の出典は、Tegaki Lab（GPL v2）、StrokeLOD・Kanji alive・Tomoe（CC BY 4.0）、KanjiVG（CC BY-SA 3.0）、Klee One（SIL OFL 1.1）。公開する軌跡のJSONには、字ごとに出典と記録IDを含む。 [Tegaki Lab](https://github.com/tegaki/tegaki/tree/7a74e442c4130cccc226a7e7c2b683ac94c0cccb/tegaki-lab) · [StrokeLOD](https://strokelod.watneru.com/export) · [Kanji alive](https://github.com/kanjialive/kanji-data-media/tree/e1e24d39fc43e839948a8c7e99743b0994dedad5) · [Tomoe](https://github.com/hiroyuki-komatsu/tomoe_data/tree/eb972ca751cc6c2dc6c7250a8ce29f08975876e4) · [KanjiVGの利用条件](https://kanjivg.tagaini.net/) · [Klee Oneの利用条件](https://github.com/fontworks-fonts/Klee)

## 再実行

プロジェクトルートで実行する。Tesseractの日本語言語データがあれば `--ocr` で評価できる。`--ndl` は前回の実験と同じバージョンのNDLOCR-Liteも実行する。比較に使うOCRと生成の処理は独立している。

```sh
python -m pip install -e '.[online]'
plotter fetch
python -m plotter.observed_hand.video --workers 4
plotter phase30 prepare --workers 3
python -m plotter.mature_hand.study --ndl
python -m plotter.mature_hand --text 'ありがとうございました。' \
  --variation 0 --layout cells --output runs/mature-hand/example
python -m plotter.mature_hand --text 'またお会いできる日を楽しみにしています。' \
  --layout cells --direction vertical --output runs/mature-hand/vertical
python -m unittest discover -s tests -p test_mature_hand.py -v
```

出力は `runs/mature-hand`。書簡を含む比較を再作成する場合は、公開PDFの第2ページを `pdftoppm -f 2 -l 2 -singlefile -r 130 -png` で描画し、ページの幅・高さに対して左4％、上14.5％、右98.5％、下86％の範囲を切り出して `study --reference-image` に渡す。PDFのSHA-256は `9ee5b9416968e7c5a0c8d564933df2285d58b2a4e43ab9585c37be1ca5459b37`。 [公開PDF](https://upload.wikimedia.org/wikipedia/commons/2/28/WUL-bunko14_c0019_夏目漱石書簡.pdf) · [採用値](mature-hand-results/settings.json) · [既存実験の再実行手順](online-composition.md#再実行)
