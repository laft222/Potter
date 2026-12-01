# Phase 7.0 手書き書体と構造条件付き字形生成

Plotter Studioの「書体・筆記」で **Phase 7.0（熟練・試験）** を選べる。Phase 3.12は既定と比較基準として保存した。「新旧比較」で、同じ入力、用紙、文字サイズ、ペン設定のページを並べる。端正と走り書きはPhase 3.12の字形を使う。実機検証のPhase 6.1は保留。

## 部品と筆画を別に生成する

KanjiVGから文字ごとの部品階層、部品の親、左右・上下・繞などの役割、番号順の筆画を読み取る。「森」の3つの木は独立した部品として扱う。「想」の木は上部の「相」の内部にある左部品として扱う。分断された部品や筆画対応を特定できない候補は、部品ごとの一括置換から除外する。IDSも構成の確認に使えるが、筆画順と部品への所属が必要な今回はKanjiVGの階層を使った。 [KanjiVG SVG仕様](https://kanjivg.tagaini.net/svg-format.html) · [UnicodeのIDS仕様](https://www.unicode.org/reports/tr45/#IDS)

木の左部では払いを短く、右部では払って終える。言偏は上の横画、短い中段、口の閉じを独立して設計した。さんずいは最初の二点の角度と第三画の払い、しんにょうは折り返しから長い払いへの曲線、心は独立点と内側の曲線で特徴を持たせた。組み込み先で部品内外の強い接触が変わった場合は、各筆画の開始点・終点を固定した座標枠へ、見本の曲率と折れを写す。再検査を通らない筆画・部品は元の軌跡を使用する。設計済みの連続形と分離形は別の書き方として保持し、今回の試験エンジンは画数の自動削減を行わない。 [同じ部品の曲線・角度・長さ](phase7.0-results/roles.csv) · [行書での点画の連続と省略](https://www.nipponbudokan.or.jp/CDFy5t/wp-content/uploads/2022/11/202212-2.pdf)

未知の役割では、設計済みの漢字41字から、横画、縦画、左右の払い、はね、上向きの払いの代表軌跡を選ぶ。筆画種と方向の一致で対応付け、筆画の始終点間を共通座標に変換し、曲線形状の中央値距離を最小にする実例を保持する。採用先でも端点を固定し、形状の差と周囲との接触を検査する。常用漢字の評価全体で変更を実施した筆画数と、座標をそのまま使用した筆画数を別々に記録した。画数の多い字にも同じ局所規則を使うため、囲みや介入していない筆画の質感には差が残る。 [学習字と代表軌跡の出典](phase7.0-results/motion-training.json)

### 方式選定

- Phase 2.8〜2.9では、部品形状と配置を別学習にしても、未知の合成先で寸法比と接触を崩し、構造補正後も評価180領域中52領域で階層変位に戻った。今回は既知の部品関係を使って候補を制約し、未対応領域を明示する。 [Phase 2.8](phase2.8.md) · [Phase 2.9](phase2.9.md)
- 部品ごとの局所表現はLF-FontとMX-Fontに対応する設計上の着眼点。これらの比較は主に画像字形を対象とするため、今回の実験は、筆順・進行方向を保持する部品辞書と階層合成を比較した。 [LF-Font](https://arxiv.org/abs/2009.11042) · [MX-Font](https://openaccess.thecvf.com/content/ICCV2021/html/Park_Multiple_Heads_Are_Better_Than_One_Few-Shot_Font_Generation_With_ICCV_2021_paper.html)
- GNNは既存Phase 2.8で部品グラフを扱った経験がある。SDTはオンライン筆跡を生成し、FontRNNは中国語の書き順付き系列を扱う。DeepVecFont-v2は画像とベクトルから輪郭字形を生成する。輪郭から中心軌跡を復元する場合、交差や離筆の曖昧さが再び入る。今回は、既存SDT評価の結果と、日本語の同一書体で部品・筆画の対応を教師として用意できる量を踏まえ、GNN・Transformer・画像生成の新規学習は行わなかった。 [既存のSDT比較](phase2.3.md) · [SDT](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html) · [FontRNN](https://xiazeqing.github.io/FontRNN/) · [DeepVecFont-v2](https://openaccess.thecvf.com/content/CVPR2023/html/Wang_DeepVecFont-v2_Exploiting_Transformers_To_Synthesize_Vector_Fonts_With_Higher_Quality_CVPR_2023_paper.html)

## 主要な結果

| 方式 | KanjiVGのみ | 部分補完 | 接触レビュー / 比較可能 | 元の軌跡をそのまま使った筆画 |
| --- | ---: | ---: | ---: | ---: |
| Phase 3.12 | 288 | 1,574 | 314 / 1,854 | 10,712 / 22,615 |
| 部品辞書・検査なし | 499 | 1,547 | 257 / 2,127 | 13,739 / 22,356 |
| 検査付き部品合成 | 499 | 1,547 | 15 / 2,127 | 13,778 / 22,356 |
| Phase 7.0 部品合成＋筆画モーション | 19 | 2,027 | 17 / 2,127 | 9,374 / 22,356 |

注記の「接触レビュー」は対応する筆画間の距離を採取し、近かった筆画が離れる、または遠かった筆画が極端に近づくケースを挙げる。画数が違う字は順序の一対一対応がないため分母から外す。接触の閾値は生成側と一部を共有するため、構造の正確性を独立に証明する指標ではない。内部余白は固定12×12グリッドの占有、部品の移動は筆画中心のズレを集計した。漢字部首の分類にKanjiVGの注記が無い場合は「未注記」とした。 [2,136字と補助文字の明細](phase7.0-results/audit.csv) · [字種・部首・構造・画数・方式別の集計](phase7.0-results/breakdown.csv)

常用漢字2,136字は4方式ですべて生成できた。Phase 7.0は役割別の直接置換を2,093部品、端点を保つ合成を399部品、共通モーションを4,404筆画に使った。元の軌跡を使った筆画は全体の41.9%。一部でもKanjiVGを使う字は2,046字で、部品の空間配分にも参照枠を使う。補助監査297字では仮名・数字・英字は生成でき、記号59種類中45種類は未対応だった。

独立した32字では、従来方式で接触候補4字と画数差14字、新方式で接触候補0字。新方式の30字には部分補完が残った。最初の設計ではうかんむりの上の点が横画から離れ、36字中12字が接触レビュー対象になった。点の終端を調整した版では0字。未設計字の確認とは別に、この結果は部品設計の反復評価に使った。

負例では部品欠落、誤った部品への置換、極端なせん断、不連続な連結を検出した。共通枠の外形に頼ると部品全体の移動を見逃したため、部品位置を測る指標を足した。構造を変えずに筆記スタイルだけを混ぜた対照は検出できなかった。 [負例の画像](phase7.0-results/negative-controls.png) · [数値](phase7.0-results/negative-controls.csv)

同じ字形でも画数が異なる正当な連続形がある。独立した読者判定と、熟練した成人の筆記に対する選好試験は今回未実施。静止見本から動作の習熟度を推定していない。旧実験で不自然さを指摘された事例には画像を残し、今回の尺度がどこまで問題を捉えられるかを数値と合わせて比較した。 [Phase 3.12の誤読例](phase3.12-results/prior-misread.png) · [以前の過剰変形と対照](observed-hand-results/controls.png)

### 部品別・未設計・失敗例

各文字の上がPhase 3.12、下がPhase 7.0。KはKanjiVGそのまま、＋は一部で使用したことを示す。100単位の同一枠、同じ線幅、揺らぎゼロで描画した。

![木・言・氵・しんにょう・心と河・注・早の比較](phase7.0-results/components.png)

以下の32字は筆画見本と字単位の調整に使っていない。既知部品を含み、複雑字・未知要素も混在する。別実験で田・月・糸を除外し、その範囲の単純筆画転用も停止した。未知部品の形を新規に獲得できることは未確認。 [部品を除外した対照](phase7.0-results/held-components.png) · [同対照の測定値](phase7.0-results/held-components.csv)

![未設計32字の比較](phase7.0-results/held.png)

![接触の異常候補が減った例](phase7.0-results/improved.png)

![新方式で接触の確認が残った例](phase7.0-results/remaining.png)

[常用漢字・ひらがな・カタカナ・数字・英字・記号の全一覧](phase7.0-results/catalog.md)には、生成結果と未対応表示を掲載した。 [設計済み漢字の一覧](phase7.0-results/designed.png)

### 文章と筆圧描画

設計と方式検討に使った文字列とは別に、手紙、日常メモ、縦書き、長文の4文書を用意した。各対の用紙寸法・文字サイズ・相対筆圧・油性ペンをそろえ、Phase 4.0で再描画した。画線が違えば組版結果と筆圧時系列は変わる。画像は両方式を用紙上の同じ範囲で切り出した。中心軌跡は別のSVGに出力した。

| 文書 | 字数 | Phase 3.12 CER | Phase 7.0 CER |
| --- | ---: | ---: | ---: |
| 手紙 | 56 | 8.9% | 7.1% |
| 日常メモ | 40 | 15.0% | 15.0% |
| 縦書き | 37 | 18.9% | 13.5% |
| 長文 | 115 | 14.8% | 33.0% |

既存のTesseract日本語OCRを補助指標として使った。図形構造や熟練感はCERでは測れない。誤読や脱落は両方式に残る。 [設定と認識された本文](phase7.0-results/documents.csv)

![同じ用紙と油性ペンでの手紙比較](phase7.0-results/letter.png)

![数字とカタカナを含む日常メモ](phase7.0-results/memo.png)

![縦書きの手紙](phase7.0-results/vertical.png)

![長い文章の比較](phase7.0-results/long.png)

出力と対照の成人実筆記では、道具、字間、意図、本文などの違いがある。実原稿の筆致は目視用の参考資料として扱った。 [手紙の中心軌跡 Phase 3.12](phase7.0-results/letter-phase312.svg) · [手紙の中心軌跡 Phase 7.0](phase7.0-results/letter-phase70.svg) · [Phase 3.12の資料と利用条件](phase3.12.md#実際の筆記との比較)

![夏目漱石の実筆記と既存の生成対照](phase3.12-results/adult-letter.png)

## Plotter Studio

- 比較画面は同じプロジェクトから新旧のページを生成し、補完・未対応字数を表示する。保存JSONと字形JSONにエンジン版を記録する。旧プロジェクトを読み込むとPhase 3.12を選択する。
- 字形編集では、役割が特定できる部品を小さく調整すると、現在のページで部品名・役割・筆画構成が一致し、近傍の接触を悪化させない候補を確認できる。変更点を各文字の部品枠に写し、一字ずつ前後を表示する。確定した原字と転用先は一操作で取り消せる。文字をまたぐ自動置換と筆画の追加・削除の転用は対象外。
- Phase 4.0の運筆・インク、Phase 5.0のライブラリ、Phase 6.0のシミュレーションG-codeを共通パイプラインで利用する。実機用G-codeはロックしたまま。

![Phase 7.0を選んだStudioの画面](phase7.0-results/studio.png)

![同一文章のエンジン比較](phase7.0-results/engine-comparison.png)

![別の字に転用する前の比較と明示的な確定](phase7.0-results/component-transfer.png)

## 再現と残課題

```sh
python -m pip install -e .
plotter-studio prepare
python -m plotter.phase70.audit --config phase70.toml --out runs/phase7.0
python -m unittest discover -s tests -p 'test_phase70.py' -v
plotter-studio serve
# 別の端末で、PlaywrightとChromiumを用意して実行
PLOTTER_STUDIO_URL=http://127.0.0.1:3000 CHROMIUM=/usr/bin/chromium node tests/phase70-browser.cjs
```

比較画像のラベルはNoto Sans CJK JPを使用した。Debian系では `fonts-noto-cjk` の既定パスを使う。OCR列を再現する場合は `plotter-studio prepare --ocr` とTesseractが必要。常用漢字表はPhase 2と同じ2,136コードポイント。字形の一部と派生比較画像はKanjiVGを基にしており、Ulrich Apelと貢献者に帰属する。該当データと派生物はCC BY-SA 3.0。 [文化庁・常用漢字表](https://www.bunka.go.jp/kokugo_nihongo/sisaku/joho/joho/kijun/naikaku/kanji/index.html) · [固定版の出典とライセンス](https://github.com/KanjiVG/kanjivg/tree/d95a97627fd9fe5b2c8d06ca81e38149609c0c1e)

Phase 7.0のPythonテスト6件、StudioのPythonテスト8件、Phase 5.0・6.0・7.0のChromium操作を確認した。全体のPython実行では旧Phase 2.3・2.9の2件が、比較用の学習済みデータが無いため失敗した。Phase 4.0の運筆、Phase 6.0の機器検査、新方式の筆記結果をシミュレーションへ渡すテストは通過した。 [テストの詳細](phase7.0-results/verification.txt)

今回の採用は、役割別の軌跡、検査付きの部品合成、共通の筆画モーションを備えた選択式エンジンまで。自然な省略の適用範囲、部分補完の多さ、複雑な文字の余白、漢字と仮名・欧文の見た目の統一には課題が残る。次は漢字の部品関係を保った複数候補を同一縮尺で提示し、位置・接触と別に可読性・熟練感を成人読者の比較で評価する。評価器が見逃した同構造のスタイル混合も対照に残す。
