# Phase 9.0 学習元の再構築と文字の空間構成

Plotter Studioに **Phase 9.0（空間構成・試験）** を追加した。文字送りをインクの外接矩形から分離し、文字の種別、字固有の余白と重心、前後の形、原稿で観測した間隔を使って配置する。原稿・手書き書体・オンライン筆記の中心軌跡を別々に比較し、直接使用した字形と従来字形を使った箇所を記録した。Phase 8.1は比較対象として保存し、Studioの既定はPhase 3.12。 [Phase 8.1の比較基準](phase8.1.md)

## 縦書きの 「一」 と隣接文字

従来はインクの高さを送り量の主要成分としていたため、横画だけの文字では重心が前後の文字と接近する。Phase 9.0は、縦横それぞれの論理文字枠、基準点、弧長加重の軌跡重心、インクの外接矩形、前後の余白、次の基準点までの距離を個別に保持する。統合配置では、通常字のインクが薄い・狭い場合も文字枠を確保し、点や小書き文字などは別の占有量と位置を使う。句読点・括弧・小書きなどの行頭・行末を避ける再配置を行い、用紙に収まる条件を優先する。 [配置の実装](../plotter/phase90/spacing.py) · [日本語組版処理の要件](https://www.w3.org/TR/jlreq/) · [OpenTypeの縦方向メトリクス](https://learn.microsoft.com/ja-jp/typography/opentype/spec/vmtx)

8 mm、同じPhase 8.1字形を縦書きにした比較で、中心間隔は「ご→一」が **3.47 → 7.21 mm**、「一→緒」が **3.93 → 7.30 mm**、「一→人」が **3.60 → 7.20 mm**。重なる断面で測った「一→人」の最短軸方向隙間は **0.48 → 4.08 mm**。「三→日」、仮名、英数字や括弧も同じ仕組みで処理する。 [回帰用の文字列と計測値](phase9.0-results/vertical-regressions.csv)

![ご一緒、一人、一緒に、三日間、川の近くの縦書き。青は文字枠、茶は外接矩形](phase9.0-results/vertical-regressions.png)

## 配置 A〜G の比較

| 方式 | 配置の基準 | 横の重心間隔 / 光学隙間 MAE | 縦の重心間隔 / 光学隙間 MAE |
| --- | --- | ---: | ---: |
| A | 従来の外接矩形と光学補正 | 0.151 / 0.144 | 0.175 / 0.119 |
| B | 固定文字枠 | 0.370 / 0.314 | 0.205 / 0.262 |
| C | 文字種別の可変枠 | 0.255 / 0.199 | 0.181 / 0.236 |
| D | 字固有の余白・重心 | 0.238 / 0.191 | 0.175 / 0.234 |
| E | Dに隣接字の光学補正 | 0.173 / 0.116 | 0.113 / 0.142 |
| F | Dに原稿から学んだ字種・字別・字種対の補正 | 0.144 / 0.106 | 0.100 / 0.110 |
| G | 光学補正と縮小した学習補正、近接下限を統合 | **0.140 / 0.093** | **0.098 / 0.090** |

原稿の字枠は公開転記と投影分割から推定した。横4ページ・2筆記者・20行の273組と、縦7ページ・5筆記者・41行の655組で学習した。字種別の送り補正を正則化付き回帰で求め、観測が少ない字は字種へ戻す。光学補正では、同じ横断帯にインクがある範囲の隙間と最短値を使う。横書きの評価用原稿は77、縦は61で、どちらも学習に現れない筆記者。表は横96組、縦86組の独立評価。単位はemで、原稿側では同じ方向の漢字の筆記方向に直交する幅の中央値を基準とし、字面と文字枠の差を補うため0.79を掛けた。原稿の重心はインク画素、生成の評価側は筆画ごとの等弧長サンプル、画面では弧長加重の重心を用いる。 [行・方式別集計](phase9.0-results/layout-summary.csv) · [隣接組の明細](phase9.0-results/layout-pairs.csv) · [学習パラメータ](../plotter/phase90/layout-model.json) · [横書きの重心間隔の研究](https://search.ieice.org/bin/summary.php?abst=&category=A&id=j80-a_9_1572&lang=J&year=1997) · [縦書きの重心間隔の研究](https://search.ieice.org/bin/summary.php?abst=&category=A&id=j82-a_2_294&lang=J&year=1999)

独立評価の横書きで、Gの中心間隔が0.56 em未満の組は6、元原稿は20、Aは26。Gは前後を空けすぎる例もある。別の縦書き検証集合145組ではGの重心間隔MAEがAを下回り、光学隙間MAEは **0.122 → 0.150** と悪化した。学習補正だけのFでは独立横書きで軌跡間隔0.34 mm未満の箇所が6組出た。Gでは横・縦とも検出されなかった。この判定は重なる断面を持つ隣接字の近接指標で、すべての画像衝突や可読性を判定するものではない。 [全評価の数値](phase9.0-results/layout-summary.csv)

![独立評価の横書き・縦書きと、配置A〜Gの誤差](phase9.0-results/layout-score.png)

![横書きの配置 A〜G](phase9.0-results/layout-horizontal.png)

![縦書きの配置 A〜G](phase9.0-results/layout-vertical.png)

[横書きの文字枠と重心](phase9.0-results/cells-horizontal.png) · [縦書きの文字枠と重心](phase9.0-results/cells-vertical.png)

「キャー（A12）」「［小さな山］」「＋10－2％」でも枠を表示した。括弧の向きは横書きと縦書きで変わり、長音符・小書き・英数字と同じ規則で配置する。Phase 8.1の字形固定で比較した上のA〜Gとは別に、この図ではPhase 9.0の同じ記号字形を使った。

![括弧・長音符・英数字・記号の横書き](phase9.0-results/symbols-horizontal.png)

![括弧・長音符・英数字・記号の縦書き](phase9.0-results/symbols-vertical.png)

### 文章全体と筆記リズム

手紙、メモ、長文、縦書きで同じ文章を同じ縮尺と平均線幅で比較した。統合配置で字と字の距離が変わると、Phase 8.1の空中移動時間にも反映される。縦書き例では接触時間が28.75 → 28.70秒、離筆時間が20.28 → 21.52秒。時間値は生成された運筆の内訳。原稿の筆速やその場の文節間休止は測定していない。行間と文節間隔は用紙・文章設定で調整できる。原稿からの行送り、文節呼吸と空間の同時学習は今回の推定には含めていない。 [文章別の運筆時間](phase9.0-results/document-rhythm.csv)

![手紙のPhase 8.1と9.0](phase9.0-results/letter.png)

![日常メモのPhase 8.1と9.0](phase9.0-results/memo.png)

![長文のPhase 8.1と9.0](phase9.0-results/long.png)

![縦書きのPhase 8.1と9.0](phase9.0-results/vertical.png)

## 学習元の比較

これまでのPhase 2.xの部品転移では、少数の軌跡例から部品の形や位置を広げる際に配置が崩れることがあった。Phase 3.xでは切り出しと筆画対応の誤り、静止画像から筆順・筆圧・筆速を推定する限界が残った。Phase 7.0の役割別部品と構造検査を字形の土台に使い、Phase 8.0・8.1の運筆は同じ条件で適用した。今回の教師作成では字形の出典、採用したサンプル、筆順の根拠、棄却理由を字ごとに追える。 [Phase 2.9](phase2.9.md) · [Phase 3.3](phase3.3.md) · [Phase 7.0](phase7.0.md) · [Phase 8.0](phase8.0.md)

| 候補 | 使い方と選定理由 | 出典・利用条件 |
| --- | --- | --- |
| JaWildText 原稿 | 行の転記から横書き・縦書きの空間を学ぶ。高信頼切り出しは、ラベル、旧除外、筆画対応、接続の検査を経て教師候補にした。年齢と熟練度の注釈はない | [固定版、Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa) |
| Handwritten Stroke LOD | 筆順と方向のあるオンライン座標。単一字に複数例があれば、他の候補からの距離が小さい実例を選ぶ。公開スナップショットは仮名が中心 | [公開エクスポート、CC BY 4.0](https://strokelod.watneru.com/export) |
| Klee One Regular | ペン・鉛筆で手書きした字形の書体。輪郭をラスター化し、既知の構造を使って中心線へ登録。形状の例に使い、筆順はテンプレートの仮定 | [Fontworks、SIL OFL 1.1](https://github.com/fontworks-fonts/Klee) |
| Yomogi Regular | 今回追加取得した比較候補。細身の仮名と漢字を輪郭で目視比較した。筆画時系列と中心線の裏付けがなく、教師の再構築には使っていない | [Google Fonts固定版、SIL OFL 1.1](https://github.com/google/fonts/tree/38f49ace70adb7c6cfa5953562eba3fd59a01cb7/ofl/yomogi) |
| Kanji alive | 教材動画から時系列順序と方向を推定した61字を、部品空間の残差学習に使った。教材の字形を日常の筆記速度の観測には使用していない | [固定版と利用条件、CC BY 4.0](https://github.com/kanjialive/kanji-data-media/tree/e1e24d39fc43e839948a8c7e99743b0994dedad5) |
| KanjiVG | 比較Bの中心線と既存エンジンの構造参照。画像からの復元における対応の仮説 | [Ulrich Apelと貢献者、CC BY-SA 3.0](https://github.com/KanjiVG/kanjivg) |

個人の日記・手紙は学習と再掲載を許諾した資料を確保していない。HANDS kondateは申請・配布条件の確認に留めた。UJIは今回の日本語日常文の学習に採用せず、公開のタブレット座標の候補として記録した。 [HANDS提供条件](https://web.tuat.ac.jp/~nakagawa/database/en/kondate_proc.html) · [UJI Pen Characters v2](https://doi.org/10.24432/C5FG8S)

![Klee OneとYomogiの元の輪郭、推定および実測中心軌跡の描画](phase9.0-results/candidates.png)

### 同じ文章・固定文字枠での字形比較

揺らぎゼロ、8 mm、油性平均線幅0.34 mm、固定枠、同じPhase 8.1の筆圧・速度モデルを使用。字形由来の差を見るため速度に応じた字形変化は停止した。BのKanjiVGは30出現すべて、CのKlee Oneは19、Dの原稿は6、Eのオンラインは13出現で選択出典を使った。Eには画数不一致による棄却が1出現あり、他の未収録字と同様に既存字形へ戻した。FとGは5出現で内部の部品空間を変更した。収録数と文章で使える字数は別である。教師の収録はKlee 25字、原稿10字、オンライン43字。 [字形の出典と棄却明細](phase9.0-results/source-glyphs.csv) · [学習元集計](phase9.0-results/sources-summary.json)

![字形の出典A Phase 8.1、B KanjiVG、C Klee、D 原稿、E オンライン、F 共通部品、G 統合](phase9.0-results/source-ablation.png)

原稿では、確信度が閾値を超えても「プ」のように隣接文字を含む切り出しが残った。取り置きの47領域で、原画像の骨格に対する軌跡距離の中央値はPhase 3.3のテンプレート型Aが1.324、原寸形状優先Eが0.648（100単位枠）。距離が小さい方式Eにも混入が残り、筆順・経路の意味は目視で監査する必要がある。Phase 9.0のDは接続と画数の比較が可能なテンプレート型を使用した。推定した開始・終了・筆順は出典で区別し、紙から筆圧・速度は学習していない。 [切り出し・骨格・再描画の明細](phase9.0-results/reconstruction.csv)

![受理した「理」と取り置きの失敗「プ」の原稿、骨格、テンプレート復元、原寸復元](phase9.0-results/reconstruction.png)

![横書きの取り置き原稿と同じ転記の生成](phase9.0-results/paper-horizontal.png)

![縦書きの取り置き原稿と同じ転記の生成](phase9.0-results/paper-vertical.png)

### 部品の役割・内部の空間

筆画ごとの点を役割と筆画対応で分け、元の字形に対する部品重心・幅・高さの変化を学習した。同じ出典の多数例が結果を支配しにくいよう、各出典内の中央値を求めてから出典間で集約した。最低4種類の字と2出典を条件に、「左」「右」などの汎用役割と「木／左」などの組を監査した。推定が疎な囲み・冠・脚は元の構造を使う。Gは既存の字形を保ち、条件を満たした部品空間のみを控えめに適用する。補正候補ごとに筆画長、部品内の接触、隣の部品との接触を検査する。

比較画像の色は部品、黄点は軌跡重心。閉領域の面積、線の密度、隣の部品への距離と、十分に重なる平行筆画の間隔を測った。「木」と木偏、「語・話・読・認・計」、「河・海・流・湖・泳」、「道・近・遠・進・通」、「心・思・想・情・感」で、変化した箇所と変化しなかった箇所を比較できる。取り置き10字はこの部品空間モデルの教師から除外した。既存モデルやKanjiVGに文字の構造があるため、全工程を通じた未学習字の評価にはあたらない。 [字形の内部指標](phase9.0-results/components.csv) · [部品別の距離と大きさ](phase9.0-results/parts.csv)

![共通部品の位置・余白、Phase 8.1とPhase 9.0](phase9.0-results/components.png)

![部品モデルの教師に含めなかった10字](phase9.0-results/held-glyphs.png)

### 全文字の構造監査

常用漢字2,136字すべてをPhase 8.1と9.0で生成した。既存エンジンが付与した出典では、KanjiVGを一部または全体に使う字が2,046、役割付き生成でKanjiVGの併記がないものが40、設計済み字形が50。統合方式はこの土台を使うため、原稿に由来する新書体の全字実装には至っていない。仮名・英数字・記号の253字では、Phase 8.1で未対応だった全角括弧と演算記号7字に中心線を設計し、Phase 9.0ですべて生成できた。 [文字別の出典と検査結果](phase9.0-results/repertoire.csv) · [全字の集計](phase9.0-results/repertoire-summary.json)

最初の全字監査では「挨・嗅・喉・是・族・伏・涙」で、部品ごとの検査を通った後に最終軌跡の接触関係が変化した。運筆処理後の字形全体を既存版と比較し、接触が変化した候補を棄却する回帰検査を追加した。再監査では1,866字に部品空間の補正が残り、接触変化を検出した文字は0字だった。接触の判定はサンプル点距離に基づき、細部の見た目や文字の意味の検証は別途必要。

## 失敗例と採否

固定枠だけでは「一」の詰まりを防げるが、句読点・仮名まで均一に見える。原稿から学んだ詰めをそのまま適用したFには接触に近い例が出た。Gは独立ページで実原稿の間隔に近づき、今回の重点だった縦書きに効果が見えたため、選択式にした。過剰な詰め、固定枠、変動、部品欠落、異なる出典を混ぜた字列も同じ文章で描画した。 [行別の失敗と間隔](phase9.0-results/layout-lines.csv)

![過剰な詰め、固定幅、揺らぎ、部品欠落、書体混合](phase9.0-results/controls.png)

C・D・Eは収録文字と構造検査による棄却に左右され、抜本的な書体品質の改善は未確認。F・Gの部品学習は位置と占有寸法を対象とし、同じ部首の曲率や払いが未学習字へ継承されたことは確認していない。書き慣れた成人としての視覚品質は、人の盲検比較と独立筆記者を増やして評価する必要がある。次に、同一筆記者の横書き・縦書き両方で、文字領域と妥当な筆画対応を少量確認したデータを集め、書体の変更による効果と字間の効果を別々に比較する。

## Plotter Studio

「書体・筆記」でPhase 9.0と学習元を選択。「配置」で外接矩形、固定枠、統合配置などを切り替えられる。「文字枠」は青で論理枠と基準点、茶で外接矩形と重心を表示する。用紙上で文字を選び、XYの配置だけを調整できる。字形編集とは状態を分け、配置をプロジェクトファイルとともに保存・再読込できる。「新旧比較」と「配置方式を比較」には自動配置を用いる。Phase 8.1の筆記速度マップ、筆順、Motion/Film JSONの出力を使える。Phase 6.0の実機出力のロックは維持した。 [検証ログ](phase9.0-results/verification.txt)

![Studioの文字枠、送り、個別文字の配置編集](phase9.0-results/studio-space-overlay.png)

![Studioの配置比較](phase9.0-results/studio-layout-comparison.png)

![Studioで切り替えられる学習元](phase9.0-results/studio-source-select.png)

[StudioのPhase 8.1 / 9.0比較](phase9.0-results/studio-engine-comparison.png)

## 再現

通常のStudioでは同梱の教師と配置パラメータを使用する。元データから再学習する場合はPhase 3.0のJaWildText、Phase 3.3の復元ケース、Phase 3.7の原稿ファイル、Phase 3.9のKanji alive復元、ハッシュを固定したKlee Oneが必要。Yomogiは候補図を生成するときに固定版から取得する。画像ラベルにはNoto Sans CJKを使う。公開データから作った線・画像は各出典の条件に従う。 [Phase 3.0原稿の準備](phase3.0.md#再実行) · [Phase 3.3復元の再現](phase3.3.md) · [Phase 3.7の原稿と観測](paragraph-rhythm.md#再現方法) · [Phase 3.9の動画復元](online-composition.md#再現) · [Phase 9.0の設定](../phase90.toml)

```sh
python -m pip install -e .
plotter-studio prepare
python -m plotter.phase90.train
cp runs/phase9.0/layout-model.json runs/phase9.0/teachers.json plotter/phase90/
python -m plotter.phase90.study
python -m plotter.phase90.audit
PYTHONPATH="tests:${PYTHONPATH}" python -m unittest test_phase90 test_phase81 test_studio test_phase60 test_phase80 test_phase70 test_phase40 -v
```

起動済みのStudioに対して `node tests/phase90-browser.cjs` を実行すると操作とスクリーンショットを再現できる。 [ブラウザの実行シナリオ](../tests/phase90-browser.cjs)
