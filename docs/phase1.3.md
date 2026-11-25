# Phase 1.3 手紙向けの仮名ストローク

礼状向けに、硬筆体の Klee One から仮名181字の筆画を作った。167字は元の字形から推定した線を使い、14字は学習結果との混合や曲線の継ぎ目を整えた線を採用した。読みやすい形を保つため、同じ字の変種にも交差や急な折れを増やさない検査を入れた。お礼状・ビジネス向け・短いお礼の3文を、筆順付きのSVG・JSON・PNGで生成した。

[お礼状](../runs/phase1.3/showcase/thanks/variant-01.png) · [ビジネス向け](../runs/phase1.3/showcase/business/variant-01.png) · [短いお礼](../runs/phase1.3/showcase/note/variant-01.png) · [全181字](../runs/phase1.3/showcase/all-kana.png)

## 書体の選定

Klee One を既定にした。同じ短文を一定幅の中心線で見比べ、Klee One の直線と丸みの区別、濁点の分離、ひらがな・カタカナ間の大きさの揃い方を確認した。今回の6書体の中で骨格と推定線の距離も最小だった。英語版の作者説明では鉛筆やペンによる字形、日本語版では楷書系の硬筆体とされる。筆記者の実測軌跡や筆記具の個別記録は公開資料から確認できなかった。収録数は使用したフォントの Unicode cmap から集計した。[同じ文章の書体比較](../runs/phase1.3/comparisons/font-choices.png) · [Klee One の作者資料](https://github.com/fontworks-fonts/Klee/tree/8b0532731b63ad8a445ca341d8d7d941079b83ab)

| 書体 | 元フォントの対象仮名 | 漢字の収録数 | 手紙向けの判断 |
| --- | ---: | ---: | --- |
| Klee One | 181 | 8,039 | 落ち着いた硬筆体。既定に採用 |
| みかちゃん | 174 | 12,204 | ボールペン原字が明示される。文字サイズや傾きの振れが比較的目立つ |
| New Tegomin | 175 | 6,356 | 手書き原字を明朝体として整形。曲線や払いに明朝体らしさが残る |
| 適当ポエム | 181 | 13,059 | 一人のペン字が出典。字形の崩しが目立つ箇所がある |
| Yomogi | 179 | 6,685 | 細く軽やかな候補。原字の採取方法・筆記具は未確認 |
| たぬき油性マジック | 175 | 12,204 | 太いマーカーによる交差部の推定を比較する対照 |

Klee One と Yomogi を新規に取得し、使用版・SHA-256・同梱の利用条件を固定した。両方ともSIL OFL 1.1。フォントを商用文書に利用でき、フォントそのものを再配布・改変して配布する場合はライセンス文の同梱や予約名など、OFLの条件が適用される。今回はTTFの輪郭を観測して筆画を推定した。既存書体は Phase 1.2 の出典と利用条件を使用し、KanjiVGの帰属を出力に埋め込んだ。収録漢字は候補選定の情報として確認した。[使用版とハッシュ](../phase13.toml) · [SIL OFL 1.1](https://openfontlicense.org/open-font-license-official-text/) · [Yomogi作者資料](https://github.com/satsuyako/YomogiFont/tree/ver3.00) · [既存書体の出典と条件](phase1.2.md) · [KanjiVG、CC BY-SA 3.0](https://kanjivg.tagaini.net/)

## 生成方式と比較結果

基準は KanjiVG の筆順・方向付き三次 Bézier。直接推定、筆記者別RBF、Phase 1.2の共有RBF＋筆記者適応を比較した。学習案の見本は各書体24字で揃え、Phase 1.2 の学習用文字群から選んだ。補正案には、推定線と学習案の混合、端点を保った継ぎ目の接線調整、骨格の複数候補からの再推定を含めた。スコアには輪郭の骨格への距離、枠外、交差と接続、筆画長、接線の角度差と振動を使った。骨格が使えない字は構造を保てる学習案から選び、代替案にも形状上の問題がある場合は基準線を使う。

| Klee One・全181字 | 骨格との距離 | 継ぎ目の角度差（度） | 筆画Chamfer | Fréchet |
| --- | ---: | ---: | ---: | ---: |
| KanjiVG | 3.335 | 0.020 | 4.005 | 7.426 |
| 直接推定 | 0.467 | 0.995 | 0.000 | 0.000 |
| 個人別RBF | 2.248 | 0.365 | 2.530 | 5.162 |
| 共有モデル | 2.536 | 1.150 | 2.740 | 5.923 |
| 補正案 | 0.486 | 0.623 | 0.045 | 0.102 |
| 採用した線 | 0.477 | 0.965 | 0.026 | 0.044 |

距離は109単位の筆記枠。ChamferとFréchetは、同じフォントから推定した補正前の中心線を比較の参照にした。直接推定の0はその定義による。継ぎ目角度は急な折れを含む局所指標で、滑らかさだけで字形の採否は決めていない。Klee One の採用線は直接推定より追加の急な折れが少なく（26→17箇所）、骨格との平均距離はわずかに増えた（0.467→0.477）。既知軌跡を3種類のペン先で描画した11字・33ケースの対照では、筆画Chamferは直接推定 **1.043**、採用線 **1.043**。推定された骨格への適合が良くなっても、実際のペン軌跡への一致が改善したとは確認できていない。[Klee One の比較画像](../runs/phase1.3/comparisons/klee.png) · [方式別の集計](../runs/phase1.3/benchmark/methods.csv) · [文字別の計測値](../runs/phase1.3/benchmark/characters.csv) · [既知軌跡の対照](../runs/phase1.3/benchmark/synthetic.csv)

Klee One の「す」「ず」は同じ筆画構造で直接推定できた。骨格の点から推定線への距離の90パーセンタイルは0.77、0.81。代替骨格からの再推定で、みかちゃんの「ず」は **7.70 → 3.31**、油性マーカーの「す」は **14.31 → 3.60**、「ず」は **9.39 → 3.60** に下がった。ループ周辺の補正は形状の信頼度で起動し、字ごとの例外は設けていない。[みかちゃんの比較画像](../runs/phase1.3/comparisons/mikachan.png) · [たぬき油性マジックの比較画像](../runs/phase1.3/comparisons/tanuki.png)

## 文字と文章の変動

Phase 1.2 の残差分布と構造検査を継承した。筆画の長さ・曲がり方・端点の変化に加え、字の拡大縮小、縦横比、傾き、字送り、行内の上下位置もシードから変える。文字間には中心線の外接範囲に基づく最小間隔を確保する。構造が崩れる場合は変位を弱め、条件を満たさない場合は標準形に戻す。

| 変動強度 | 形が変わった例 | 標準からの平均距離 | 新たな構造異常の検出 |
| --- | ---: | ---: | ---: |
| 0.44（既定） | 517 / 543 | 1.19 | 0 / 543 |
| 0.90 | 507 / 543 | 2.01 | 0 / 543 |
| 1.50 | 494 / 543 | 2.65 | 0 / 543 |

181字×各3変種。0.44で検査を外した比較では **133 / 543** に交差や折れなどが増えた。既定の強さでは距離の変化を絞りつつ、95%の例で標準形と異なる線を保った。3文の各4版とも、標準形に対する追加の構造異常、曲線の途切れ、枠外は検出されなかった。文字間隔の最小値は全文章を通じて10.04枠単位。判定は一定密度で採った曲線点を用いた自動検査。[同一字の変種](../runs/phase1.3/showcase/variants.png) · [強度別の比較](../runs/phase1.3/showcase/strengths.png) · [計測データ](../runs/phase1.3/showcase/variation-audit.json)

生成画像を目視し、読み分けに関わる「す・ず」のループと濁点、カタカナを含む文の行間、繰り返した「ありがとうございます」の字送りを確認した。読者による盲検・採点は未実施。デジタイザで採った同一筆記者の反復データは、今回利用できる条件で確保できなかった。Phase 1.2 の残差で生成した変種を、本人が実際に書き分ける自然さの検証として扱うことはできない。[TUAT HANDSの収録と取得条件](https://web.tuat.ac.jp/~nakagawa/database/en/about.html)

## 筆圧・速度・線幅

StrokeStyles は中心線、可変幅、筆画間の構造関係を持たせる設計。FontForge の Expand Stroke はペン先形状や線端・接合の設定を与えて中心線を輪郭化する。Sigma-Lognormal は運動の速度を時間の関数として表すため、今回の静的フォントから同定できる量とは区別した。タブレット等ではXY・時刻・筆圧は別々に測定でき、筆記面やペン先の違いも速度に影響しうる。[StrokeStyles](https://research.adobe.com/publication/strokestyles-stroke-based-segmentation-and-stylization-of-fonts/) · [FontForge Expand Stroke](https://fontforge.org/archive/elementmenu.html) · [Plamondon 1995](https://doi.org/10.1007/BF00202785) · [筆圧と運動のタブレット計測](https://pmc.ncbi.nlm.nih.gov/articles/PMC10137273/) · [紙とタブレットの比較研究](https://pubmed.ncbi.nlm.nih.gov/27132154/)

予備実験では同じ中心線に、丸いペン先の一定幅と、正規化弧長に沿って線端を細くする可変幅を適用した。SVG・PNGで外観だけを変更し、JSONの曲線座標とペンイベントは両設定で一致する。可変幅はレンダリング上の設定で、筆圧・速度・時刻は未観測のため JSON で null とした。[一定幅と可変幅の同一軌跡比較](../runs/phase1.3/showcase/ink-comparison.png)

## 再実行

プロジェクトのルートで実行する。設定は `phase13.toml`。KanjiVG、既存書体と Phase 1.2 の共有モデル・推定データが必要。追加のOFL書体と利用条件は初回の `build` で取得・ハッシュ照合する。書体別モデルを `--model` で切り替えられる。

```sh
python -m pip install -e .
plotter phase13 build
plotter phase13 showcase
plotter phase13 generate --text 'いつもありがとうございます' --strength 0.44 --variants 4 --seed 13026 --out runs/phase1.3/custom
python -m unittest discover -s tests -v
```

テキストファイルを使うときは `--text-file`、可変幅を試すときは `--ink tapered`。出力はSVG・JSON・PNG。JSONの `pen_events` は筆順を保った移動、ペン下げ、曲線描画、ペン上げを含む。対象は KanjiVG にパスがある仮名181字（長音符を含む）、空白、改行。Phase 1.2 の一般モデルと筆記者適応は以前のCLIから引き続き使える。

[採用モデル](../runs/phase1.3/models/klee.json) · [全評価データ](../runs/phase1.3/benchmark/report.json) · [テストログ](../runs/phase1.3/tests.log) · [保存済み成果物の照合用ハッシュ](../runs/phase1.3/legacy-sha256.txt)
