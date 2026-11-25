# 開発履歴（Phase別）

2026-11-25時点。Gitに記録された履歴と、Phase原報をもとに再構成した技術履歴を区別する。各Phaseの実施日・コミットSHAは記録されていないため、Phase番号順のみを示す。パッケージバージョンは0.1.0であり、Phase番号を正式リリースバージョンとみなさない。

## Gitで確認できた履歴

| 日時（JST） | SHA | メッセージ |
|---|---|---|
| 2026-11-25 11:21:46 | [`6bf6852`](https://github.com/laft222/Potter/commit/6bf6852a531db934d38c1fd770a171567cc1f59c) | Save Plotter and Phase 2.9 experiment results |

mainのみ、取得時点のコミット1件、Issue・PRなし。以下は実験レポートの復元履歴である。

## Phase 1 — 基本的なストローク生成

紙に書いた文字をスキャンして作られた「たぬき油性マジック」を採用し、KanjiVGの基準筆画を変形。学習138字、取り置き35字。共通推定線幅で取り置きIoU 0.281→0.313（hybrid）、直接当てはめ0.763。未学習字への形状転移と実筆圧の観測不能が課題。みかちゃんでの別試験も追加し、取り置き34字のIoU 0.207→0.311。出典：[初期実験](https://github.com/laft222/Potter/blob/main/docs/experiment.md)、[ボールペン](https://github.com/laft222/Potter/blob/main/docs/ballpoint.md)。

## Phase 1.1 — 中心軌跡への評価移行

線幅の違いが輪郭IoUを変える問題を分離。骨格・曲線対応を独立に推定、中心線Chamfer/Fréchetで評価。マーカーの既存hybrid Chamfer 4.694、基準5.363。ボールペンは4.364対5.695。合成既知軌跡でも推定を検証したが、太線・交差・非対称ペン先では真の軌跡の不確かさが残る。[原報](https://github.com/laft222/Potter/blob/main/docs/phase1.1.md)

## Phase 1.2 — 複数筆記者と少数見本

5書体を用い、共有モデルと筆記者別モデルを比較。未知書体2種の適応を実施。最終Chamferは基準4.685、個人別RBF 3.294、選択した共有RBF 3.703。共有方式は基準より改善したが個人別RBFを超えない。変種240例の構造異常検出72→0。実際の反復筆記の分布ではない。[原報](https://github.com/laft222/Potter/blob/main/docs/phase1.2.md)

## Phase 1.3 — 手紙用の仮名

Klee Oneを基準書体に採用。181字のうち167字は直接推定、14字は補正した推定線。仮名のみの文章、形状・配置の揺らぎ、構造ガードを実装。既定強度0.44で517/543例に変形が残り、新規構造異常0/543。Klee Oneの直接推定は未知字の学習成果と区別。[原報](https://github.com/laft222/Potter/blob/main/docs/phase1.3.md)

## Phase 1.4 — 運筆シミュレーション

止め・払い・はね、速度、荷重、線幅、濃さの時間軸を追加。A1 miniの暫定制約を比較。8mmの39字礼状で理想約66秒、機械制約付き約180秒。実機と人手評価は未実施。[原報](https://github.com/laft222/Potter/blob/main/docs/phase1.4.md)

## Phase 2 — 常用漢字

2,136字の生成に拡張。Klee One学習1,782字、独立テスト224字で基準Chamfer 2.574、階層RBF 1.651、階層GNN 1.652。検証でGNNを採用。仮名モデルと文章・運筆を統合。実測軌跡との一致は未確認。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.md)

## Phase 2.1 — 揺らぎと適応制御

文字・画・配置・速度・荷重の揺らぎを分離し、反復比較を導入。強度3で新方式の変動距離2.113、480/480字に変動が残った。50字見本でNew Tegominの平均距離5.057→2.836、適当ポエム4.994→3.227。実測反復は未検証。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.1.md)

## Phase 2.2 — Web検証環境

生成スタジオ、反復、未知文字、筆跡転移、階層変形、運筆、結果表示を実装。白地黒の一定幅SVG表示、Phase 2.1と全筆画座標が一致。モデル学習の更新ではなく可視化・監査機能の追加。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.2.md)

## Phase 2.3 — SDT比較

公式日本語SDTの推論をCPUで実行し、12・50・100字の見本を比較。66字の参考評価でSDTは字形Chamfer 5.846、画数一致29/66。筆画RBFは2.599、66/66。SDT＋階層RBFも既存方式を超えず、既存の手紙向け生成を維持。自由筆順・連筆は将来の研究候補。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.3.md)

## Phase 2.4 — 実際の紙画像からの学習

日本語のボールペンメモ、OCR・領域抽出、中心線推定から3人分の試験用プロフィール。4人の取り置き比較で基準の字形Chamfer 4.625、画像幾何4.431、幾何＋SDT特徴4.377。小差のため幾何転移を既定に。複数の独立文章と本人の反復評価が必要。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.4.md)

## Phase 2.5 — 文章配置・特徴合成

部品・画・内部余白・字間の筆記者別合成、横／縦書き、濁点半濁点の処理を追加。礼状の仮名／漢字高さ比0.90→0.66。濁点の過近接を抑制。字間の予測改善は小さく、人手評価は未実施。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.5.md)

## Phase 2.6 — 継ぎ目・英数字・展示

IngCrowdの未使用24ページから346領域（学習247、検証99）採用。継ぎ目の接線調整、英数字の字間調整。礼状の8度以上の対象継ぎ目44→9、英数字列の平均字間38.93→21.86。独立の字形Chamfer 5.920→5.919でほぼ同等。UIに筆跡展示を追加。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.6.md)

## Phase 2.7 — 実原稿の軌跡再利用

A階層変位、B原稿軌跡、C直接SDT、D併用。確認済み紙の既知字でA 5.325、B 5.027。未知字16領域はD 3.977、A 4.085だが、自動選別43領域と別文章ではAが安定。3人以上の信頼できる既知字はB、それ以外はAという自動規則を設定。独立検証は必要。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.7.md)

## Phase 2.8 — 漢字部品の階層と組立て

再帰的な構成木、部品形状／配置分離、類似部品、GNN、構造最適化を比較。確認済み138領域でAの字形Chamfer 3.979、F 4.053、旧組立てB 4.430。14〜17画の小規模条件で新方式が改善したが全体はAが最良。Web「漢字の部品」で階層・元原稿を確認可能。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.8.md)

## Phase 2.9 — 筆記者固有の部品と空間配分

JaWildText18ページを追加。全体学習683領域・266字・40人、検証47領域、評価180領域。部品の形・配置・標準座標への依存度を分離。A 4.173／交差0.022、E 4.985／交差1.939。Fは構造補正で交差0.022だが、52/180領域でAに戻る。識別実験は2筆記者・95部品に限りAとF 65.3%。常用漢字2,136字で画数欠落0件、Fの全体フォールバック801字。検証でAとconditionalを選択。74件のPython試験OK、ブラウザ試験の記録あり。[原報](https://github.com/laft222/Potter/blob/main/docs/phase2.9.md)

## 現在の結論

開発は、画像に近い字形から、筆順付き座標、筆記者適応、文章配置、部品再利用へ進んだ。部品独立方式が階層変位を全面的に上回ることは確認されていない。将来のPhaseはこの文書で決定しない。
