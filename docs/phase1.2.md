# Phase 1.2 仮名の中心軌跡と筆記者適応

5人に由来するフォントを使い、基準の仮名から各人らしい線の位置や曲がり方へ変えるモデルを作りました。学習時に見ていない2人でも、見本24字から別の仮名を生成でき、基準より推定軌跡に近づきました。同じ見本で筆記者ごとに学習した従来モデルには及びませんでした。変種の240例では、新たな交差や急な折れなどを検出した例が72件から0件になりました。今回比較できたのはフォントから推定した線です。本人がペンで繰り返し書いたときの自然さは未検証です。

[仮名だけのお礼状](../runs/phase1.2/examples/letter/variant-01.png) · [ボールペン字由来の「みかちゃん」を適応させた別例](../runs/phase1.2/examples/letter-mikachan/variant-01.png) · [基準・推定・生成の比較（New Tegomin）](../runs/phase1.2/examples/tegomin-comparison.png) · [同じ比較（Yuji Syuku）](../runs/phase1.2/examples/yuji-comparison.png)

## 入力から生成まで

1. 基準には KanjiVG の筆順・方向付き三次 Bézier 曲線を使用。フォントの輪郭から細線化した骨格を取り、筆画の接線と近さを使って骨格に対応付ける。字形全体のアフィン変換と筆画ごとの6節点の変位を推定する。複数の初期位置から候補を比べ、基準筆画の過度な変形を抑える。推定の信頼度0.48未満は、教師と適応の見本から除いた。
2. 教師は対応する筆画の変位。字全体の配置、構成要素・筆画の役割、始終点、方向、曲がり方を記述する。近接と接続・交差を加えた特徴も比較し、GNNでは筆画間の2種類の辺として用いる。線幅と輪郭を使うのはフォントからの軌跡推定まで。モデルの入力と出力は位置・形状の幾何量。
3. 共有モデルは複数筆記者から筆画変位の共通傾向を学ぶ。新しい筆記者の見本について、共有予測からの残差を正則化して Writer Embedding を作る。未見字の生成は基準曲線と保存した共有モデル・Embeddingから行う。
4. 筆画を連続曲線として変形し、接続点を補正する。変種は残差の低ランク分布からサンプリングする。新たな交差・急な折れ・反転、接続喪失、過度な長さ変更や枠外があれば変位を弱める。条件を満たさない場合は標準形を返す。実測の反復データを指定した場合は、同一筆記者・同文字の反復差から変動を学習できる。

基準1単位は筆記枠の109分の1。ストローク数・筆順・方向は基準の対応を前提にする。フォントから推定した線、実測の線、基準線、生成線は別のデータとして扱う。基準データは固定リビジョンを使用し、生成物に帰属情報を記録した。[KanjiVG、CC BY-SA 3.0](https://kanjivg.tagaini.net/) · [設定と固定リビジョン](../phase12.toml)

## 教師データと取得条件

| 筆記者由来のフォント | 推定字数 | 閾値未満 | 出典・条件 |
| --- | ---: | ---: | --- |
| たぬき油性マジック | 175 | 3 | 作者が油性マーカーで書いた紙のスキャン。作者の個別利用条件。[配布元](https://tanukifont.com/tanuki-permanent-marker/) · [利用条件](https://tanukifont.com/fonts-user-policy/tanukimagic-readme-txt/) |
| みかちゃん | 174 | 1 | 作者のボールペン字をスキャンして作字。独自条件。[作者インタビュー](https://forest.watch.impress.co.jp/article/2003/01/23/whocreate14.html) · [配布条件](https://www.kanji-free-font-gallery.com/mikachan/) |
| 適当ポエム | 181 | 2 | 作者一人のペンによる自然な筆記から作字。OFL 1.1。[固定版とライセンス](https://github.com/Hagi42/TekitouPoem-Font/tree/3b35489449ea5625e51de75f78ca50a9ede8f4d1) |
| New Tegomin | 175 | 0 | 5 mm 方眼上の手書きを明朝体として調整。OFL 1.1。最終評価・文章例。[固定版とライセンス](https://github.com/nagamaki008/NewTegomin/tree/9d26cf25b8831ea3a600e740dd6ecafb89409159) |
| Yuji Syuku | 181 | 0 | 書家 Yuji Kataoka による字形。OFL 1.1。最終評価。[作者リポジトリ](https://github.com/Kinutafontfactory/Yuji) · [使用版](https://github.com/google/fonts/tree/f6a4e8a8247cd8382551b8c2926fae6b650df6f0/ofl/yujisyuku) |

合計886字を推定。閾値未満6字を教師に採用せず、残り880字から筆記者・文字群の分割に従って教師と見本を選んだ。先行実験のフォントはその保存済みファイルを使用。追加の3書体は取得URLと SHA-256 を固定し、ライセンス文をローカルにも保存した。内訳と未収録文字は `dataset.json` および `teachers/*.json` に記録した。[実験設定](../phase12.toml) · [対象データ](../runs/phase1.2/dataset.json)

- 東京農工大の TUAT HANDS は日本語のオンライン筆記を含む。Nakayosi は筆記者の識別と仮名評価の候補。取得は利用条件に沿った申請が必要で、今回の実験に使える利用許可付きファイルは確保できなかった。[データベース概要](https://web.tuat.ac.jp/~nakagawa/database/en/about.html) · [Nakayosi](https://web.tuat.ac.jp/~nakagawa/database/en/about_nakayosi.html) · [申請手順](https://web.tuat.ac.jp/~nakagawa/database/jp/proc.html)
- SDT の公開実装には日本語データへの配布リンクがある。配布データについて筆記軌跡の独立した再利用条件まで確認できなかったため使用していない。OAHaS の公開集計データで確認したのは筆記時間などで、筆順付きXYの学習には利用できなかった。Tomoe の公開筆画ベクトルは、収録した線の実測方法や筆記者別反復を確認できなかった。[SDT 公開実装](https://github.com/dailenson/SDT) · [OAHaS](https://osf.io/gver2/) · [Tomoe](https://github.com/hiroyuki-komatsu/tomoe_data)
- 文字の構造と筆記者の特徴を分ける設計は Dai らの SDT を、オンライン筆記における形と運筆の取り扱いは Kotani らの BRUSH を参照した。比較した MLP・GNN は本実験で学習した。[Dai et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html) · [Kotani et al., ECCV 2020](https://dsd.cs.brown.edu/)

## 独立した文字と筆記者での結果

同じ音のひらがな・カタカナ、濁音・半濁音・小書きを同じ群に置き、乱数12026で学習29群・モデル選択9群・最終評価12群に固定した。モデル選択は3筆記者で1人ずつ取り置いて実施。最終評価の2筆記者は共有モデルの学習と手法選択のいずれにも使用していない。最終評価は各40字、計80字。見本は別の文字群から取り、同じ文字を使ってPhase 1.1の統計・構造補正とRBFを筆記者ごとに再学習した。以下の距離は小さいほど推定参考軌跡に近い。

| 手法 | 選択用 筆画Chamfer | 最終 筆画Chamfer | 最終 Fréchet |
| --- | ---: | ---: | ---: |
| 基準 KanjiVG | 5.424 | 4.685 | 9.899 |
| Phase 1.1 統計・構造補正 | 4.442 | 3.382 | 7.666 |
| Phase 1.1 RBF | 4.340 | **3.294** | **7.551** |
| 共有統計 | 4.425 | 3.414 | 7.954 |
| 共有 RBF・従来特徴 | 4.338 | 3.724 | 8.280 |
| 共有 RBF・筆画の役割と全体配置を追加 | 4.290 | 3.681 | 8.175 |
| 共有 RBF・始終点と曲率も追加（採用） | **4.270** | 3.703 | 8.203 |
| 共有 RBF・近接関係も追加 | 4.313 | 3.596 | 8.125 |
| MLP | 4.403 | 3.802 | 8.515 |
| GNN | 4.452 | 3.807 | 8.547 |

選択用データでは筆画の役割・始終点・曲率の追加で改善した。近接関係の追加、MLP、GNNはそこでさらに改善しなかった。採用した共有RBFの最終始点・終点誤差は5.599・6.422。旧RBFは4.983・6.048だった。採用手法の筆画Chamferは、見本0字 **4.619**、4字 **3.976**、12字 **3.731**、24字 **3.703**。見本として使った字の再現は **3.013**（48字分）。共有学習に参加した3筆記者の未学習120字では、採用手法 **4.273**、旧RBF **4.613**、基準 **5.714**。未見の筆記者と既知の筆記者で改善の方向が異なった。

始終点の変位を保ってその間を線形補間した場合と比較すると、非線形変形で最終筆画Chamferは **3.744 → 3.703**、Fréchetは **8.021 → 8.203**。既知筆記者の未学習字ではそれぞれ **4.443 → 4.273**、**9.592 → 9.463**。非線形変形の転移は、筆記者や評価指標によって差がある。[モデル別](../runs/phase1.2/benchmark/models.csv) · [文字別](../runs/phase1.2/benchmark/characters.csv) · [筆画別](../runs/phase1.2/benchmark/strokes.csv) · [分割と全指標](../runs/phase1.2/benchmark/report.json)

## 推定・筆画の失敗例

- **す・ず。** 固定の筆順・筆画数に対し、太マーカーの接触部やループの骨格には複数の経路候補がある。骨格から推定線までの90パーセンタイル距離は、マーカーの「す」で **18.17 → 14.31**、「ず」で **15.26 → 9.39**。新しい信頼度は **0.244・0.302** で教師から除外。「みかちゃん」の「ず」も **10.43 → 7.70** まで下がったが信頼度 **0.371** で除外した。これらは推定線と骨格の整合の変化。
- **筆記軌跡が既知の対照。** 12字の既知の曲線を一定幅・斜めのペン先・非対称のペン先で描画し、旧・新の推定を比較。筆画Chamferはそれぞれ **0.449 → 0.459**、**0.617 → 0.632**、**1.974 → 1.986**。新方式による既知軌跡の復元精度向上は確認できなかった。
- **ト・ド。** 汎用の始終点・曲率・筆画の役割を使うモデルを検証した。旧RBFと比べ、マーカーの「ト」縦画の長さ誤差は **8.17 → 2.35**、「ド」は **9.34 → 3.43**。最終のNew Tegominの「ド」では **0.44 → 4.04**、Yuji Syukuの「ド」では **4.26 → 10.69**。未知筆記者の縦画には課題が残る。位置・長さ・構造の内訳はデータに収録した。[失敗例と筆画指標](../runs/phase1.2/benchmark/focus.json)

## 変種と文章

最終評価の80字から各3変種を同じ乱数で作り、生成後の点検を適用した場合と比較した。標準形に対し交差、自己交差、接続喪失、急な折れ、方向反転のいずれかが増えた例は **72/240 → 0/240**。**232/240** は変化を維持し、8例は標準形に戻した。変種の標準形からの平均距離は **2.015 → 1.555**。これは一定密度で曲線を評価した構造指標で、実際の反復筆記の分布、可読性や人間らしさの被験者評価は未実施。実測の反復に合わせた調整は、筆記者と同じ字の複数回のXYデータが必要。

New Tegominの見本24字から、一定線幅の仮名だけのお礼状の標準形と3変種を作った。3行37字の各版は曲線の継ぎ目・枠外の自動検査を通過し、各変種で35字に変化を残した。同じシードからSVG・PNG・JSONをバイト単位で再現できた。文中には適応用の見本と評価群の文字が両方含まれる。共有学習に参加した、ボールペン字由来の「みかちゃん」についても同文を生成した。正式な人手評価は行っていない。[文章4版の索引](../runs/phase1.2/examples/letter/index.json) · [みかちゃんの文章4版](../runs/phase1.2/examples/letter-mikachan/index.json) · [すずトドミの4版](../runs/phase1.2/examples/focus/index.json)

## 再実行と筆記者の追加

Python 3.11 以上でリポジトリのルートから実行する。KanjiVGとたぬきフォントは `plotter fetch` で取得できる。「みかちゃん」は配布元の条件を確認して使用版を `data/Mikachan-Regular.ttf` に置く。Phase 1.1 の保存済み推定は設定に記載した2書体の初期候補として読み込むため、同じ旧成果物が必要。追加した3書体とライセンス文は `prepare` が取得し、ハッシュを照合する。結果の既定パスは `runs/phase1.2`。別の結果を保管する場合は `phase12 --results <path>` を各サブコマンドの前に指定する。

```bash
python -m pip install -e .
plotter phase12 prepare
plotter phase12 benchmark
plotter phase12 sheet --out runs/phase1.2/examples/tegomin-comparison.png
plotter phase12 generate --text-file runs/phase1.2/examples/letter.txt --seed 12026 --variants 4 --out runs/phase1.2/examples/letter
python -m unittest discover -s tests -v
```

ローカルの手書きフォントから `adapt --font path/to/handwriting.ttf --writer writer01 --characters 'あいうえおカキクケコ' --out my-profile.json`、実測値から `adapt --samples path/to/pen.json --out my-profile.json` を実行する。続けて `plotter phase12 generate --profile my-profile.json --text 'おめでとうございます' --variants 4 --seed 12026 --out my-output` を実行する。保存モデルと基準データから SVG・JSON・PNG を出力し、JSONには筆画順とペンの上げ下げを記録する。適応の見本は、別の文字への生成精度を確認できるように選ぶ。

実測入力は `schema_version` が1、`coordinate_system` が `kanjivg_109_top_left` のJSONとする。筆記者ID `writer_id`、出典・利用条件・計測方法を記載した `provenance.source`・`license`・`measurement`、測定レコードの配列 `records` を持たせる。各レコードは仮名1字の `character`、一意の `sample_id`、筆順に並べた `strokes`。各筆画を筆記順の `[x,y]` の配列で指定し、筆画数・順序・方向を基準と対応させ、左上原点で各座標を0〜109に揃える。同じ字の反復は別の `sample_id` で記録する。共有学習にも使用する場合は、設定に `[[observed]]` を追加して `id` と `file` を指定する。共有学習・最終検証に使う筆記者のIDも実験設定に記載する。

[共有モデル](../runs/phase1.2/population.json) · [筆記者プロファイル](../runs/phase1.2/profiles/) · [テスト結果](../runs/phase1.2/tests.log) · [既存成果物768点の照合用ハッシュ](../runs/phase1.2/legacy-sha256.txt)
