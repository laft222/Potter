# Phase 2.9 部品の筆跡と相対空間配分

引き継いだ分割と学習資産を使い、中心軌跡、部品の集約と拡縮、構造補正、文章配置までを工程別に再分析した。[Phase 3.0の診断](phase3.0.md)

手書き原稿を追加し、同じ人が別の漢字で書いた部品から、その人の形や組み立て方を学べるようにした。標準字形の座標を使わずに組み立てると、全体では部品のサイズ比と接続が悪化した。筆記者の識別でも従来方式に勝てず、実用の既定には階層変位を選んだ。部品の形・配置を別々に調べる方式は、CLIとWebで切り替えられる。

[同じ部品を含む漢字](../runs/phase2.9/examples/families.png) · [複雑な字を含む文章](../runs/phase2.9/examples/complex.png) · [同じ礼状](../runs/phase2.9/examples/letter.png) · [部品のサイズ比・筆跡・基準依存度の比較](../runs/phase2.9/examples/metrics.png)

## 学習方法と原稿

- 部品の形は元の縦横比を保った筆画列として保存する。部品名・画数と文脈で取り出し、同じ筆記者の別の漢字を優先する。実例のまま使う方式、クラスタ内の代表を使う方式、全体の傾向と筆記者差を見本の字数で重みづけする方式を比較した。検証用の部品形状誤差は **3.202、3.104、3.004** で、条件付き推定を選んだ。未知部品には下位部品、画数と筆画種の並びが一致する見本、既存の変位を順に使う。距離の評価には長さの比、曲がり、角度、接続に近い距離、密度・余白、縦横比、重心を含めた。[部品の観測数](../runs/phase2.9/observations.csv) · [原稿・出所つきの部品](../runs/phase2.9/components.json.gz)
- 相対配置は、親に対する幅・高さ・中心を条件付き回帰で推定する。筆記者全体の傾向に部品別の傾向と筆記者別の残差を加える。左右・上下では兄弟部品で同じ幅・高さの予算を分け、推定した余白と重なりを保つ。囲みでは重なりを許す。基準への依存度0では明示された構成・筆順・筆画種を入力とし、部品の位置と大きさは手書き原稿から学んだ値で決める。観測不足で変位へ戻した筆画には基準形状の影響が残る。Fの補正は接続と交差を検査し、問題のある画から置き換える。解消できない場合は形を混ぜるかAへ戻す。[実例の部品幅と高さ](../runs/phase2.9/examples/part-ratios.json)
- JaWildTextの18ページを追加した。全体学習は **683領域・266字・40人**（Phase 2.8の405領域を含む）。検証は47領域・1人、評価は180領域・100字・12人。うち対象字を全体学習に含めなかった領域は82件。別ページ・別文字の見本で評価側の2人に適応した。追加評価55領域のうち、誤ラベルや主要部品が欠けた13領域は目視で除外した。同じ筆記者でも適応見本と評価で文字を重ねず、別人の適応見本は推論に渡さない。学習用の自動分割には誤差が残り得る。軌跡は静止画像からの推定。IngCrowdを含むモデルと見本は非商用研究用。[対象と画像ハッシュ](../runs/phase2.9/split.json) · [JaWildText・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext) · [IngCrowd・CC BY-NC 4.0](https://huggingface.co/datasets/IngCrowd/japanese-handwriting-office-memo/tree/1dc3f80b0ef2845fb48ee2e084d870e3f1f4f30c) · [KanjiVG・CC BY-SA 3.0](https://kanjivg.tagaini.net/)

## 同条件での比較

AとBも同じ全体学習データで再学習した。BはPhase 2.8のD（部品配置を先に決める方式）。形状Chamferは、位置と大きさを揃えた生成線と原稿の画像骨格の距離。サイズ比誤差は兄弟部品の幅・高さの対数比の平均絶対差。交差は推定参考軌跡に対し増えた回数の一字平均。

| 方式 | 原稿との字形Chamfer ↓ | 部品サイズ比誤差 ↓ | 追加交差／字 ↓ |
|---|---:|---:|---:|
| A 階層変位 | 4.173 | 0.219 | 0.022 |
| B Phase 2.8部品生成 | 4.265 | 0.259 | 0.694 |
| C 筆記者別の部品形状 | 4.289 | 0.263 | 0.711 |
| D 相対空間配分 | 4.885 | 0.362 | 1.761 |
| E 基準座標なしの部品組み立て | 4.985 | 0.389 | 1.939 |
| F 部品形状・配置・構造補正 | 4.332 | 0.225 | 0.022 |
| 参考 階層GNN | 4.148 | 0.234 | 0.106 |

- **複雑字。** 14〜17画の18領域ではA **4.206**、B **3.878**、F **4.187**。Bでは追加交差が平均1.167回あった。18画以上の6領域ではAとFが **3.210** で、Fは全例でAに戻った。階層GNNの全体字形距離は最小だが、部品サイズ比と構造ではAが良かった。既定は検証用集合で複数指標を用いて選んだ。[全指標](../runs/phase2.9/methods.csv) · [画数別](../runs/phase2.9/complexity.csv)
- **別の字に書き癖を移せたか。** 本人と別人に同じ部品を含む別字が各2字以上ある未学習字を比較した。2人の評価原稿の95部品で、本人の生成線が対照の筆記者の生成線より原稿に近かった割合はA **65.3%**、B **56.8%**、C **44.2%**、E **48.4%**、F **65.3%**。CはBより本人の部品との絶対距離を縮めたが、別人との区別はむしろ弱くなった。この測定は2人の原稿内で反復する部品に限る。[筆記者比較](../runs/phase2.9/writer-identification.csv) · [部品別の比較](../runs/phase2.9/component-transfer.csv)
- **どこで特徴が弱くなったか。** Bの203部品で、採用実例と複数実例を混ぜた形の差、元の縦横比を配置枠へ写す際の変化、基準形状と評価用軌跡への距離を記録した。元の部品を枠に合わせる処理で縦横比の対数は平均0.309変わった。同じ枠で実例を混ぜると評価用部品への距離は5.743から5.549に下がった。生成線と基準の距離は3.950だった。Eの未学習82領域では、座標依存度0・0.33・0.67・1で字形距離 **4.658・4.526・4.464・4.544**。中間値で距離が小さく、完全に外すと交差と寸法比が悪化した。Fは補正で部品への誤差が改善した一方、評価180領域の **52領域** でAに戻った。保持度の平均は **0.439**。[工程別の診断](../runs/phase2.9/stages.csv) · [元の部品と配置後の縦横比](../runs/phase2.9/examples/aspect.png) · [依存度の比較](../runs/phase2.9/anchors.csv)
- **常用漢字。** 2,136字でA・E・Fを生成して監査し、全方式で画数欠落は0件。追加原稿により、今回のタグ定義で同じ部品名・画数を観測できた種類は **233 → 319／1,002**、配置つきでは **312 → 442／1,650**。同じ筆記者が異なる字で繰り返した配置は132種類。40字の練習用文字列も自動選定し、303の部品と配置の組み合わせをカバーした。実筆記による採取や綺麗さ・可読性・自然さの人手評価は未実施。[全字監査](../runs/phase2.9/joyo-audit.csv) · [網羅率](../runs/phase2.9/coverage.json) · [練習用文字列](../runs/phase2.9/writing-prompts.json)

StrokeBankからは手書きの筆画を再利用する発想、LF-Fontからは部品別の筆跡、MX-Fontからは局所対応の考え方を参照した。今回は対応を筆画の並び・階層・配置タグで推定する。各研究の生成モデルや重みは利用していない。[StrokeBank](https://ut-austin-rpl.github.io/publications/papers/zong-iaai14-strokebank.pdf) · [LF-Font](https://ojs.aaai.org/index.php/AAAI/article/view/16340) · [MX-Font](https://openaccess.thecvf.com/content/ICCV2021/html/Park_Multiple_Heads_Are_Better_Than_One_Few-Shot_Font_Generation_With_ICCV_2021_paper.html)

## 再実行

既存の基準データとPhase 2.8までの成果物を使う。依存は `python -m pip install -e '.[phase28]'` と Inkscape。出力は `runs/phase2.9`。

```bash
plotter phase29 prepare --workers 3
plotter phase29 train
plotter phase29 evaluate
plotter phase29 audit
plotter phase29 gallery
plotter phase29 inspect 議 --method e --writer jawild_8 --anchor 0
plotter phase29 generate '感謝をお伝えします。' --method f --writer jawild_8 --variation 0.2 --motion
python -m unittest discover -s tests -v
plotter phase22 serve
```

実行したコンピューターで `http://127.0.0.1:8765/#component-style` を開くと、方式・筆記者・形状推定・基準への依存度を切り替えられる。部品を選ぶと、親に対する配置と参照した原稿を表示する。文章はSVG・JSON・PNGへ出力。運筆は従来のシミュレーションを利用する。[画面の見本](../runs/phase2.9/examples/web.png) · [学習済みモデル](../runs/phase2.9/model.json.gz) · [設定](../phase29.toml) · [テスト結果](../runs/phase2.9/tests.log)
