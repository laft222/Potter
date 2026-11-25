# ボールペン字の再学習

作者本人の手書きをスキャンした「みかちゃん」9.0 の通常版を使用しました。ボールペン原稿と紹介される書体です。再配布版の TrueType Collection から通常版のフェイスを取り出しました。利用条件の転載では個人・商用利用と再配布が認められ、フォント自体の販売は改変版を含めて禁止されています。[作者インタビュー](https://forest.watch.impress.co.jp/article/2003/01/23/whocreate14.html) [筆記具の説明](https://cute-freefont.flop.jp/mikachan.html) [取得元](https://goodfreefonts.com/8528/) [利用条件の転載](https://www.kanji-free-font-gallery.com/mikachan/)

KanjiVG の筆画を元フォントの細線化画像に合わせ、位置、傾き、局所的な曲がり方の変位を抽出しました。140字・404筆画から変位を学習し、RBF カーネルリッジ回帰で未学習字に転移しました。取り置いた34字の輪郭は生成後の評価だけに使用しています。前回の取り置き35字のうち「ゔ」は輪郭が空のため除外しました。筆順と筆記方向は KanjiVG 由来です。

| 取り置き34字 | 平均輪郭 IoU |
| --- | ---: |
| 基準形状（共通の推定線幅） | 0.207 |
| 最良の統計手法（構造補正あり） | 0.286 |
| ハイブリッド | **0.311** |
| 評価用に各字の輪郭へ直接当てはめ | 0.764 |

ハイブリッドと統計手法の差は **+0.025**、文字グループでブートストラップした95%区間は **[+0.007, +0.044]** でした。「ド」の縦画位置など、他の文字から推定しにくい形状差が残ります。結果は一人の静的なフォントでの検証です。

## 再現

初回実験と同じ KanjiVG を使用します。データ取得済みのワークスペースでは次を実行できます。

```bash
plotter --config ballpoint.toml run --example 'けドミ'
plotter --config ballpoint.toml generate 'けドミ' --variants 4 --seed 2026
```

別環境では、[配布 ZIP](https://goodfreefonts.com/wp-content/uploads/2025/08/font_mikachan.zip) に含まれる `font_mikachan/mikachanALL.ttc` のフェイス0を FontTools で `data/Mikachan-Regular.ttf` に保存します。今回の保存には FontTools 4.61.1 と `font.recalcTimestamp = False` を使用しました。保存した TTF の SHA-256 は `a9b6d6fa3312780e479df81fae9e1ef9a3ba86500f95b3745a8a119e4e9db718` です。[設定](../ballpoint.toml)

[比較図](../runs/ballpoint/evaluation/ballpoint-summary-ja.png) · [評価 JSON](../runs/ballpoint/evaluation/report.json) · [文字別 CSV](../runs/ballpoint/evaluation/metrics.csv) · [モデル](../runs/ballpoint/model.json) · [生成例](../runs/ballpoint/generated/index.json)
