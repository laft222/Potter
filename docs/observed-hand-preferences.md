# 手書き文章のブラインド比較

左右の画像を読んで、可読性、手書きとしての自然さ、書体の一貫性、文章全体のまとまりを別々に比べる。どちらも同程度なら引き分けにできる。生成方式は採点の後に照合できる。

## pair-01 手紙

![同じ手紙の左と右](observed-hand-results/preference/pair-01.png)

## pair-02 仮名

![同じ仮名文の左と右](observed-hand-results/preference/pair-02.png)

## pair-03 縦書き

![同じ縦書きの左右比較。各文は右の列から読む](observed-hand-results/preference/pair-03.png)

## pair-04 英数字

![同じメモの左と右](observed-hand-results/preference/pair-04.png)

## 選好の記録と生成への反映

1比較を `pair`、評価軸を `axis`、選んだ側を `choice` としてJSONに保存する。評価軸は `readability`、`naturalness`、`consistency`、`page`。選択肢は `left`、`right`、`tie`。

```json
[
  {"pair": "pair-01", "axis": "naturalness", "choice": "left"},
  {"pair": "pair-01", "axis": "readability", "choice": "tie"}
]
```

```bash
python -m plotter.observed_hand.preference rank \
  --pairs docs/observed-hand-results/preference/pairs.json \
  --votes votes.json --output runs/observed-hand/preference-rank.json
python -m plotter.observed_hand --text '駅の近くへ。' \
  --preference-ranking runs/observed-hand/preference-rank.json \
  --preference-axis naturalness --output runs/observed-hand/preferred
```

集計には各軸の得票数を残す。新しい生成器で選べる方式のうち、指定した軸で比較得点が最も高い方式を使う。掲載中の結果に人の採点はまだ含まれていない。 [左・右の対応表](observed-hand-results/preference/pairs.json) · [比較実験](observed-handwriting.md)
