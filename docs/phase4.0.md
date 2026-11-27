# Phase 4.0 筆圧・筆記速度・筆記具の物理モデル

運筆と描画をブラウザの文書作成で使えるようにした。 [Phase 5.0 Plotter Studio](phase5.0.md)

Phase 3.12の字形と筆順を使い、同じ中心軌跡から時刻・相対筆圧・速度を生成した。動作のJSONを一度作れば、油性とゲルで描き直せる。曲がりで速度が落ち、払いで相対荷重を早めに抜く動作をモデル化した。画像では折れと重なりの白抜けを抑え、筆記具ごとに濃度と輪郭の変化を出した。 [Phase 3.12の比較基準](phase3.12.md) · [フェーズ一覧](INDEX.md)

![同一文章、同一中心軌跡、平均線幅を揃えたPhase 3.12・油性・ゲルの比較](phase4.0-results/daily.png)

## 動作と描画のデータ

入力は従来の筆順付きBézier JSON。同じ曲線を所定の許容誤差でサンプリングし、連綿が指定されているときは複数の筆画を一回のペン接触として扱う。次の筆画へは、速度と加速度が両端でゼロになる五次式の弾道でペンを移動する。接触と離筆のブロック境界で時刻・XY・速度を共有する。接触中の加速度は生成した速度から数値微分した。

| ファイル | 収録内容 |
| --- | --- |
| `*.json` | 既存の中心軌跡JSON。元の字形と筆順 |
| `*.motion.json` | 接触・空中移動ごとのXY（mm）、絶対時刻（秒）、相対筆圧、速度と加速度のXY成分、進行方向、ペン軸の傾きと方位 |
| `*.film.json` | 動作を参照するハッシュ、接触時の線幅（mm）、光学濃度の代理量、ペン先の形、顔料 |
| `*-center.svg` と `*.png` | 編集可能な中心軌跡と、紙にインクを置いた描画 |

紙面の1単位を0.1 mmとする仮定をJSONに明記した。XYは入力曲線から算出し、接触時刻と速度・加速度・相対筆圧・ペン軸の角度は生成値として記録する。ハッシュで同じ中心軌跡の別の動作を区別できる。圧力を力の単位に換算するには、筆記具・紙・センサーで別途校正が必要。

以下は筆圧の学習補正を加えた比較方式Gの出力。 [動作例の描画](phase4.0-results/motion-example.png) · [中心軌跡SVG](phase4.0-results/motion-example-center.svg) · [従来互換の座標JSON](phase4.0-results/motion-example.json) · [動作JSON](phase4.0-results/motion-example.motion.json) · [油性の描画JSON](phase4.0-results/motion-example.film.json) · [ゲルの描画JSON](phase4.0-results/motion-example-gel.film.json)

## 時間の付け方と筆圧

中心軌跡に沿った速度には、Phase 1.4の対数正規パルスと加減速上限を再利用した。曲がりが強い箇所は速度を落とし、払いとはねでは終盤の加速を許容した。すべての生成接触は境界で速度ゼロになる設計なので、払いの加速は離筆の直前までの変化を表す。速さとは別に、接触後の荷重の立ち上がり、折れに伴う荷重、終端の解放、連綿の軽い接触を作り、時間定数で反応を平滑化した。点には停止したまま荷重を加える場合もある。 [Flash・Hoganの最小ジャーク](https://pubmed.ncbi.nlm.nih.gov/4020415/) · [Plamondon・Djiouaの運動モデル](https://pubmed.ncbi.nlm.nih.gov/17023083/) · [曲率と速度の関係が成立する条件](https://pubmed.ncbi.nlm.nih.gov/9844558/)

指定の四文の184接触をシミュレーションした。再サンプリングした中心軌跡の偏差の上限は0.0246 mmで、接触と離筆の位置・速度の継ぎ目は0。筆画の中ほどで比較した生成速度の中央値は、高曲率箇所が26.9 mm/s、低曲率箇所が43.1 mm/s。走り書きメモの接触速度の95パーセンタイルは63.9 mm/sだった。これらはモデル上の値。 [文書別の運動と線幅](phase4.0-results/motion-metrics.csv)

![折れでの減速、荷重、油性・ゲルの線幅と濃度、その後の離筆](phase4.0-results/time-series.png)

![とめ、払い、はね、点の時系列例](phase4.0-results/gesture-timing.png)

## ペン先・インク・紙

球状の接触域は相対荷重のべき乗で広がり、ボールに相当する設定値で飽和する。走行中に移るインクと補給を一次の収支で計算して、低速域では紙への広がりを加えた。ペン軸の向きから接触域をわずかに伸ばし、油性には紙上の微細な濃度変化を多めに、ゲルには流量と広がりを多めに設定した。重なりはパスを一度掃引してから別々の接触分だけ濃度を加える。同一筆画内のサンプルを細かくしても、その数に比例して濃くならない。粘度、紙の吸収率、実製品のボール径は、比較を構成するためのパラメータで実機から同定していない。 [Kimほかの紙上のインク流動](https://doi.org/10.1103/PhysRevLett.107.264501)

同じ時系列で群青寄りのゲルと黒の油性を描画した。指定四文では長さ加重平均を両方0.364 mmに揃え、油性の幅の10〜90パーセンタイルは0.313〜0.388 mm、ゲルは0.325〜0.382 mmだった。色はペンの仮想設定。下の拡大図では、旧方式の交差付近の描画の欠けと、波形を過剰に加えた負例も見られる。 [文書・筆記具別の集計](phase4.0-results/motion-metrics.csv)

![同じ動作、同じ平均線幅の油性とゲル](phase4.0-results/pens.png)

![最初の行の拡大。連続曲線を途中で止めずに描き、折れと重なりを比較](phase4.0-results/ink-closeup.png)

## 実データの利用と先行研究

- **My Text in Your Handwriting（2016）** は走査画像から線の厚さ・濃度・字間を扱う。公開実装の線グラフ構造と描画条件を参照した。旧実装はディレクトリごとにライセンスが異なり、C/C++とSciPy Weaveを使う。本実験では移植せず、自前の中心軌跡と描画を分離した。 [論文と補遺](https://reality.cs.ucl.ac.uk/projects/haines/haines16handwriting-and-supplement.pdf) · [公開コード](https://github.com/thaines/helit/tree/master/handwriting)
- **OnOff（arXiv:2608.03198）** は軌跡と筆記具を分離し、速度由来の相対圧力と微分可能な筆の描画を組み合わせる。対応データは既存のオンライン軌跡から合成したもの。確認時点の公式ページでコードとデータは公開予定。今回は油性とゲルの差に絞り、転移した重みは使っていない。 [論文](https://arxiv.org/abs/2608.03198) · [公開状況](https://seonmip.github.io/onoff/)
- **日本語の記録**では、HANDS-kuchibue、HANDS-kondateの配布条件を調べた。Kondateには研究用の小さな無償枠があるが、利用と再配布に条件がある。従来使用した日本語の実測中心線だけでは筆圧・時刻・同一筆記の紙画像を揃えられない。今回の実験で使った日本語資料はJaWildTextの原稿画像。 [Kuchibue](https://web.tuat.ac.jp/~nakagawa/database/en/about_kuchibue.html) · [Kondateの利用条件](https://web.tuat.ac.jp/~nakagawa/database/en/kondate_proc.html) · [JaWildText固定版・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa)
- **相対筆圧の学習**では、公開されたドイツ語のS Penデータ（配布元のMIT表示）を使った。収録ファイルのSHA-256を固定し、重複した測定IDを除外したうえでセッション単位で分割した。筆画内の進捗、曲率の代理量、相対速度から回帰し、6セッション968筆画で学習、2セッション513筆画で評価した。取り置きの平均絶対誤差は、一定筆圧の0.128・0.130から0.098・0.094に下がった。入力は相対荷重とピクセル座標で、筆記者全体の独立性や日本語への転移は検証していない。統合方式では予測から筆画内の変化だけを取り出し、追加量を0.092以内に制限した。 [S Pen固定版](https://huggingface.co/datasets/finnbusse/handwriting-test/tree/119963c715393507f7106cb0eac470cd3b29d1f1) · [取り置きの誤差](phase4.0-results/pressure-fit.csv)
- **写真の線幅と濃度**は、元画像の二値化と細線化、距離変換、分岐付近の除外で計測した。44行を筆記者で分け、幅と濃度を行内の中央値で正規化。線幅から画像濃度を予測したFの補正は、取り置きで一定値の平均絶対誤差0.2406に対し0.2410だった。統合方式Gからは外した。写真に対応した力・時間の測定値はなく、同じ画像から両者を復元する評価は成立しない。 [原稿行ごとの測定](phase4.0-results/photo-fit.csv) · [採用前の係数](phase4.0-results/calibration.json)

![日本語原稿の線幅・濃度と、S Pen取り置きでの相対筆圧の誤差](phase4.0-results/captured-data.png)

## 比較結果

Phase 3.12の中心軌跡と筆順、文章、描画倍率、長さ加重の平均線幅を固定した。AはPhase 3.12の描画そのもの。B〜Gは同じ新しい描画器で比較し、FとGの相対荷重にのみS Pen由来の補正を加えた。Gの速度・時刻・中心軌跡はEと同じ。

| 方式 | 追加する情報 |
| --- | --- |
| A | Phase 3.12の描画 |
| B | 連続的な相対筆圧 |
| C | 生成速度と走行に応じた線幅・濃度 |
| D | 相対筆圧と速度の両方 |
| E | ペン先の接触・インク補給・紙への広がりと重なり |
| F | Eと実測S Pen由来の荷重補正、日本語の原稿写真で得た濃度補正 |
| G | Eと実測S Pen由来の荷重補正 |

![A〜Gと、過剰に周期変動させた負例](phase4.0-results/ablations.png)

| 文例 | Tesseract A / E / G | NDLOCR-Lite A / G |
| --- | ---: | ---: |
| 指定の四文 | 12.5 / 7.8 / 7.8％ | 0.0 / 0.0％ |
| 横書きの手紙 | 13.3 / 17.8 / 17.8％ | 実施せず |
| 走り書きのメモ | 10.7 / 10.7 / 17.9％ | 実施せず |
| 林の道を歩く例 | 5.6 / 5.6 / 5.6％ | 5.6 / 0.0％ |

文字誤り率には句読点を含めた。指定の四文では改善したが、手紙では悪化した。走り書きのメモではEが従来と同率で、Gでは「手紙」を「手和人移」と読んだ。誇張した周期変動の負例もNDLOCR-Liteでは0％になった。読み取り率を筆致の自然さや筆圧モデルの妥当性と同一視できない。 [OCR出力と画像ハッシュ](phase4.0-results/recognition.csv)

### 原稿と生成結果

取り置きのJaWildText 63番の1行を同じ本文で描画した。上段は紙・撮像・筆記具が異なるため、縮尺を揃えた下2段と同じ測定条件にはならない。紙の画像は生成より濃淡の幅が広い。画像から再抽出した濃度の10〜90パーセンタイルを各中央値で割ると、原稿は0.67〜1.51、Aは0.93〜1.23、Gは0.92〜1.22。線幅のばらつきにも差が残った。単一原稿の見え方を再現できたかは、線幅や読み取り率と別に評価する。 [同一本文の画像計測](phase4.0-results/same-text-paper-metrics.csv)

![取り置き原稿、同じ本文のPhase 3.12、Phase 4.0の油性](phase4.0-results/real-paper.png)

![横書きの手紙。Phase 3.12と油性・ゲルの比較](phase4.0-results/letter.png)

![走り書きの日常メモ](phase4.0-results/note.png)

![縦書きの手紙。各段を右の列から読む](phase4.0-results/vertical-letter.png)

![縦書きの日常メモ](phase4.0-results/vertical-note.png)

## 採否と次の検証

時間付きの軌跡と、そこから独立した描画データを採用した。油性とゲルの異なる輪郭・濃度、速度に応じた狭まりと折れでの減速を同じ字形で比較できる。既定は物理描画Eとし、異言語の学習補正Gは `--model G` を指定した場合に選べる。走り書きでの誤読と、実製品による校正の不足を踏まえた。書き慣れた人の筆致に見えるかは未評価。次は同一筆記を時刻・力・紙面画像で同時に測り、紙とペンごとに幅、濃度、重なりを校正する。そのデータで停止・払いや連綿の時間を検証し、紙原稿とあわせてブラインドで線の質感と可読性を評価する。

## 再実行

```sh
python -m pip install -e '.[online,phase312]'
plotter fetch
plotter phase30 prepare --workers 3
python -m plotter.phase40 --study --ndl
python -m plotter.phase40 --text '林の道を歩きます。' --pen oil --output runs/phase4.0/oil
python -m plotter.phase40 --motion-json runs/phase4.0/oil.motion.json --pen gel --output runs/phase4.0/gel
python -m unittest discover -s tests -p test_phase40.py -v
```

既存の `--page-json` 互換入力も使える。新しく本文から字形を作る際はPhase 3.12の文節解析を使い、`--parser off` で無効にできる。動作JSONの再描画は文節解析と軌跡生成を繰り返さない。比較は `phase40.toml` の設定で `runs/phase4.0/` に出る。SVGの字形と構造にはKanjiVG（Ulrich Apelと貢献者・CC BY-SA 3.0）が含まれる。 [Phase 4.0の設定](../phase40.toml) · [KanjiVG](https://kanjivg.tagaini.net/)

Phase 4.0の自動テスト8件はすべて通過した。全体テストでは161件を実行し、20件はスキップ、Phase 2.9の1クラスは旧モデル `runs/phase2/models/klee.json.gz` がないため初期化時にエラーになった。本文からの生成、同じ動作JSONのゲルでの再描画、従来JSONからの方式Gの再生成も確認した。
