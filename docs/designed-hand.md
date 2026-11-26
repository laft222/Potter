# フェーズ報告　基本書体の設計と未設計字への展開

Phase 3.11 · [フェーズ一覧](INDEX.md)

部品の役割、筆画の省略、文節単位の字配りを後続のPhase 3.12で比較した。 [Phase 3.12の報告](phase3.12.md)

ひらがな46字、濁音・半濁音など26字、小書き12字、漢字50字の基本書体を作った。基本字形には筆順付きのBézier曲線を直接記述し、漢字の一部は描き起こした部品と個別に設計した配置から組んだ。揺らぎゼロで、指定の四文、手紙、日常のメモまで生成できる。指定四文はすべて、この設計データから出力した。 [選択式の生成コマンド](#再実行)

![揺らぎなしで生成した指定の四文](designed-hand-results/daily-ink.png)

[線幅付きSVG](designed-hand-results/daily.svg) · [中心軌跡SVG](designed-hand-results/daily-center.svg) · [筆順、進行方向、部品の出典付きJSON](designed-hand-results/daily.json)

![赤点が筆画の始点。線は中心軌跡](designed-hand-results/daily-center.png)

## 目的と結論

前回の方式は、実測の代表字形と軌跡の省力化によって反復の安定性を確認した。今回は字形と運筆を直接設計し、揺らぎなしで日常文を作り、設計した筆画や部品を別の文字へ転用できるかを検証した。 [前回のフェーズ報告](mature-hand.md)

| 検証項目 | 結果と実装上の判断 |
| --- | --- |
| 基本字形と再現性 | 指定の四文は64字すべてを設計データから生成できた。筆順と進行方向をSVG・JSONに収録した |
| 未設計字への展開 | 21字・39部品の字単位の取り置きでは、部品枠の平均誤差が規則配置の3.30から回帰配置の1.95に下がった。部品を共有する16字を新たに生成した |
| 運筆の連続性 | 字内の筆画接続を文脈に応じて選べる。字をまたぐ実線は読み誤りが増えた対照実験を踏まえ、選択式とした |
| 日常文の読みやすさ | 設計固定後の2文書で、Tesseractの誤りは規則配置の6・4件から回帰配置の5・3件に減った。NDLOCR-Liteは両方式で全文を読み取った |
| 自然さ | 原稿・書簡との比較画像を公開した。熟練した日常筆記としての自然さと、読み手による誤読の頻度は未評価 |

## 基本書体の一覧

縦画を立て、横画のわずかな上がりと折れの丸みを共通にした。仮名は終筆を細くし、円弧の折り返しを残した。濁点・半濁点は右上に配置し、本体の下側の輪は残す。漢字は旁の空間を広く取り、複雑な字の内側では同じ細さでも線が詰まらないようにした。画面の太さは線長と画内の位置に応じた描画設定。

![基本ひらがな46字の一覧](designed-hand-results/hiragana.png)

![濁音・半濁音・ヴに対応する「ゔ」と小書き12字](designed-hand-results/kana-variants.png)

![設計した頻出漢字50字](designed-hand-results/kanji.png)

![り・き・さ・はを、前後に空白を置いて各5回生成した例](designed-hand-results/repeat.png)

## つなぐ位置と離す位置

「き・さ」は下の曲線に戻る筆画を独立させる形と、戻りをたどってそのまま書く形を設計した。「り」は一筆と二筆を用意し、連続形でも最初の短い立ち上がりを残した。「ま・は・ほ」は接触回数を保ち、円弧の閉じ方と終筆の方向を別に描いた。言偏では中段の二横をつなぎ、口の左端を残した。さんずいは上の点と下の二画の位置関係を保ち、下の二画をつなぐ形を用意した。しんにょうは折れから底の払いに移行する。最初の試作では折れが旁に寄りすぎたため、左に収める形に描き直した。以下の色分けは画の順序、点は始点。 [教科書の「き」「さ」の異体例](https://crd.ndl.go.jp/reference/entry/index.php?id=1000237298&page=ref_view) · [光村図書の点画の連続・変化・省略](https://www.mitsumura-tosho.co.jp/kyokasho/c-shosha/material) · [しんにょうの書き方](https://kanjibunka.com/kanji-faq/jitai/q0099/) · [文化庁の手書き字形資料](https://www.bunka.go.jp/seisaku/kokugo_nihongo/kokugo_shisaku/joyokanjihyo_sakuin/)

![上段が楷書の基準形、中段が設計した分離形、下段が設計した連続形](designed-hand-results/stroke-order.png)

## 未設計字への展開

未設計字では、KanjiVGの部品名と順序を読み、画順を崩さず置換できる部品を描き起こした曲線で組む。まったく同じ字の座標を学習に入れず、部品の場所・大きさと設計した位置の差を、39個の配置から正則化回帰で学んだ。同じ部品・役割の観測がある場合、残差を縮約して追加する。「計・記」の言偏、「河・江・湖」のさんずい、「送・通・造」のしんにょうでは、設計した運筆自体を再利用する。曲線の接線と端点はその部品の描き方に由来し、置き場所に応じて拡縮される。

| 部品の置き方 | 39部品の取り置き配置誤差 ↓ |
| --- | ---: |
| 子部品の標準枠に描き起こした線を配置 | 3.30 |
| 2隠れ層の小型MLPで枠を推定 | 2.15 |
| 正則化回帰と部品別残差 | 1.95 |

設計済みの21字から1字ずつ外して再学習し、その字の設計枠を正解として4辺の平均絶対誤差を100単位の枠で計測した。MLPは部品別残差を持たない座標回帰の比較。回帰配置は規則配置に対して39部品中33部品で改善し、6部品で悪化した。最も悪化したのは「注」の上部の点で、4.54から6.24に増えた。未設計16字の図は転用の実例で、対象字の設計枠を正解に使う取り置き評価とは別の条件。既知部品で覆えない場合は、部分補完とKanjiVGのみの補完をJSONに記録する。 [文字と部品別の検証](designed-hand-results/transfer-validation.csv) · [未設計16字の各出典](designed-hand-results/unseen.csv)

![未設計16字。上から楷書の基準、設計部品と規則配置、設計部品と学習した配置](designed-hand-results/unseen.png)

## 文章内での連続筆記

隣接する字の終筆・始筆・接線と画同士の間隔から、分離形と連続形を動的計画法で選ぶ。空白、句読点、改行に間隔の区切りを持たせ、漢字と仮名には異なる字面の大きさを与えた。意味に基づく文節の解析は未実装。字間の細い連綿は、短い距離で接線が合い、他の線との距離が取れる仮名の組み合わせに限定した。実線の連綿あり・なしを選べる。 [隣接文字を扱うCASHG](https://arxiv.org/abs/2604.02103)

| 条件 | ペンが接触する回数 | 字をまたぐ線 | Tesseractの文字誤り率 |
| --- | ---: | ---: | ---: |
| 分離形固定 | 69 | 0 | 24.1％ |
| 文中で分離形と連続形を選択 | 64 | 0 | 6.9％ |
| 字をまたぐ線を許可 | 62 | 2 | 13.8％ |

接触回数は1文書29字の計測。2本の連綿の前後で座標の隙間は0。接触回数は減ったが、残るペンアップの平均移動距離は50.6から53.2へ伸びた。字間を結ぶ線では誤認識が増えたため、`--links` による選択式にした。「きれいな」などを含む仮名文では分離形固定のTesseract 5.1％に対し、文脈で選ぶ方式が7.7％で、文脈選択が一律に有利という結果も得ていない。 [連綿の接触記録](designed-hand-results/context-metrics.csv) · [連続したペン接触を含むJSON](designed-hand-results/context.json)

![字形と連綿を段階的に適用した比較](designed-hand-results/context.png)

![任意の連綿を許可した中心軌跡。赤点は曲線区間の始点](designed-hand-results/context-center.png)

## 評価条件と同文比較

文字誤り率（CER）は、正解と認識結果をNFKCで正規化し、空白・改行を除いたうえで、挿入・削除・置換の最少回数を正解文字数で割った値。本文の表は句読点込みで、CSVには句読点を除いた値も収録した。指定文と検討用の文章は設計中の比較に使い、固定後の2文書を別に集計した。部品枠誤差は配置学習の指標、CERは認識器ごとの可読性の指標として扱った。

各図の生成結果は同じ縮尺・線幅。上段はKanjiVGの楷書系基準線、中段は前回の実測反復方式、下段は今回の生成。前回の画数維持・省力化を示す画像の一方で、ユーザーの指摘では成人の日常筆記の品質に届いていなかった。これを既知の失敗に対する比較条件とし、同じ本文を再生成した。個別の画像に人が付けた自然さの点数はない。今回の3方式はどれもBézierの継ぎ目誤差が0でも、字形・字配りと読み誤りは異なる。継ぎ目やOCRを自然さの総合スコアには使わなかった。 [前回の比較画像](mature-hand.md) · [工程と出典の集計](designed-hand-results/documents.csv)

![指定四文の楷書系基準・従来・新方式](designed-hand-results/daily.png)

![仮名が連続する文章の比較](designed-hand-results/kana.png)

![漢字混じりの手紙の比較](designed-hand-results/letter.png)

![日常メモの比較](designed-hand-results/note.png)

| 本文 | Tesseract 楷書 / 従来 / 今回 | NDLOCR-Lite 従来 / 今回 |
| --- | ---: | ---: |
| 指定四文 | 10.9 / 29.7 / 7.8％ | 1.6 / 0.0％ |
| 手紙 | 15.6 / 42.2 / 4.4％ | 未測定 |
| メモ | 0.0 / 27.3 / 0.0％ | 未測定 |
| 仮名文 | 10.3 / 33.3 / 7.7％ | 0.0 / 2.6％ |
| 検討用「河口」 | 21.9 / 25.0 / 15.6％ | 0.0 / 3.1％ |
| 検討用「手紙」 | 19.4 / 29.0 / 12.9％ | 0.0 / 3.2％ |
| 検討用「新聞」 | 12.5 / 29.2 / 16.7％ | 0.0 / 4.2％ |

仮名文ではNDLOCR-Liteが「さき」を「さぎ」と読んだ。「河口」「手紙」「新聞」のNDLOCR-Liteの誤りは読点の脱落。Tesseractの「新聞」では規則配置12.5％に対して、回帰配置は16.7％だった。回帰が設計者の配置に近づいても、字の読みやすさと同じ効果にはならない。 [認識文字列と画像ハッシュ](designed-hand-results/recognition.csv)

### 設計を固定した後の未使用文

字形と配置の設定を固定して、新たな2文書を生成した。NDLOCR-Liteでは、両文書を従来方式・規則配置・回帰配置のすべてで読み取れた。Tesseractでは回帰配置が双方で改善したが、「河」を「如」と読む例が残った。配置の学習で部品の幅や間隔は調整できる一方、さんずいの終筆や旁との関係にも検討の余地がある。 [2文書、2認識器の認識結果](designed-hand-results/confirmation.csv) · [字・筆画と出典の集計](designed-hand-results/confirmation-documents.csv)

| 本文 | Tesseract 従来 / 規則配置 / 回帰配置 |
| --- | ---: |
| 春の林を通って | 29.0 / 19.4 / 16.1％ |
| 日が暮れる前に | 30.3 / 12.1 / 9.1％ |

![未使用文「春の林を通って」。上から従来・規則配置・回帰配置](designed-hand-results/confirm-walk.png)

![未使用文「日が暮れる前に」。上から従来・規則配置・回帰配置](designed-hand-results/confirm-post.png)

「日が暮れる前に河原を歩きました」の「河」を囲んだ。規則配置の出力でTesseractは「可原」と読み、回帰配置では記号を伴う「>如原」と読んだ。文書全体の誤り数は減っていても、この字の識別は残る課題。下図は本文比較と同じOCR入力の一部を等倍で切り出した。 [元の認識結果](designed-hand-results/confirmation.csv)

![「河」の運筆と位置。従来では河原、規則配置では可原、回帰配置では記号を伴う如原と認識された](designed-hand-results/misread-river.png)

![縦書きも同じ設計データから生成](designed-hand-results/vertical.png)

### 実筆記との比較

JaWildTextの取り置き原稿22番の転記を同じ文で描いた。原稿の線幅と縮尺は原画像由来。下の生成同士は、線幅と縮尺を揃えた。次の縦書きは、夏目漱石の中川芳太郎宛の書簡の一部と現代文の生成を比べた。実際の文と筆記具が異なるので、連続した文字の空間配分と線の運びを目視する資料に用いた。 [JaWildText固定版・Apache 2.0](https://huggingface.co/datasets/llm-jp/jawildtext/tree/627ca7ea7c224ffe1accff8737991fc2240784fa) · [早稲田大学図書館蔵・文庫14 C0019・Public Domain Mark](https://commons.wikimedia.org/wiki/File:WUL-bunko14_c0019_夏目漱石書簡.pdf)

![取り置きの実原稿と、同じ本文の従来・新方式](designed-hand-results/original.png)

![夏目漱石の実際の書簡と、今回生成した現代の縦書き](designed-hand-results/historical.png)

比較用の実原稿と異なる筆記具による書簡からは、字の大きさ、字間、運筆の違いを観察できる。熟練した日常筆記としての自然さは、人によるブラインドの読字・選好評価が残る。

## 次フェーズの方針

1. **字形と部品配置の失敗を先に直す。** 「河」のさんずいと旁の間隔、「注」の点、「早」の上下配置を見直す。字形だけを変えた案と配置だけを変えた案を同じ縮尺で比べ、変更に使わなかった文章で誤読と形状を評価する。
2. **読字と自然さを別々に測る。** 同じ文と線幅で、従来方式・今回の方式・実筆記の比較画像を用意する。提示順を無作為化し、先に転記してもらい、その後に自然さと一貫性の選好を記録する。OCRの結果と意見が分かれた字を優先して確認する。
3. **連綿と字配りは文単位で検証する。** 字をまたぐ実線は選択式の比較条件として残す。まず実原稿から自然な接続と文節の余白を採取し、接触回数、誤読、選好の3点を別々に比較する。

## 再実行

```sh
python -m pip install -e '.[online]'
plotter fetch
python -m plotter.designed_hand --text 'いつもお世話になっております。' \
  --output runs/designed-hand/example
python -m plotter.designed_hand --text 'ははへ。' --links \
  --output runs/designed-hand/linked
python -m unittest discover -s tests -p test_designed_hand.py -v
```

比較には前回と同じ実測・動画のデータを用意する。実原稿は `plotter phase30 prepare --workers 3` で取得する。書簡の切り出し方は前回の再実行手順を使う。 `study --ocr` でTesseract、`--ndl` でNDLOCR-Liteも評価する。 [前回の実行と書簡の切り出し](mature-hand.md#再実行)

```sh
python -m plotter.observed_hand.video --workers 4
plotter phase30 prepare --workers 3
python -m plotter.designed_hand.study --ndl --historical-image /path/to/soseki-crop.png
python -m plotter.designed_hand.study --ndl --confirmation-only
```

今回追加した自動テスト5件は通過した。全体テストでは145件を実行し20件をスキップした。既存のPhase 2.9の1件は学習済みチェックポイント `runs/phase2/models/klee.json.gz` の欠落で初期化エラーになった。 [今回の実装とテスト](https://github.com/laft222/Potter/commit/09bc8ce508bad809d281cd49cb363b6556a48253)

KanjiVGを使った線と構造はUlrich Apelと貢献者のCC BY-SA 3.0。従来方式の比較には、Tegaki Lab、StrokeLOD、Tomoe、Kanji alive由来の形を含む。 [KanjiVG](https://kanjivg.tagaini.net/) · [比較方式のデータ出典と利用条件](online-composition.md#収集データと扱い)
