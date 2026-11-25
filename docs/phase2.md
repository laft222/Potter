# Phase 2 常用漢字の筆画生成と筆跡学習

文化庁の常用漢字2,136字すべてを、筆順付きのストロークとして生成した。独立した224字で、基準のKanjiVGに対してKlee Oneの推定軌跡との平均筆画Chamfer距離が **2.574 → 1.652** に下がった。検証用データで階層GNNを選んだが、最終テストの階層RBFは **1.651** でほぼ同じだった。漢字と仮名が混じる礼状を4版生成し、既存の時間・速度・筆圧モデルにも渡せることを確認した。実測筆記との一致や、読み手が感じる自然さは未検証。

[漢字・仮名混じりの礼状](../runs/phase2/showcase/letter/variant-01.png) · [運筆による肉付けを適用した版](../runs/phase2/showcase/letter/motion/gesture.png) · [基準・推定・生成の比較](../runs/phase2/showcase/comparison.png) · [常用漢字 全9ページの索引](../runs/phase2/showcase/joyo/index.json)

## 何を引き継いだか

- Phase 1.2の仮名モデルは、KanjiVGの文字全体の変位と筆画ごとの6節点の変位を学習する。仮名の未学習字は、基準ストロークと学習した変位から生成できる。
- Phase 1.3の礼状用仮名では、Klee Oneの181字中167字は当該字の輪郭から直接推定し、14字は当該字の推定線を補正して保存した。既定の礼状では、この事前計算した仮名を読み込む。
- Phase 1.4の運筆は完成したBézierと筆順を受け取り、接近・接地・離脱を含む時間軸と荷重をシミュレートする。Phase 2は同じ文書インターフェースに漢字を追加した。
- 漢字の既定生成は、未学習字・学習済み字とも保存モデルとKanjiVGから実行する。学習済み字の推定軌跡を忠実に再利用したい場合は `--known fitted --style faithful` を選べる。対象字がモデルの学習集合にある場合に限り、学習用ファイルから読み込む。評価用ターゲットと元フォントは通常生成の入力に含めない。

## データと分割

常用漢字表の本表から2,136字を抽出した。公的資料の字形に対応するUnicodeを採り、「𠮟」「頰」「塡」「剝」を使用した。KanjiVGの固定リビジョンは全2,136字を収録する。部首に限定せず、構成要素の `element`、異形の `original`、左右・上下・囲み等の `position` と、番号付きの分割を参照した。 [文化庁 常用漢字表](https://www.bunka.go.jp/kokugo_nihongo/sisaku/joho/joho/kijun/naikaku/kanji/index.html) · [抽出元と手順](../data/phase2/joyo-source.json) · [KanjiVG形式とライセンス](https://kanjivg.tagaini.net/svg-format.html) · [分割の記録](../runs/phase2/split.json)

| 実験への使用 | 書体と由来 | 利用条件 |
| --- | --- | --- |
| 主比較・礼状の基準 | Klee One。Fontworksの硬筆体。個人の実測筆跡を表すデータではない | SIL OFL 1.1 |
| 共有モデル | 適当ポエム。作者一人のペン書きを元にしたフォント | SIL OFL 1.1 |
| 共有モデル | New Tegomin。方眼紙の原字を明朝体として整形したフォント | SIL OFL 1.1 |

配布元とファイルのSHA-256はPhase 1.2・1.3の設定に記録した。OFLの条件で、改変したフォントを再配布する際はライセンス文や予約名等の規定が適用される。KanjiVGはCC BY-SA 3.0で、生成データに帰属を入れた。フォント輪郭から得た軌跡はすべて**推定**とタグ付けした。TUAT HANDSのNakayosiには163人のオンライン筆記があるが、利用手続きが必要。産総研ETLは手書き画像を含み、今回必要な筆順と反復時系列は得られない。今回の実測筆記と読者評価は0件。[Klee One](https://github.com/fontworks-fonts/Klee) · [適当ポエム](https://github.com/Hagi42/TekitouPoem-Font) · [New Tegomin](https://github.com/nagamaki008/NewTegomin) · [TUAT HANDS](https://web.tuat.ac.jp/~nakagawa/database/en/about_nakayosi.html) · [TUAT利用手続き](https://web.tuat.ac.jp/~nakagawa/database/jp/proc.html) · [産総研ETL](https://etlcdb.db.aist.go.jp/the-etl-character-database/)

Klee Oneの推定は2,136字。乱数22026で学習1,784字・検証128字・テスト224字を固定し、信頼度0.46以上をそれぞれ **1,782・127・224字** 採用した。比較図と礼状に使う漢字を取り置きに含めた。少数の学習集合は大きい集合に包含され、構成要素、配置、筆画種の網羅性を優先した。共有モデルには適当ポエム316件とNew Tegomin317件を使い、Klee Oneは学習対象の書体から外した。適応時にKlee Oneの学習側から50・100字を追加し、最終224字を比較した。[教師データの出典と結果](../runs/phase2/benchmark/report.json) · [設定](../phase2.toml)

## 学習方式と結果

文字全体の位置・縦横比は大域アフィン。構成要素にはその外接枠内の変形を学習し、同じIDの傾向と配置別の補正を分ける。各筆画の残差は6節点の二次元変位で表し、三次スプラインで補間する。階層モデルは大域、構成要素、局所残差を加算する。GNNでは筆画をノードとし、近い筆画と同じ構成要素内の筆画の情報を取り込む。RBFは計算量を抑えるため224以下の中心でカーネルを近似した。LF-Fontの要素別スタイル、SDTの文字構造と筆記者特徴の分離を設計の参考にした。各モデルは今回の座標データで学習した。Transformerは今回の比較に含めなかった。[LF-Font](https://ojs.aaai.org/index.php/AAAI/article/view/16340) · [SDT](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html)

| 手法（学習1,782字） | 検証 Chamfer | テスト Chamfer | テスト Fréchet | 構成要素の中心誤差 |
| --- | ---: | ---: | ---: | ---: |
| KanjiVG基準 | 2.503 | 2.574 | 4.453 | 3.214 |
| 文字単位のアフィン | 1.663 | 1.716 | 3.087 | 1.887 |
| 筆画統計 | 1.632 | 1.690 | 2.903 | 1.838 |
| 筆画RBF | 1.593 | 1.656 | 2.855 | 1.820 |
| 構成要素単位 | 1.641 | 1.698 | 3.045 | 1.865 |
| 階層RBF | 1.586 | **1.651** | **2.849** | 1.825 |
| 階層MLP | 1.596 | 1.663 | 2.882 | 1.831 |
| 階層GNN（採用） | **1.584** | 1.652 | 2.877 | 1.836 |

距離は109単位の筆記枠の座標尺度。順序を保った25サンプルで筆画を比較した。学習に使用した55字のGNN再現値は1.665、未知224字では1.652だった。比較対象の字は2群で異なる。始終点・曲率・方向・長さ、交差・接続、構成要素のサイズ、字全体の位置は測定CSVに収録した。全モデルで推定線と比較したため、この結果にフォント推定そのものの誤差も含まれる。[方式・分割別の測定値](../runs/phase2/benchmark/methods.csv) · [文字別の測定値](../runs/phase2/benchmark/characters.csv)

| 条件 | 独立224字での平均筆画Chamfer |
| --- | ---: |
| 階層GNN・教師50 / 100字 | 1.905 / 1.857 |
| 階層GNN・教師300 / 1,000字 | 1.712 / 1.676 |
| 階層GNN・学習側すべて1,782字 | 1.652 |
| 仮名107字のみ・同じ階層RBF | 2.384 |
| 別書体2種の共有モデル・Klee見本0 / 50 / 100字 | 2.422 / 2.012 / 1.980 |

全学習時の未知字は、すべての構成要素のIDが学習済みの209字で **1.643**、既知と未知の要素を含む15字で **1.782**。要素IDと配置の組み合わせがすべて学習済みだったのは170字。教師50字の条件では既知要素だけ80字、既知と未知の混在135字、全要素が未知9字も評価した。仮名のみの階層RBFではChamferが **2.384**、順序に敏感なFréchetは **4.744**（基準 **4.453**）だった。共有モデルへの適応は書体を単位に分割した検証で、実際の筆記者の適応精度は未検証。

## 手紙向けの補正と変種

筆跡に忠実な `faithful` と、急な折れ・接続・交差・枠外を点検して変形を調整する `letter` を設けた。GNNの最終テストの筆画Chamferは、`faithful` **1.652**、`letter` **1.664**。KanjiVGの構造に対して交差数が変わった筆画の組は **49 → 34**、失われた接続は **20 → 19**。手紙用の全2,136字のうち1字では変形を抑え、基準線を採用した。大域・構成要素・筆画の残差を種別ごとに推定し、文字サイズ・間隔も含めた変種をシードで再現できる。48字×3変種の検査では、強度0.46で144例中123例、0.92で113例に変位が残り、新たな交差・急な折れなどの検出は両条件で0件。残差の分布はフォントの文字間の差から得た。実測サンプルを読み込む適応CLIは、同じ筆記者の複数文字に反復があれば反復差から変動を推定できる。

礼状は69字・261筆画で、漢字の出現14箇所はすべてテスト用の取り置き字。比較画像で木・林・森、清・河・海の分離と、礼状での漢字と仮名の字面を目視した。美しさ、読みやすさ、人間らしさは点数化していない。速度・筆圧の描画はPhase 1.4と同じシミュレーションで、物理筆記や校正は未実施。[形状補正の測定](../runs/phase2/showcase/letter-structure-audit.csv) · [変種比較](../runs/phase2/showcase/variants.png) · [変種の測定](../runs/phase2/showcase/variation-audit.csv) · [混植礼状の運筆JSON](../runs/phase2/showcase/letter/motion/gesture.json)

## 再実行

プロジェクトルートから実行する。固定の常用漢字一覧、KanjiVG、Phase 1.2と1.3の保存済み仮名・書体データを使う。特定の書体を追加する場合は設定の出典・ライセンス・ハッシュを固定する。既定出力は `runs/phase2`。

```sh
python -m pip install -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter phase2 prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 plotter phase2 benchmark
plotter phase2 showcase
plotter phase2 generate --text 'いつもありがとうございます。心より感謝申し上げます。' --motion --out runs/phase2/custom
python -m unittest discover -s tests -v
```

`generate --method` で学習方式を、`--style faithful` で筆跡寄せを選べる。既定の手紙向け表示は均一幅。 `--motion` で同文の運筆比較と可変幅のSVG・PNG、時刻付きJSONを作る。外部の測定値はPhase 1.2と同じ筆順付きXYスキーマを使い、KanjiVGと筆画数・順序を対応させる。

```sh
plotter phase2 adapt --samples my-ordered-xy.json --out my-profile.json
plotter phase2 generate --model runs/phase2/models/shared.json.gz --profile my-profile.json --text '感謝' --out runs/phase2/adapted
```

[採用モデル（gzip JSON）](../runs/phase2/models/klee.json.gz) · [共有モデル（gzip JSON）](../runs/phase2/models/shared.json.gz) · [全2,136字の筆画データ](../runs/phase2/showcase/joyo/strokes.json.gz) · [比較表のページ1](../runs/phase2/showcase/joyo/joyo-01.png) · [自動テスト](../runs/phase2/tests.log)
