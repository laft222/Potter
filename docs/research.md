# Phase 1 のデータと先行研究

## 対象筆跡

| 候補 | 由来と仮名 | 利用条件と判断 |
| --- | --- | --- |
| たぬき油性マジック 1.22 | 制作者たぬき侍は、紙に極太油性マジックで書いた文字をスキャンし、TTEdit でフォント化したと説明。単一制作者名義と制作過程から、1人の筆跡を対象とする初回検証に採用した。字ごとの原稿や筆記者記録は確認できない。仮名のペアはひらがな86字、カタカナ89字 | 独自の利用規約は個人・商用の印刷、Web、映像等での利用を認め、フォント本体の無断販売と改変・トレース版のフォント形式での販売を禁止。学習、モデル配布、生成曲線の商用再配布は個別に明文化されていない。この実験はローカルで輪郭を解析し、フォント自体はプロジェクトに同梱しない。[作者ページ](https://tanukifont.com/tanuki-permanent-marker/) [付属規約](https://tanukifont.com/fonts-user-policy/tanukimagic-readme-txt/) [制作手順](https://tanukifont.com/how-to-create-a-font-01/) |
| Yusei Magic | 同じ制作者が「たぬき油性マジック」をもとに新規に制作。ひらがな・カタカナを収録。元の筆跡に由来しつつ再設計工程を含むため主実験はスキャン由来の旧版を採用 | SIL OFL 1.1。商用利用と加工・再配布が可能で、フォント単体販売や改変版の配布には規定がある。比較用に取得できる `yusei` プリセットを用意。[作者リポジトリとライセンス](https://github.com/tanukifont/YuseiMagic) |
| Yomogi | 作者のリポジトリで、手書き風の設計とひらがな89・全角カタカナ94グリフを確認。全字を単一人物が実際に書いたことを示す公開資料は確認できなかった | SIL OFL 1.1。再現対象の由来を確認できる候補を優先した。[作者リポジトリ](https://github.com/satsuyako/YomogiFont) |
| Hachi Maru Pop | 1970〜1980年代の丸文字を題材とするデザイン。単一人物の原稿からの制作を示す資料は確認できなかった | SIL OFL 1.1。手書き風デザインの比較候補。[作者リポジトリ](https://github.com/noriokanisawa/HachiMaruPop) |

## 基準と外部データ

| データ | 適性と制約 | ライセンス・アクセス |
| --- | --- | --- |
| KanjiVG | 日本語の筆順と方向を持つ SVG 中心軌跡。109×109 の座標枠と、構成要素・部首・画種がある場合の階層情報を使える。基本字形は教科書体を参照。仮名の一部では画種属性がない | Ulrich Apel と貢献者、CC BY-SA 3.0。リリース `r20260714` のコミットを固定して採用し、由来と帰属を出力に添付。[形式](https://kanjivg.tagaini.net/svg-format.html) [取得元](https://github.com/KanjiVG/kanjivg/tree/d95a97627fd9fe5b2c8d06ca81e38149609c0c1e) |
| AnimCJK | 日本語の仮名・漢字ほかの SVG。筆画輪郭とその内部を通る軌跡を比較できる。交差する一筆を複数の部分に分けた仮名があり、連続線への再結合が必要 | SVG 等の Arphic Public License と他ファイルの LGPL。仮名 SVG は LGPL を選択可能。初回は中心軌跡と階層を直接読み込める KanjiVG を選んだ。[配布元の形式・利用条件](https://github.com/parsimonhi/animCJK) |
| TUAT HANDS | Nakayosi は163筆者、Kuchibue は120筆者。仮名・漢字を含むオンライン筆記で、一般的な軌跡分布の候補 | 大学の申請・利用契約が必要。初回学習には含めていない。[大学配布元](https://web.tuat.ac.jp/~nakagawa/database/en/) [申請・契約](https://www.univcoop.jp/tuat/order/order_237.html) |
| AIST ETL | 日本語の静的な手書き文字画像。輪郭側の評価や認識器の候補。動的なストローク計測が必要な検証にはオンラインデータを要する | 産総研が取得方法とデータ利用条件を公開。初回学習には含めていない。[データベース](https://etlcdb.db.aist.go.jp/) |

## 関連研究と実装

| 手法 | 接点 | 再利用の判断 |
| --- | --- | --- |
| SCFont（AAAI 2019） | 文字骨格の構造誘導と変形を用いた中国語フォント生成。既知の骨格を変形する本実装の考え方に近い | 検証した著者資料で再現に使える公式コード、重み、再利用ライセンスを確認できなかった。公開資料から設計を比較した。[論文 DOI](https://doi.org/10.1609/aaai.v33i01.33014015) |
| FINet（Pattern Recognition） | 中国語の静的字形から軌跡を復元する点が、輪郭と中心軌跡の対応課題に近い | 著者リポジトリでデモ動画と入出力例を確認。学習・推論コード、重み、採用可能なライセンスはそこで確認できなかった。[論文 DOI](https://doi.org/10.1016/j.patcog.2024.110949) [著者リポジトリ](https://github.com/369-SN/FINet) |
| SDT（CVPR 2023） | 筆者と字種の特徴を分離する Transformer。軌跡生成と日本語 TUAT 用設定に接点がある | MIT の PyTorch コード、学習・評価スクリプト、データと事前学習重みへのリンクを公開。配布データ・重みはコードとは別に利用条件を確認する必要がある。オンライン筆記の学習と環境準備を要するため今回の単一フォント・CPU 実験では使用していない。[公式実装](https://github.com/dailenson/SDT) |
| DSD（ECCV 2020） | 筆者と文字の潜在特徴を分離する VRNN。BRUSH は170人、27,649件のオンライン筆記で、変動モデルの比較候補 | 著者はコードとデータを公開し、README に事前学習重みが現在利用不可と記載。リポジトリの Brown CS ライセンスは商用を認めていない。公開例はラテン文字で、仮名に転用するには対応データと再学習が要る。[研究ページ](https://dsd.cs.brown.edu/) [実装・条件](https://github.com/brownvc/decoupled-style-descriptors) |
| DiffVG（SIGGRAPH Asia 2020） | ベクトルをレンダリングし、画素損失の勾配を曲線に伝える直接輪郭最適化の選択肢 | Apache 2.0 の実装。PyTorch/C++ の構築を伴う。初回は画像からの骨格抽出と SciPy の制約付き最小二乗で小規模に再現し、描画して評価する方式を選んだ。[研究ページ](https://people.csail.mit.edu/tzumao/diffvg/) [実装](https://github.com/BachiLi/diffvg) |

Phase 1 で学習した筆者固有の情報源は選定した1書体です。汎用のオンライン筆記データと公開重みは調査と比較に用い、学習には取り込んでいません。
