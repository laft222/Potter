# データ・ライセンス管理

調査基準2026-11-25 / Potter `6bf6852`。ここではリポジトリに記された出典と条件を整理する。外部利用規約の最新確認や法的判断は行っていない。

## 1. データの種類

| データ | 用途・由来 | 原報記載の条件・注意 |
|---|---|---|
| KanjiVG | 基準筆順・方向・中心線・部品木。109単位枠 | CC BY-SA 3.0、Ulrich Apelと貢献者の帰属。固定コミット `d95a97627fd9fe5b2c8d06ca81e38149609c0c1e` |
| たぬき油性マジック 1.22 | 初期学習。紙の太マーカー筆記をスキャンしたフォント | 独自規約。フォント単体・改変／トレース版のフォント形式での販売等に制約。学習モデル配布条件は明文化されていない |
| みかちゃん | 紙のボールペン字をスキャンしたフォント | 独自条件。由来・再配布条件を確認 |
| 適当ポエム | ペン筆記由来のフォント。共有・適応学習 | SIL OFL 1.1 |
| New Tegomin | 方眼上の手書きから明朝体として整形 | SIL OFL 1.1。実測筆跡とは異なる |
| Yuji Syuku | 書家の書体 | SIL OFL 1.1 |
| Klee One | 手紙向け硬筆体、仮名・漢字基準スタイル | SIL OFL 1.1。特定個人の実測データではない |
| Yomogi、Yusei Magic | 比較候補、手書き由来・手書き風フォント | OFL 1.1。単一筆記者の全原稿が確認できるとは限らない |
| IngCrowd Japanese handwriting office memo | 実際の紙の日本語ボールペンメモ、形・配置学習 | CC BY-NC 4.0。現行モデルと見本は非商用研究用と原報に明記 |
| JaWildText | 画像付き日本語文字データ。Phase 2.6配置点検、2.9追加学習 | Apache 2.0。個別データの出所・条件も確認 |
| TUAT HANDS、Kondate | 実測のオンライン筆記の候補 | 申請・契約が必要。初期学習・2.6では未取得と原報に記載 |
| AIST ETL | 静的手書き画像の候補 | データ利用条件を要確認。初期学習には含めていない |
| SDT | 公式日本語チェックポイントの比較・筆記者特徴 | 公式コードMIT。重み・学習データの商用条件は別途確認 |

Phase 2.7のタブレット由来比較を含め、データの種類、実測・推定の別、筆記媒体を明確に記録する。データセットがオープンでも、筆記者の個人識別や第三者の筆跡再現については別の許可・目的限定・プライバシー配慮が必要。

## 2. データ管理と分割

原報では固定リビジョンとSHA-256、由来、学習・取り置き字、筆記者・ページ分割を記録。Phase 2.9では `split.json`, `extra/sources/manifest.json`, `fit.json.gz`, `support.json.gz`, `components.json.gz` を保存し、推論時に学習ファイルのハッシュを確認する。学習人口と対象筆記者のsupport、検証と評価queryを分離する。対象筆記者のsupportとqueryで字を重ねず、別筆記者のsupportを誤って渡さない。

確認済み追跡注釈は `data/phase25-mark-annotations.json`, `data/phase26-mark-annotations.json`, `data/phase27-crop-audit.json`。原稿画像・フォント・KanjiVG・旧成果物は追跡されていないため、原資料の実物・全ハッシュは今回未検証。

## 3. 商用移行前の確認事項（提案）

| 対象 | 確認内容 |
|---|---|
| 入力データ | 利用範囲、商用学習、二次利用、再配布、人物情報、筆記者同意 |
| 学習済みモデル | 非商用データへの依存、再学習の必要性、提供・販売条件 |
| 基準ストローク | 帰属表示とShareAlikeの適用範囲 |
| 外部コード・重み | コード・モデル・元学習データを個別に確認 |
| プロジェクトコード | ルートLICENSEが未確認。所有権とライセンスを明確化 |
| 生成出力 | 原データへの類似性、第三者の筆跡再現の同意と利用制限 |

現行モデルをそのまま商用サービスに転用可能とは扱わない。商用データへの置き換え、権利確認、分割再設計を候補とする。これは技術・管理上の提案であり、決定済みの方針ではない。

## 4. 原資料

[リポジトリの研究記録](https://github.com/laft222/Potter/blob/main/docs/research.md)、[Phase 1.2](https://github.com/laft222/Potter/blob/main/docs/phase1.2.md)、[Phase 2.3](https://github.com/laft222/Potter/blob/main/docs/phase2.3.md)、[Phase 2.6](https://github.com/laft222/Potter/blob/main/docs/phase2.6.md)、[Phase 2.9](https://github.com/laft222/Potter/blob/main/docs/phase2.9.md)。原報に掲載された配布元：[KanjiVG](https://kanjivg.tagaini.net/)、[IngCrowd固定版](https://huggingface.co/datasets/IngCrowd/japanese-handwriting-office-memo/tree/1dc3f80b0ef2845fb48ee2e084d870e3f1f4f30c)、[JaWildText](https://huggingface.co/datasets/llm-jp/jawildtext)、[SDT](https://github.com/dailenson/SDT)、[たぬき油性マジック](https://tanukifont.com/tanuki-permanent-marker/)。
