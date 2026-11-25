# Plotter — 日本語手書きストローク生成

日本語の手書き原稿・フォントから筆記者の字形を推定し、任意の文章を筆順付きのベクトルストロークとして生成する研究開発プロジェクト。単なる手書き風の画像生成ではなく、ペンプロッターに渡せる中心軌跡、ペン状態、座標、模擬運筆情報の生成を目指す。

**開発状況：Phase 2.9 / Python パッケージ `plotter-strokes` 0.1.0 / 研究用プロトタイプ**

調査基準：2026-11-25、[Potter/main のコミット `6bf6852`](https://github.com/laft222/Potter/commit/6bf6852a531db934d38c1fd770a171567cc1f59c)。従来の README は [README_LEGACY.md](README_LEGACY.md) に原文のまま保存。

## 1. できること・できないこと

| 機能 | 状態 |
|---|---|
| 仮名181字、常用漢字2,136字の筆順付き生成 | 実装・範囲監査済み（全字の自然さは未保証） |
| 静的フォントと紙原稿からの中心軌跡推定 | 実装・比較済み。実測筆順・時間ではない |
| 筆記者適応、未学習字への転移 | 実装・限定条件で評価済み |
| 部品の形、親に対する配置、兄弟部品の相対配分 | Phase 2.8/2.9で実験実装 |
| 字間・縦横比・揺らぎ・横書き／縦書き | 実装。自然さの人手評価は未実施 |
| SVG・JSON・PNG出力、ブラウザでの構造確認 | 実装、保存済みブラウザ試験記録あり |
| 速度・荷重・Z軸・インク付着の模擬運筆 | 実装。実測／実機校正ではない |
| 実機用G-code・実機による紙への筆記 | 本調査では実装・実証を確認できず |
| 商用利用可能なモデル・データ一式 | 未確立。IngCrowd由来の現行モデルは非商用研究用 |

## 2. 最新方式の選択

Phase 2.9では、部品形状の独立学習と相対空間配分を導入。共通データでA〜Fおよび参考GNNを比較した。標準座標を取り除いたEは部品サイズ比と交差が悪化。Fは修復により交差を抑えるが、従来方式への戻りが多い。検証集合での複数指標に基づき、実用上の既定は **A（階層変位）**、部品形状ポリシーは `conditional`。GNNは参考比較であり、Phase 2.9 CLIの選択肢には含まれない。

| 手法 | 字形Chamfer ↓ | 部品サイズ比誤差 ↓ | 追加交差／字 ↓ |
|---|---:|---:|---:|
| A 階層変位 | 4.173 | 0.219 | 0.022 |
| B Phase 2.8部品生成 | 4.265 | 0.259 | 0.694 |
| C 筆記者別部品形状 | 4.289 | 0.263 | 0.711 |
| D 相対空間配分 | 4.885 | 0.362 | 1.761 |
| E 標準座標なし | 4.985 | 0.389 | 1.939 |
| F 統合＋構造補正 | 4.332 | 0.225 | 0.022 |
| 参考 階層GNN | 4.148 | 0.234 | 0.106 |

詳細は [検証結果](docs/VALIDATION.md) と [Phase 2.9 原報](https://github.com/laft222/Potter/blob/6bf6852a531db934d38c1fd770a171567cc1f59c/docs/phase2.9.md)。

## 3. セットアップ

Python 3.11以上。以下は Bash でリポジトリのルートから実行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
plotter --help
plotter fetch
plotter inspect
plotter --config smoke.toml run
plotter run
plotter generate 'ぎドゕ' --variants 4 --seed 2026
```

これはPhase 1の導入手順。Phase 2.9の再学習には旧Phaseの中間成果物、KanjiVG、追加データ、Torch等が必要。PNGエクスポート等でInkscapeを使用する工程がある。

**重要：このGitHubスナップショットだけでは最新版の再実行は完結しない。** `data/` の主要データと `runs/phase1`〜`runs/phase2.8` が未収録で、Phase 2.9の `query.json.gz` や追加原稿の切り出しもない。旧成果物を復元した環境で以下を実行する。詳細は [開発・再現工程書](docs/DEVELOPMENT.md)。

```bash
python -m pip install -e '.[phase28]'
plotter phase29 prepare --workers 3
plotter phase29 train
plotter phase29 evaluate
plotter phase29 audit
plotter phase29 gallery
plotter phase29 inspect 議 --method e --writer jawild_8 --anchor 0
plotter phase29 generate '感謝をお伝えします。' --method f --writer jawild_8 --variation 0.2 --motion
python -m unittest discover -s tests -v
plotter phase22 serve --port 8765
```

Web UI：<http://127.0.0.1:8765/#component-style>（起動した端末のみ）。A〜F／auto、筆記者、形状推定ポリシー `example`・`cluster`・`conditional`、基準座標への依存度を切替可能。`inspect` の既定はE、`generate` の既定はauto（保存済み選択A）。

## 4. データフロー

```mermaid
flowchart TD
  A[KanjiVG 筆順・階層] --> C[筆画対応と基準構造]
  B[フォント・原稿画像] --> D[OCR・切り出し・骨格推定]
  C --> E[学習・検証・評価分割]
  D --> E
  E --> F[階層変位・部品形状・相対配置学習]
  F --> G[筆記者条件付き字形生成]
  G --> H[構造検査・フォールバック]
  H --> I[文章配置・揺らぎ]
  I --> J[JSON・SVG・PNG]
  I --> K[運筆シミュレーション]
  K --> L[将来の実機接続]
```

## 5. ディレクトリ

- `plotter/`：CLI、基本モデル、ストローク推定・評価・出力
- `plotter/phase12`〜`phase29/`：各Phaseの研究実装。Phase 2.9は `phase29`。
- `plotter/phase22/web/`：統合Web UI（HTML/CSS/JavaScript）
- `deploy/browser/`：Pyodideベースのブラウザ実行パッケージ。最新Phase対応は未確認。
- `docs/`：原技術設計、先行研究、Phase別レポート
- `tests/`：Python unittest、Node/Playwrightブラウザ試験
- `runs/phase2.9/`：最新のモデル、実験表、生成例、監査、テストログ
- `data/`：一部の注釈のみ収録。データ本体はローカル取得。

## 6. 文書索引

| 文書 | 内容 |
|---|---|
| [技術設計書](docs/ARCHITECTURE.md) | アーキテクチャ、主要モジュール、データ・API・制約 |
| [開発・再現工程書](docs/DEVELOPMENT.md) | Phase順の再構築、依存関係、操作と試験 |
| [開発履歴](docs/CHANGELOG.md) | Phase 1〜2.9の経緯、採用／非採用判断 |
| [検証結果・技術評価](docs/VALIDATION.md) | 数値、評価限界、Phase 2.9の詳細 |
| [データ・ライセンス管理](docs/DATA_AND_LICENSE.md) | データの由来、権利、分割、再現性 |
| [課題・開発候補](docs/ROADMAP.md) | 現状の不足、提案と検証ゲート（未承認） |
| [調査記録](docs/AUDIT_SCOPE.md) | 調査範囲・根拠・確認限界 |

## 7. データの権利と利用範囲

KanjiVGはCC BY-SA 3.0、JaWildTextはApache 2.0、IngCrowdはCC BY-NC 4.0。フォント・外部モデル・学習済み重みはそれぞれ条件が異なる。現行Phase 2.9のIngCrowd由来のモデル・見本は非商用研究用。リポジトリの非公開設定は利用許諾を意味しない。実データ・重みの再配布、商用化、第三者の筆跡再現に先立ち権利・本人の許可を確認する。
