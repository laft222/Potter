# リポジトリ調査記録

## 1. 調査識別

- 対象：[laft222/Potter](https://github.com/laft222/Potter)、private、main。
- 基準コミット：[6bf6852a531db934d38c1fd770a171567cc1f59c](https://github.com/laft222/Potter/commit/6bf6852a531db934d38c1fd770a171567cc1f59c)、2026-11-25 11:21:46 JST。
- Git tree SHA：`a50cb369df78027b6d8240620d03f9bf140319a4`。
- 取得時点：2026-11-25。ブランチ1、コミット1、Issue・PRなし。
- `plotter` 名のリポジトリは取得できず、`Potter` の内容が対象プロジェクトと合致したため採用。

## 2. 全体ツリー

再帰ツリーの取得結果はtruncated=false、274エントリ（ファイル243、ディレクトリ31）。

| 領域 | ファイル数 | 内容 |
|---|---:|---|
| plotter/ | 131 | 基本実装、各Phase、Web資産、JSON資源 |
| docs/ | 18 | 原報、設計、研究 |
| tests/ | 22 | Python14、ブラウザ8 |
| runs/ | 48 | Phase 2.9のみ |
| deploy/ | 4 | browser配布関連 |
| data/ | 3 | 手動注釈 |
| ルート | 17 | README、pyproject、設定14件、.gitignore |
| 合計 | 243 | — |

ルートの設定：`ballpoint.toml`, `experiment.toml`, `smoke.toml`, `phase12.toml`, `phase13.toml`, `phase14.toml`, `phase2.toml`, `phase21.toml`, `phase24.toml`, `phase25.toml`, `phase26.toml`, `phase27.toml`, `phase28.toml`, `phase29.toml`。Phase 2.2/2.3は独立設定ファイルがルートにない。

## 3. 原資料18件

以下はすべて対象SHAから取得。本文の必要箇所、表、再実行手順を参照して文書化した。

| 原資料 | 確認内容 |
|---|---|
| [research.md](https://github.com/laft222/Potter/blob/main/docs/research.md) | データ・先行研究・権利 |
| [design.md](https://github.com/laft222/Potter/blob/main/docs/design.md) | 初期設計、JSON v1 |
| [experiment.md](https://github.com/laft222/Potter/blob/main/docs/experiment.md) | Phase 1結果 |
| [ballpoint.md](https://github.com/laft222/Potter/blob/main/docs/ballpoint.md) | ボールペン再学習 |
| [phase1.1.md](https://github.com/laft222/Potter/blob/main/docs/phase1.1.md) | 中心軌跡検証 |
| [phase1.2.md](https://github.com/laft222/Potter/blob/main/docs/phase1.2.md) | 筆記者適応 |
| [phase1.3.md](https://github.com/laft222/Potter/blob/main/docs/phase1.3.md) | 仮名生成 |
| [phase1.4.md](https://github.com/laft222/Potter/blob/main/docs/phase1.4.md) | 運筆 |
| [phase2.md](https://github.com/laft222/Potter/blob/main/docs/phase2.md) | 常用漢字 |
| [phase2.1.md](https://github.com/laft222/Potter/blob/main/docs/phase2.1.md) | 揺らぎ |
| [phase2.2.md](https://github.com/laft222/Potter/blob/main/docs/phase2.2.md) | GUI |
| [phase2.3.md](https://github.com/laft222/Potter/blob/main/docs/phase2.3.md) | SDT |
| [phase2.4.md](https://github.com/laft222/Potter/blob/main/docs/phase2.4.md) | OCR・紙原稿 |
| [phase2.5.md](https://github.com/laft222/Potter/blob/main/docs/phase2.5.md) | 配置・筆跡合成 |
| [phase2.6.md](https://github.com/laft222/Potter/blob/main/docs/phase2.6.md) | 継ぎ目・展示 |
| [phase2.7.md](https://github.com/laft222/Potter/blob/main/docs/phase2.7.md) | 実例・SDT・併用 |
| [phase2.8.md](https://github.com/laft222/Potter/blob/main/docs/phase2.8.md) | 部品生成 |
| [phase2.9.md](https://github.com/laft222/Potter/blob/main/docs/phase2.9.md) | 最新学習と比較 |

## 4. 実装と成果物の照合

ツリー全体からファイル名・サイズ・配置を確認。本文・関数一覧・分岐・設定を抽出して重点確認したファイルは `README.md`, `.gitignore`, `pyproject.toml`, `phase29.toml`, `plotter/cli.py`, `plotter/phase29/{__init__,cli,corpus,train,parts,layout,inference,evaluate,audit}.py`, `plotter/phase22/{server,service}.py`, `plotter/phase22/web/app.js`, `deploy/browser/{package.py,worker.js}`, `tests/test_phase29.py`, `tests/phase29-browser.cjs`。他Phaseのモジュールの役割は主に原報とツリーをもとに記述。

Phase 2.9の成果物48件のうち `report.json`, `selection.json`, `coverage.json`, `writer-identification.csv`, `tests.log`, `browser.log` を取得し、原報と照合。その他のファイルは存在確認。`fit.json.gz`, `support.json.gz`, `components.json.gz`, `model.json.gz` のバイナリ内容は解析していない。保存済みの画像・生成JSONの全座標についても目視・全件検証は行っていない。

## 5. 調査上の限界

- リポジトリの全ファイルのツリーを確認したが、131件の実装ファイルの全行を監査したものではない。未調査の実装詳細や不具合が存在し得る。
- 過去Phaseの原報にリンクする `runs/phase1`〜`runs/phase2.8` が未追跡であるため、過去数値は原報の記載を利用し、元CSVや画像の再計算はしていない。
- コミットは1件のみ。各Phaseの実施日、担当者、差分履歴は復元できない。
- Python実行、モデルの再学習、GUI実起動、実機出力、外部利用規約の再確認は未実施。
- READMEを更新し、従来のREADMEはルートの `README_LEGACY.md` に原文のまま保存する。その他の既存の技術・実験レポート、ソースコード、データ、テストは変更しない。調査基準のコミットを保持する。

参照先の多くは読みやすさのためmainへのリンクだが、調査対象は上記の固定SHA。将来mainが更新された場合は固定SHAの内容を根拠にすること。
