# Phase 6.0 A1 mini向けG-code生成と筆記シミュレーション

Plotter Studioの文書から、Bambu Lab A1 mini向けのXYZ運筆を組み立て、生成したG-codeを独立した検証器で読み直す。用紙・筆記可能領域・ペン先を画面で確認でき、適合したページごとにシミュレーション専用ファイルを書き出せる。機器の実測とファームウェアの適格性確認は未実施。公開例を含め、G-code内の全命令はコメントになっている。 [Phase 5.0 Plotter Studio](phase5.0.md) · [Phase 4.0のMotion JSON](phase4.0.md)

![Studioで、用紙配置と筆記・離筆経路、再生位置、安全性検査を確認](phase6.0-results/studio-plotter.png)

## 仕様と既存技術

- A1 miniの公称造形範囲は180 × 180 × 180 mm、ツールヘッドの最大速度は500 mm/s、最大加速度は10,000 mm/s²。固定版のBambu StudioプロファイルではZ軸に30 mm/sと1,500 mm/s²の設定がある。これらは製品や印刷の仕様値。Phase 6.0の仮想プロファイルは、筆記可能矩形の別設定に加え、XYZ速度上限を60 / 60 / 3 mm/s、軸加速度上限を420 / 420 / 70 mm/s²とした。ペン取付後の実測値は未登録。 [公式仕様書](https://store.bblcdn.eu/s8/default/87c1a9ef9f3a438a87d8f19fd8faea58/Bambu-Lab-A1-mini-tech-specs.pdf) · [Phase 1.4の固定版調査](phase1.4.md) · [仮想プロファイル](../plotter/phase60/a1-mini.toml)
- Phase 1.4のBézier適応分割とPhase 4.0の筆順・時系列を使う。Phase 2.2の構造表示と筆記再生は研究GUIにあり、Phase 6.0ではStudioのジョブ処理へ機器専用の画面を追加した。 [Phase 2.2](phase2.2.md) · [Studioの構成](phase5.0.md)
- BambuPlotterは移動命令だけの経路と既定拒否の検証器を採用している。A1 mini Pen PlotterはSVG入力と筆記高・離筆高の確認を備える。Processing-BBLGCodePlotには取付機構用の開始テンプレートがあり、BambuScribeでは実行時の事前校正に注意を求めている。Phase 6.0は既定拒否、位置校正、プレビューの考え方を参照し、各プロジェクトの実機コマンドと開始ファイルは採用していない。 [BambuPlotter](https://github.com/danieloquelis/BambuPlotter) · [A1 mini Pen Plotter](https://github.com/Hansolox80/a1-mini-pen-plotter) · [Processing-BBLGCodePlot](https://github.com/LeanBread/Processing-BBLGCodePlot) · [BambuScribe](https://animesh-varma.github.io/BambuScribe/)
- Bambu Studioの開始テンプレートには、ヘッド移動に加えて加熱、清掃、ホーミングや校正に関わる手順がある。ペン取付時にはペン先だけでなくホルダーと動くベッド全体の干渉確認が必要。先読み、振動抑制、動作中断後の復帰もファームウェアごとの要確認事項。 [Bambu Studioの固定版開始テンプレート](https://github.com/bambulab/BambuStudio/blob/14f1db359b79b273d37393f0dfbd00827c03ef21/resources/profiles/BBL/machine/Bambu%20Lab%20A1%20mini%200.4%20nozzle%20template%20machine_start_gcode.json)

## 座標変換と再解析

1. Phase 5.0の字形JSONは、Phase 4.0でBézier曲線を分割して時刻を生成する。既存のMotion JSONは元の接触イベントを読む。接触内の元の進行方向と筆順を維持する。離筆は接触間を上空で結ぶ直線経路へ再構成する。
2. 入力枠の左上を用紙の原点として、右向きX・下向きYを機械座標へ回転・反転する。ペン先とノズル間のオフセットを差し引いてノズルXYZを求める。Zは紙面高さ、離筆高、設定された押し込み量から算出する。開始時のXYZはプロファイルに明示した仮定位置。
3. 接触内で曲線とZの形状を保つ線分を選ぶ。既定のXY近似許容差は0.035 mm、圧力から求めたZの内部補間許容差は0.024 mm、分割の目標長は最大2 mm。送り速度は筆記モデルの区間平均を使い、XYZ軸の制約を適用して切り下げる。細かな送り変化を減らすため、1 mm/s以上では0.5 mm/s刻みを使用する。
4. 接触の開始・終了では、XYが停止した状態でZを動かす。検証器が実際の文字列を再解析して、軸方向への速度投影、接触と離筆、用紙内、筆記範囲、開始と終了の順序を確認する。再生は前後の加減速とコーナー速度上限を使う。コーナーの実際の丸めやファームウェアの先読みは再現していない。
5. 検証済みの移動から、接触点をペン先座標へ戻す。元軌跡と読み直した軌跡を両方向に比較し、始終点、筆画数、近似誤差を検査する。範囲エラーや不許可命令、軌跡の不一致があるページは、診断だけを返す。ページごとにファイルとSHA-256を記録する。

![円、ひらがな、手紙、縦書きのベッド配置。青は入力、緑はG-codeを再解析した筆記経路](phase6.0-results/paths.png)

![ひらがなのXYZ・速度・加速度。速度欄の青はPhase 4.0の接触運筆](phase6.0-results/trajectory.png)

## 筆圧モデルと校正

一定接触、筆画内の時間加重平均、連続変換、応答制限付きの4方式を比較した。応答制限は相対筆圧をZに変換した後、入力側の時刻で一次遅れとZの変化率を適用し、XYZの再計時でも各軸速度を制限する。実機の応答や荷重は未測定。固定式は一定接触を使う。センサー付き機構は測定用の設定種別として登録できる。センサー通信と閉ループ制御は実装範囲外。

仮想プロファイルには相対筆圧と押し込み量の線形対応を置いた。実測表が登録された場合は、変位と荷重を区分線形補間する。相対筆圧1は表の最終荷重を表す。用紙の2基準点で原点と傾きを求め、ノズルとペン先の各XYZからオフセットを校正できる。紙面は非共線の3点以上から平面を求める。設定を保存・読込でき、直線・円・格子・曲線・速度比較・筆圧比較を生成できる。速度・線幅・相対濃度表は記録用で、今回の送り速度はその表で補正しない。

| 方式 | 曲線の推定時間 | 相対筆圧の平均絶対差 | 最大押し込み |
| --- | ---: | ---: | ---: |
| 一定接触 | 9.20秒 | 0.4713 | 0 mm |
| 筆画ごと | 9.43秒 | 0.1086 | 0.230 mm |
| 連続 | 9.26秒 | 0.00001未満 | 0.295 mm |
| Z応答制限 | 9.23秒 | 0.0216 | 0.292 mm |

各G-codeブロック終点の目標と、Z指令を相対筆圧に逆換算した値との差。連続方式は仮想写像による往復なので差が小さくなる。熟練筆記の品質、実際の荷重、線幅を比較した値ではない。

![同じ曲線での相対筆圧の4方式と推定時間の比較](phase6.0-results/pressure-comparison.png)

![校正用の5段階の相対筆圧パターン](phase6.0-results/studio-calibration.png)

## 検証と実機出力のロック

読み取り器はシミュレーションのヘッダー、プロファイルのハッシュ、mmと絶対座標を必須とし、移動と短い接触停止を許可する。押出・加熱・清掃・ホーミング・位置リセット・未確認コマンドはエラーになる。始動は離筆済みの仮定位置から、終了は垂直に離筆した位置。重大な検査エラーがあるページではシミュレーション用ファイルも提供しない。機器プロファイルに測定値やファームウェア版を登録した場合でも、Phase 6.0の実機用出力はロックされる。

標準プロファイルで20ジョブを再解析した。最大XY差は0.03494 mm、逆方向のサンプル差は最大0.03482 mm、始終点差は最大0.00001 mm。これらはPhase 4.0で分割された軌跡に対する値。元のBézierからの入力分割誤差と合わせた保守的な上限は約0.060 mm。手紙は6,351接触サンプルを1,015筆記ブロックに整理した。仮想機器の筆記時間は手紙で44.6秒から348.2秒、縦書きで16.1秒から125.0秒、長文7ページの合計で535.1秒から3,886.3秒になった。主な制約は接触ごとの垂直接近・離筆と、短い筆画での加減速。実機の時間や精度は未確認。 [全ケースの測定](phase6.0-results/measurements.csv) · [長文のページ一覧](phase6.0-results/long-manifest.json)

A5用紙では外形が公称ベッドから出るため警告を出し、接触経路の範囲は個別に検査した。円を有効範囲の外に置いた例では、範囲エラーによりファイルを停止した。用紙の固定方法とホルダーの干渉は画面上の範囲判定からは分からない。 [範囲エラーの評価データ](phase6.0-results/rejected.json)

![用紙を横にずらした際の範囲エラーと書き出しの無効化](phase6.0-results/studio-blocked.png)

Phase 6.0のPythonテスト9件が通過した。書式違反、範囲超過、離筆不足、過大な送り、実機出力の拒否、G-codeの改変による軌跡ずれも検出した。Chromiumでは文書からの変換、再生、範囲エラーでの書き出し停止、校正プロファイルの保存・読込、複数ページを確認した。Phase 5.0の操作回帰テスト7項目も通過した。全Pythonテスト178件のうち19件はスキップされ、Phase 2.3と2.9の2件は旧チェックポイントの欠落でエラーになった。 [検証データ](phase6.0-results/validation.json) · [Phase 6.0のブラウザログ](phase6.0-results/browser-final.txt) · [Studioの回帰ログ](phase6.0-results/studio-regression.txt)

## 起動と再現

Studioのヘッダーから「プロッター」を開き、「G-codeを生成・検査」を選ぶ。「全ページ」ではページ一覧と各ファイルを個別に保存できる。再生はStudioで表示していたページ、または校正用パターンから利用する。画面にはノズルXYZ、速度、加速度、相対筆圧を表示し、機械配置のマーカーはペン先を示す。現環境はSSH入口のみで、認証済みHTTPプレビューURLは発行されていない。

```sh
python -m pip install -e .
plotter-studio prepare
plotter-studio serve
# 次のコマンドはリポジトリのルートで別端末から実行
python -m plotter.phase60 --pattern circle --out runs/phase6.0/circle
python -m plotter.phase60 --input docs/phase5.0-results/plotter-01-motion.json --profile docs/phase6.0-results/letter-layout-profile.json
python -m plotter.phase60 --verify docs/phase6.0-results/circle-response.simulation.gcode --out runs/phase6.0/check
python -m plotter.phase60.study
python -m unittest discover -s tests -p test_phase60.py -v
# Node.jsでPlaywrightを読み込める環境から、Studioの起動後に
node tests/phase60-browser.cjs
node tests/studio-browser.cjs
```

`--input` には文書順に複数のMotion JSONや字形JSONを指定できる。上記の縦書き便箋の例には、用紙原点X=5、Y=172 mmの仮想配置を使う。Studioで該当の原点に設定してプロファイルを保存するか、下の入力・プロファイル例を選ぶ。Playwrightの接続先は `PLOTTER_STUDIO_URL` で変更できる。 [円のシミュレーションG-code](phase6.0-results/circle-response.simulation.gcode) · [手紙のシミュレーションG-code](phase6.0-results/letter-01.simulation.gcode) · [標準シミュレーション設定](../phase60.toml) · [縦書き便箋用の仮想配置JSON](phase6.0-results/letter-layout-profile.json)

## 実機検証に向けた測定項目

ペン先とノズルのXYZオフセット、機構が干渉しないXYZ範囲、用紙原点と角度、固定後の紙面の高さ分布を記録する。接触・離筆高さ、最大押し込み量、上げ下げの荷重曲線、応答時間と戻り、許容速度と加速度、各速度・荷重での線幅と濃度を測定する。ファームウェア版と開始位置の前提を記録し、装着時のホーミングや校正、エラー中断時の離筆と復帰を個別に確認する。この検証が済んでから、装着機構ごとの実機出力の適格性を判断する。
