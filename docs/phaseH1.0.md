# Phase H1.0：A1 miniの制御調査と初期試作計画

2026-12-04時点の資料調査。A1 mini本体は入手済み。個体のファームウェア、利用可能な接続、筆記時の安全な荷重・速度・可動域は未測定。初期試作は、純正XYZと着脱式の受動ペンホルダーを組み合わせる構成とする。

## 仕様と確認範囲

| 区分 | 確認した内容 | 設計への反映 |
| --- | --- | --- |
| 公式仕様 | 公称造形範囲180×180×180 mm、ツールヘッド最高速度500 mm/s、最大加速度10,000 mm/s² | 造形用の公称値。ホルダー付きで使える範囲、紙面端、Z離筆、速度と荷重は測る。 [技術データシート](https://store.bblcdn.eu/s8/default/2579b71bf8d14b938507edd76253d5c8/A1_mini_TDS.pdf) |
| メーカー公開コード | Bambu StudioにはA1 miniの機種別プロファイルと開始・終了用Gコードがある。プロファイルはスライサー側の設定を示す | XYZ座標系・送り・加速度は機種設定と照合する。純正造形の予熱・押出・ワイプ・校正シーケンスは筆記出力から除外する。対応コマンドの方言、先読み・加減速の実挙動は個体で検証する。 [Bambu Studioリポジトリ](https://github.com/bambulab/BambuStudio/tree/master/resources/profiles/BBL) |
| 公式の受け渡し | Bambu Connectは第三者ツールから公式アプリへ造形ジョブを受け渡す経路。LAN Onlyと認可方式をメーカーが公開している | 将来のファイル受け渡し候補。任意の筆記Gコードの受理・同期API・校正保証は未確認。 [メーカーの統合説明](https://blog.bambulab.com/updates-and-third-party-integration-with-bambu-connect/) · [セキュリティ白書](https://cdn1.bambulab.com/trust-center/file/bambulab-security-whitepaper-en.pdf) |
| 公開案内と非公式プロトコル | A1 mini向けのLAN Only Developer Modeが公式に案内されている。公開説明上、第三者が利用する生のMQTT・ファイル転送等のプロトコルにはメーカーサポートが付かない | 初期試作はこのモードに依存しない。既設個体の版と画面上の機能を記録し、将来の検討では機器版・認可状態を分離する。 [メーカーの説明](https://blog.bambulab.com/updates-and-third-party-integration-with-bambu-connect/) · [メーカー配布ページ](https://bambulab.cn/zh-cn/support/firmware-download/a1-mini) |
| 公式SDK・製品 | Farm Managerはローカルの造形管理用。公式白書にはA1 miniの管理例がある。メーカーはRed WolfとのFarm Server SDK API連携を公表し、H2Dで公式にペン描画を案内している | 管理・ファイル連携の将来候補。一般配布のSDKでA1 miniの軸やペンをリアルタイム同期できること、H2Dの純正ペンモジュールをA1 miniへ流用できることは確認できなかった。 [Farm Manager](https://blog.bambulab.com/bambu-lab-introduces-local-fleet-control-with-bambu-farm-manager/) · [Fleet Hub白書](https://portal.bblmw.com/fleet-hub/wb76oog4i8k/files/Fleet%20Hub%20Technical%20White%20Paper%20EN%20v1.0.pdf) · [SDKの提携事例](https://blog.bambulab.com/red-wolf-technology-revolutionizing-on-demand-phone-accessories-with-bambu-lab/) · [H2D公式発表](https://blog.bambulab.com/bambu-lab-launches-h2d-to-rethink-personal-manufacturing/) |
| コミュニティ製の先行事例 | BambuPlotterはA1向け着脱式モジュールと造形UIを応用。Processing-BBLGCodePlotはA1シリーズとUMTS装着治具向けの事例 | 装着点、ペン先のオフセット、ばね、紙押さえの比較資料。付属スタートコード、CAD配布条件、所有機との干渉は個別確認が必要。 [BambuPlotter](https://github.com/danieloquelis/BambuPlotter) · [Processing-BBLGCodePlot](https://github.com/LeanBread/Processing-BBLGCodePlot) |

A1 miniの個体では、既設ファームウェアの版、Bambu Studio/Connectの版、microSDの画面で選択できるファイル形式、開始・一時停止・中止・復帰の挙動、原点復帰時の退避動作を検証リストに残す。microSDの通常印刷機能と、任意の筆記Gコードを安全に実行できるかは別に確認する。最初の記録にはファームウェア変更を伴わせない。 [公式クイックスタート](https://cdn1.bambulab.com/documentation/quick-start-f507128172bdf/Quick%20start%20guide%20-%20A1%20mini-EN.pdf)

## 純正と独自の分担

- **純正**　XYZの位置決め・加減速と機器の停止機能を利用する。筆記面と工具オフセットは機器プロファイルで補い、筆記の機器制御と造形の開始処理を分ける。
- **独自機構**　着脱できるホルダー、鉛直に動くペン軸、弱い交換式ばね、可動端、紙押さえを先行する。ペン軸は横ぶれを抑え、ペン先が紙面の段差で引っ掛からないようにする。締め具・配線を含む外形の掃引領域を確認する。
- **独自電子制御**　次段階でPico 2等と荷重センサーを単体ベンチで評価する。荷重をサンプル時刻とともに記録し、ゼロ・ゲイン・ドリフト・応答を測る。昇降アクチュエーター追加時は別電源、車体への電気接続なし、給電喪失時はばねで離筆する設計とする。荷重の絶対上限は紙・ペン・機構の実測で決める。将来の給紙は紙位置と紙有無を独立に確認し、安全位置での交換と失敗検出を設ける。 [Pico 2データシート](https://pip.raspberrypi.com/categories/1005-raspberry-pi-pico-2) · [HX711モジュール資料](https://akizukidenshi.com/goodsaffix/ae-hx711-sip_20190607.pdf)

## 同期方式の比較

| 方式 | 利点 | 検証課題・採否 |
| --- | --- | --- |
| 純正XYZ、Zで離筆、受動ばねで紙面追従 | XYZとZが同じ機器で順序付けされ、別時計が不要 | Zの応答と荷重帯を実測。初期試作の候補 |
| 独立MCUの荷重制御と離筆、区間ごとの確認で開始 | 高速な局所計測が可能。メーカー横断で扱える | 失敗時は送りを始めず離筆。区間境界の信頼できる開始条件と停止の合意が必要。次段階のベンチ候補 |
| ペン位置を非接触センサーで観測して外部制御を同期 | ネットワークの報告時刻への依存が少ない | センサー遅延、再装着、遮光、取りこぼし時の離筆を計測。将来比較 |
| ホストが時刻表どおりに両方へ送信、またはMQTT状態をトリガーに使用 | 実験の準備が簡単 | バッファ・再送・時計ずれ・停止遅延で接触位置を保証できない。初期方式として見送り |

同期を評価するときは、指令時刻、物理的な接触時刻、機器の状態受信時刻を分ける。離筆遅れのXY距離を `その時点の速度 × 遅れ` で初期見積もりし、負荷・停止・再開を含むログで確認する。ホストと下位機器の電源喪失、通信途絶、センサー飽和を再現できる机上試験を先に行う。

## 部品と概算

| 段階 | 内訳 | 日本での試作概算 |
| --- | --- | ---: |
| 受動式 | 着脱ホルダー材、ばね・ねじ・ペン、紙固定と薄い犠牲シート | 1,200〜4,500円 |
| 荷重・昇降ベンチ追加 | Pico 2系、SC616C 500 gクラス、HX711基板、アクチュエーター、独立電源・配線 | 4,300〜7,500円を追加 |
| 合計 | プリンター、工具、送料を除く | 約5,500〜12,000円 |

価格は2026-12-04の試作用概算。販売例のPico 2 WH 1,710円、SC616C 500 g 780円を基準に、残りは部材の見積もり。荷重部品の定格は筆記荷重の推奨値を示さない。購入・発注は実施していない。 [秋月電子の販売例](https://akizukidenshi.com/catalog/e/enew_snmd_p51/?ismodesmartphone=on) · [荷重センサー・基板](https://akizukidenshi.com/catalog/r/rloadcell/)

## 初回の検証手順

1. **記録**　電源オフ・ノズル冷間で既存構成を撮影し、ペン先のXYオフセット、飛び出し量、ばねの有効長、最大たわみを記録する。紙押さえの位置を含めて掃引領域を図にする。
2. **機構の単体試験**　プリンターから離して、既知荷重とばねの変位、ヒステリシス、ペン横ぶれ、離筆動作を測る。昇降を実装する場合は電源断・ケーブル抜け・センサー異常で離筆できることを検証する。
3. **干渉確認**　ペン芯を外して、ケーブル、ベッド、画面側、ワイパー、ノズル、ホルダーの干渉候補を確認する。原点復帰・校正の掃引範囲を通常の移動範囲と分け、実機用の許容設定は測定表に記録する。
4. **将来の限定実動**　独立検査、校正値、停止時の安全状態を確認した後、保護シート上の低速・短区間から試す。小さな線・升目で位置・字間・濃度・摩耗を記録する。外周動作、連続運転、給紙は段階を分ける。

いずれも計画段階。実機用Gコードの解除、プリンターへの送信や改造は行っていない。将来他社機器に対応する際も、校正結果と機器アダプターを交換し、用紙座標と運筆を共用する。商用化では採用部品の機械・電気安全性、スライサーやCADのライセンス、公式連携の配布・サポート条件を個別に確認する。 [Integration準備](integration.md)
