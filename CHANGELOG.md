# 更新紀錄

v1.7 以後用中文記錄；v1.6 以前保留原本的英文內容。

## v1.12

### v1.12.6（2026-12-08）
- **審核頁不再把基準測試／測試用的 LRC 當成歌的歌詞。** 報告的輸出 LRC 不在音檔旁邊（例如 `01. 雨模様` 被對到 `rain_auto_selection_benchmark.lrc`）時，審核頁不再提供或編輯它；音檔旁的 LRC 優先，沒有就顯示沒有 PC 歌詞。另一份同一首歌的報告擁有該 LRC 時，這種外來輸出的報告不會再當成第二首歌列出（以免綁到同一個 LRC 並覆寫它）；儲存、轉換、備份與拖放都套用同一規則。手機的歌曲查詢在同名歌曲中優先選音檔存在的那一首，只有請求長度為正且與該首相符時才收斂，否則回 409 不明確。伺服器重新啟動後套用。

### v1.12.5（2026-12-04）
- **振假名讀音。** 歌詞寫成 `足早(あしばや)`、`溢(こぼ)れ`、`理想(エデン)`、`世界[ほし]` 這類「漢字(讀音)」時，對齊與審核只用括號內的讀音，不再把漢字和讀音都當成要唱的字；和聲／回音括號照舊。沒有振假名的歌，讀音文字完全不變。
- **數字與量詞讀法。** 修正 `ヶ月`、`か所` 等量詞前的數字讀法；單獨的 0 讀作 `ゼロ`。
- **可信度：審核者背書不再壓過同一時間點上已有效的候選。** 同一時間點（0.18 秒內）已有有效候選且它在原本的仲裁中勝出時，不再讓審核者背書把它蓋掉（#131 可信度 37.93% → 41.38%）；其他情況維持原判定。

### v1.12.4（2026-12-04）
- **審核清單的「今晚修正」名單與免重啟啟用。** `outputs\review_focus.txt`（每行一個音檔絕對路徑，UTF-8，`#` 開頭為註解，空行略過）列出的歌不管清單狀態一律列出，提示裡列名「今晚修正：N 首」；改這個檔案後下一次輪詢就會套用，檔案不存在就沒有任何影響。清單路徑除了 `--checklist` 和 `LRC_REVIEW_CHECKLIST`，現在也可以寫在安裝資料夾的 `review_checklist.cfg`（一行路徑，`#` 為註解；`Review LRC.bat` 也讀同一個檔案）。沒有帶參數啟動的伺服器，熱更新後的新程序會自己讀這個檔案，所以不用重新啟動就會套用清單。 重點清單整個檔案是 UTF-8（有或沒有 BOM）或 UTF-16（有 BOM；沒有 BOM 時第一行每個奇數位元組都是 NUL 的 UTF-16LE）才會整個讀進來；寫入請用 `scripts/review_focus_add.py <音檔路徑>...`（UTF-8、LF、不重複、原子取代，檔案不存在就建立）。檔案解不開或混了不同編碼時，改用 UTF-8 逐行讀，含 NUL／替代字元、不是絕對路徑、或不是以音檔副檔名結尾的行各算 1 行「無法讀取」且不產生任何鍵（被截斷的路徑不會變成錯的鍵），其他行照常讀；不承諾救回混編碼的附加行，提示和記錄寫「重點清單有 N 行無法讀取（請用 review_focus_add.py 加入）」；`review_checklist.cfg` 開頭有 BOM 也不會讓 `Review LRC.bat` 讀錯路徑。 `review_checklist.cfg` 的路徑含 `%` 時 `Review LRC.bat` 不再二次展開。橫幅與記錄跟著它描述的清單一起換上，被丟棄的掃描不會動到橫幅。
- **審核清單只顯示「未審」和 LOSS 的歌。** 新增 `--checklist 路徑`（或環境變數 `LRC_REVIEW_CHECKLIST`）；`Review LRC.bat` 在找到 `DF_checklist.md` 時自動帶上。其他狀態的歌只是不列出，檔案、報告和審核紀錄都不動；改清單的狀態後，下一次輪詢就會更新。清單讀不到或讀不全時顯示全部歌曲並在頁面提示；拖放檔案或資料夾時不套用。有「未審/LOSS」但沒有報告的歌會在頁面提示列出。清單裡沒有那一列的報告（清單做好之後才對齊的歌）也不列出，但會在提示裡列名。從匯入面板對齊的歌（含重新對齊的 PASS 歌）在伺服器運行期間一律列出。手機的歌曲查詢（`/api/remote/lookup`）仍然找得到所有歌，包括被清單隱藏的。被清單隱藏的歌只要手機上有未解決的標記，就會列出（提示裡列名「手機標記」），標記解決後下次重建又照清單。清單沒有任何未審/LOSS 的歌時，空白頁面說「清單裡沒有未審/LOSS 的歌（隱藏 N 首）」，不再說報告被略過。需要重新啟動審核伺服器才會帶上新的 .bat 參數。
- **清單隱藏的歌被手機標記後的細節。** 手機標記只把那首歌自己的檔案加進輪詢基準，標記前才改的清單或新到的報告下一次輪詢仍會套用；手機先前查到的其他隱藏歌編號在下次完整重建前仍有效，已失效的編號回 409 song_changed（不再是 403 read-only）；橫幅與記錄的「N 首（隱藏 M 首）」會跟著標記重算，所有標記的歌合成一段「手機標記：N 首（歌名）」；清單隱藏與 bk／損壞報告同時存在時，空清單的說明兩者都寫；關掉的清單橫幅在文字沒變之前重新載入也不會再出現。
- **清單同一個鍵同時有顯示和隱藏的列時的處理。** 清單沒有路徑欄，兩張專輯各有 `Disc 1` 資料夾又有同名曲目時鍵會相同；這種鍵底下的報告一律列出（保守作法），並在橫幅與記錄寫「清單重複鍵：N（歌名）」。關掉的清單橫幅，文字消失或改變後再出現同一段時會重新顯示。
- **ffmpeg 讀不出來的 FLAC 也能對齊。** 有些 FLAC 在標籤區之後殘留舊封面資料，播放器能播，但 ffmpeg 解出 0 個樣本（#255 因此一直對不了）。現在解碼前先檢查：只有 ffmpeg 讀不出的 FLAC 才改用 libsndfile 解成暫存 WAV（樣本數必須等於 STREAMINFO），原檔不被改動，報告與 LRC 仍記錄原檔路徑；ffmpeg 讀得出的檔案走原本的路徑，結果不變。

### v1.12.3（2026-12-03）
- **順序強制不再移動有依據的時間。** 若某一行的原寫入時間有至少兩個來源支持（CTC 與模型家族，差距在 0.10 秒內），順序強制不會再把它移走；提議的時間會在 Review 頁面顯示為建議，該行標記為待檢查。
- **對現有 95 份報告的影響（66＋29 首，共 3389 行）：** 3 行改變，全部回到已審核的時間，其餘完全相同。
- **副作用：** 保留的那一行與它前一行都會標記為待檢查；相鄰一行可能失去「壓縮」標記（該標記原本只因被推擠而出現）。
- **未改變：** 跨度救援（span rescue）與重試階段。

### v1.12.2（2026-12-02）
- **新對齊的歌詞每行預設提前 0.1 秒。** 這是人耳／閱讀的感知提前：每一行的開始時間比偵測到的聲音早 0.1 秒。`--start-lead-ms 0` 或環境變數 `LRC_START_LEAD_MS=0`／`off` 可關閉。
- **已有的 LRC 不會被改動。** 只有新的對齊才套用。
- **`apply_start_lead.py` 修正。** 手改過的行不會被越過；對不上報告的歌整首跳過；負值會被拒絕。

### v1.12.1（2026-12-01）
- **批次按鈕移到「匯出到音檔」右邊。** 「全部 ✓ 寫入音檔（N）」改放在單首「匯出到音檔」旁邊，操作更順手。
- **波形改由伺服器處理。** 新增 `/api/song/<編號>/peaks`，伺服器只算目前視窗的波形高峰，手機不必再下載整首音檔來解碼；伺服器背景預先算好各首的波形並存在 `review_peaks_cache\`（不進 git），之後開歌直接讀快取。無法 seek 的格式（例如 WAV GSM610）改成循序解碼並照樣快取，暫時性的讀檔錯誤稍後重試。
- **音量數字框。** 音量可直接輸入數字。
- 對齊輸出和 v1.12.0 相同。

### v1.12.0（2026-12-01）
- **「全部 ✓ 寫入音檔」批次匯出（Ctrl+Shift+E）。** 審核頁歌曲列表新增「全部 ✓ 寫入音檔（N）」：把所有已確認（✓）的歌一首一首寫進各自音檔的歌詞標籤。開始前有確認視窗，依序執行、可隨時停止，結束後列出成功、失敗與略過的歌。
- **批次中的安全保護。** 每首歌匯出前都用 LRC 路徑重新找到那首歌（歌曲清單重新編號也不會寫錯歌），遇到 409 只重試一次；批次進行時儲存會被拒絕、背景重新整理延後；已有單首匯出在跑時，批次會等它結束再開始；歸檔失敗會另外列出並標示已移除的標記。批次不會讓對話框卡死。
- 對齊輸出和 v1.11.0 相同。

## v1.11

### v1.11.0（2026-12-01）
- **手機／其他電腦遠端審閱。** 審核頁可由同一個 tailnet 內的手機或其他電腦開啟（只限 tailnet，用 `tailscale serve` 的 8446 埠，不使用 Funnel）；遠端要主機白名單與遠端 token，被代理的請求一律不當成本機。審核頁新增「手機／遠端連線」面板與本機產生的配對 QR。
- **桌布歌詞 lookup／標記 API。** 手機桌布 App 可用 token 查詢歌詞（`/api/remote/lookup`，ETag 涵蓋索引、歌曲身分與標記狀態），並對句子標記需要審核（flag／clear，必須帶 `song_id`）；被拒絕的 POST 會讀完內容並關閉連線。
- **窄螢幕歌曲選單。** 審核頁在窄螢幕（手機）上提供歌曲選單，並顯示手機標記的標籤與清除鈕。
- **每晚備份 `scripts\review_backup.py`。** 備份 LRC、審核旁檔、`.bak` 與讀音字典到 `F:\LRC_backup`，每次一個快照加 manifest，未變動的檔案用硬連結、發佈前驗 sha256、不覆蓋既有目標、保留數量有上限；讀不到的舊檔不會丟，沿用上一份副本並警告，來源消失的檔案帶到期日。附工作排程器設定。
- **熱更新競態修正。** 熱更新 CLI 在交換期間連線失敗視為待處理並重試第一次探測，並補了競態測試。
- **其他修正。** 手機標記在儲存後保留、`.bak` 蒐集不受萬用字元影響、長路徑目錄可移除、標籤讀取移到儲存鎖外；README 加上遠端審閱、配對與備份的說明。

## v1.10

### v1.10.0（2026-11-30）
- **這個版本的對齊輸出和 v1.9.0 不同。** 多模型共識之後新增「順序保護」與「整段重定位」兩個預設開啟的階段（見下方 Choir 修正），部分歌的 LRC 會跟 v1.9.0 產生的不一樣；要回到 v1.9.0 的行為，用 `--span-rescue off --order-enforcement off`。另外審核頁的簡轉繁、編碼處理與發佈流程有大量修正。自 v1.9.0 起 109 個 commit（不含 merge）。
- **Choir 修正：順序保護與整段重定位（2026-11-19／11-20，`d54fb399`、`8d55abfa`、`2f51b09b`、`62a97542`、`f1bf5038`、`c71598fe`、`65a2c756`、`7b02be9a`、`c7f8e246`、`428f94de`、`9a17a602`、`c3c6e3ff`）。** 在多模型共識之後新增兩個階段，修整段錯位與句序倒退：
  - `--order-enforcement on|off`（預設 `on`）：寫出的時間不能比前一句早；比前一句早的句子被重新放在前後可信句子之間，多模型覆蓋推開太多原本正確的句子時改成撤銷覆蓋；最後再加一道輸出保護。
  - `--span-rescue on|off`（預設 `on`）：多個模型一致、但和 CTC 差很遠的句子，改用整段對齊的時間；有「分裂」的模型雲時不採用，起點候選用人聲的間隔、低谷與台階。`off` 不跑整段對齊，順序保護仍照自己的開關執行，並從人聲檔自己量出靜音位置。
  - 被動過的句子一律標成「需要審核」，審核頁寫明原因（「為維持歌詞順序而重新放置」「由整段模型重新定位」）並排在最前面。所有門檻（秒數、dB 相對於該人聲檔自己的音量）在 `multimodel_consensus._THRESHOLDS`，每次執行記進報告的 `span_rescue.thresholds` 與 `order_enforcement.thresholds`。README「順序保護與整段重定位」一節有開關說明。
  - 數字（29 首 BK、1081 句，和 Choir 修正前（`7ef7ddc2`）的輸出逐句比對人工校正）：誤差 ≤ 0.2 秒的句子 1020 → 1032，> 1 秒的 24 → 9，**沒有任何一句變差**，寫出的 LRC 與報告都沒有倒退的時間。Choir ‘S’ Choir（44 句）> 1 秒的句子 16 → 1，最大誤差 15.15 → 1.11 秒。另外 ミレニアの水槽 最大誤差 3.59 → 2.81 秒、影色舞 ≤ 0.2 秒的句子 46 → 47，其餘 26 首這幾項數字不變。
- **簡轉繁引擎重做（2026-11-15 ~ 11-17，`87db7861`、`aae26074`、`e992d684` 起到 `98f23693`）。** 審核頁的簡轉繁（s2tw）改為和 OpenCC 原版 `s2tw` 相同的分詞：規則表全空時輸出和 OpenCC 一字不差，每一個差異都是一條有理由、有正反例的規則（字面詞、封閉語境規則、偏好、整行），全部由 `scripts\test_zh_*.py` 跑。審核頁每句列出簡體候選與預覽、一對多的字標出其他寫法；「以我的歌詞為準」的偏好字（计划、了解、回归、注定 ……）只改字值、分詞沿用 OpenCC，並用兩步判斷處理和別的詞的衝突。依歌詞來回轉換的實測結果收斂：刪掉被審查打破的三條語境規則，每個現代詞各寫一條字面詞。設計與取捨見 `docs\ZH_S2TW_ROUNDTRIP.md`。
- **審核頁讀得懂更多編碼的 LRC（2026-11-12 ~ 11-17）。** 審核頁與對齊端共用一個編碼偵測 `scripts\text_encoding.py`（`669fee7b`）：可以讀 Big5／GBK（GB18030）／Shift-JIS（cp932）／UTF-16 的 LRC 與歌詞，也接受毫秒標籤；GBK 與 Big5 都能解碼時依位元組區段占比判斷（`e748f494`、`b1aa4f88`），短日文存成 GBK 的情況看假名證據決定讀成 GB18030 或拒絕（`4b9151de`、`454cecfc`、`6b00b1b3`）。**編碼不確定的歌詞檔會被拒絕、不當成亂碼讀入**，訊息是中文並告訴你用正確的編碼開啟後另存 UTF-8（`27621afa`）；編碼不確定的 LRC 一律拒絕寫入（儲存、轉換、匯出、羅馬字修改都回 409 `encoding_uncertain`，頁面顯示提示，`fc64d9bd`、`03a29ea7`）。修掉 GBK LRC 在審核頁出現空行（`b1aa4f88`）。
- **審核頁其他修正（2026-11-12 ~ 11-17，兩輪 bug 盲查）。** 以下每項都有對應 commit：
  - 一行有多個時間標籤時，展開成每個時間一行（頁面有提示，第一次寫入前留 `.orig` 備份，`51365644`）；`[offset:]` 併入時間（`78f0a688`、`6528f446`、`b2a09f1b`）；`[m:ss.xx]`、`[mm:ss]`、`[mm:ss.x]` 不再讓整首變唯讀或句子消失（`015ef3b0`）。
  - 存檔只改時間標籤、行尾連續兩個以上的 `*` 當歌詞（`db20960a`）；報告模式存成與下一句同時間後刪行不再把兩句併成一列而寫錯行（`7dd345cf`、`9376204d`）；在頁面改過時間的句子，行首（與緊接的行尾）`*` 標記一併去掉（`15011a74`）；匯出時去掉審核用的 `*` 並說明去了幾個（`9f21790c`）。
  - 儲存、羅馬字、匯出、決定紀錄都指明是哪一首，清單在頁面底下變動時回 409 並要求重新載入（`9376204d`）；熱更新前載入的舊頁面仍會記到決定、羅馬字與匯出回 409 `page_outdated`（`2d0279dd`）；取消匯入會殺掉整個對齊程序樹（`78ec0490`、`956b3514`）。
  - 無法寫入、路徑無效、檔名過長、磁碟已滿、POST 內容有孤立 surrogate 或巢狀過深等錯誤，頁面上都是一句中文（`40e22141`、`681faa60` 等）。
  - 熱更新 CLI 與測試：以 UTF-8 讀程序清單、連接埠探測範圍可由 `LRC_HOT_UPDATE_PORT_RANGE` 設定（`08cf07b9`、`f753c5f9`）。
- **發佈與對齊流程修正。** 已存在的輸出不加 `--overwrite` 時在第一階段前就拒絕、不等跑完 GPU 階段（`f32b2a21`）；發佈日誌（journal）先標已提交再刪除、鎖住時重試、已完成的發佈不再被回滾（`521088a0`、`5dbc229b`），有日誌時先復原再判斷輸出是否存在（`3f15fced`、`2dfce2ac`）；匯出後留下的審核旁檔在重跑時清掉，不會被當成手改而拒絕（`6913137e`）；`--lyrics` 或 `--anchor-hints` 配多個音檔是用法錯誤（exit 2，`4548eeef`）；`archive_stale_reports` 只歸檔音檔已不見的報告、同名檔一起搬、目標已存在時加編號（`e853d8c3`、`15de825b`）；`review_decisions_summary` 預設報告資料夾跟隨 `LRC_REPORT_DIR`（`0cee1184`）；和聲候選優先讀 TITLE 標籤、沒有演出者的標題卡不再讓候選中止（`6e9b782b`、`91f363d0`）。
- **啟動器（`review-lrc.ps1`、`launcher-names.ps1`、`align-lrc.ps1`，2026-11-16 ~ 11-17）。** 拖入含 `%NAME%` 的檔名會原樣傳給對齊與審核伺服器（復原邏輯集中在 `launcher-names.ps1`，`8e2cdee8`、`7d15a6a8`）；`Review LRC.bat` 也認 `LRC_VENV_PYTHON`（`d653a538`）；交給 `Review LRC.bat` 的每個參數原樣到 `review_server.py`，單橫線選項不再被 PowerShell 吃掉（`44eed68c`）；`align-lrc.ps1` 即使有歌失敗也印出每首結果與批次摘要（`9d202d1b`）。
- **文件（2026-11-11 ~ 11-17）。** 新增 MIT 授權（`LICENSE`，`49fcc8f4`）；README 加上可被搜尋的中英簡介（`b17bb341`）、去除 AI 味的用語（`f109630e`）；新增模組架構地圖 `docs\architecture\`（分層圖與互動頁，`5f1ad606`，白話版 `7ef7ddc2`，隨 `98f23693` 更新 `f03a14ce`）。
- **lyricsee 不再隨公開 repo 發佈，改為本機保留（`052e9fa0`）。**
- **測試。** v1.9.0 完整測試 Ran 1615 tests，OK（skipped=3）；v1.10.0 完整測試 Ran 2037 tests，OK（skipped=1，lyricsee 資料夾不在公開 repo 的那一項），另有 `node scripts\test_review_page.js`、`node scripts\test_review_drafts.js`。測試不再顯示任何視窗（有 watcher 斷言）、不讀寫磁碟模型快取，也不留下伺服器程序（`9b01055d`、`4dd9c901`、`9fb80bcf`）。

## v1.9

### v1.9.0（2026-11-11）
- **這個版本是審核頁、lyricsee 與內部整理的版本。** 對齊準確度與 v1.8.0 相同；段落級重對齊以關閉的診斷功能隨附。
- **匯出到音檔（Ctrl+Shift+S）。** 審核頁新增「匯出到音檔」：確認視窗列出目標音檔與是否已有內嵌歌詞，按「匯出」把目前的 LRC 寫進 FLAC 的 `LYRICS` 或 M4A 的 `©lyr` 標籤（只改標籤、不重新編碼；有未儲存的改動會先儲存）。寫入前把舊標籤記進 `export-log.jsonl`，寫入後檢查標籤內容、音訊內容、其他標籤、封面都沒變，不符就還原原檔。新增相依套件 mutagen。
- **段落級重對齊（segment realign）。** 全曲 CTC 與 local window 之後、Central 之前多一個階段：用歌詞結構（副歌各次出現的對應行間隔必須一樣、每行長度要對得上有人聲的秒數、時間必須單調遞增）在 0.1 秒格上重算每一行該在哪裡；有 raw ASR 佐證或 CTC 分數夠高的行是錨點。被結構推開超過 1 秒的連續幾行組成一個 run，在前後沒被動到的行之間的時間窗內再跑一次 bounded CTC，結果跟全曲 CTC 給這一行的時間差 0.5 秒以上才以 `segment-realign-ctc` 候選交給 Central 決定（差不到 0.5 秒只算確認、不產候選；第四輪 replay 20 個候選有 14 個是這種確認）。候選的 identity 標成 unavailable（跟 local window 的 wide fallback 一樣）：bounded CTC 路徑不是身分證據，候選不能自己通過 Central 的最小證明，也不能被 previous+current 聯合邊界觀測認證成 `ctc-joint-boundary-consensus`，只有 Raw／WhisperX 佐證或 Whisper 探針能把它抬起來（第三、四輪 replay：終点 e21 的候選 79.616 宣告 identity、被聯合邊界觀測認證、該行變成 selected，e20 的多模型共識視窗從 32 秒縮成 10 秒，e20 因此偏離校正 1.03 秒）。不改任何時間、不碰輸出；錨點不到 35% 的歌整首不碰；沒有 run 的歌零模型呼叫，LRC 完全相同。預設關閉（`--segment-realign off`）。五輪 PC replay（2026-10-28 完成）沒有修到任何一行，預設維持關閉；`--segment-realign auto` 或 `LRC_SEGMENT_REALIGN=auto` 只作診斷用。開啟時報告多 `segment_realign` 區塊（skeleton 為 SEGMENT_CURRENT 的歌（第二輪 39 首中的影色舞、遠雷、远航星）不跑 local window 與本階段，報告沒有這個區塊）；`LRC_ALGORITHM_REVISION` 改為 `2026-10-25-lrc-v2.0-segment-realign`（字串裡的 v2.0 是開發期代號，不是版號）。鎖定的錯誤：副歌某行唱成下一次出現、整段被排到間奏、時間倒退——36 首驗證集上抓到 6 行 ≥ 1 秒的大錯（My Dearest 5 行、影色舞 1 行），誤報 2 行；2–5 秒的整段平移和 0.5–1 秒的行級偏移不在範圍。PC replay（39 首 B2w_input + 20 首 DF，auto vs off）：第二輪 39/39 byte-identical、0 修正 / 0 新壞、pipeline 時間 +1.3%；第三輪 38/39、0 修正 / 1 新壞（上述終点 e20）；第四輪（0.5 秒門檻）同樣 38/39、同一行新壞——門檻擋掉 14 個確認候選，但 e21 的候選離階段輸入 3.0 秒、擋不到；第五輪（identity unavailable）39/39 byte-identical、0 修正 / 0 新壞，df 20/20。唯一真錯且曾有候選的夢遊 e14（第三輪候選 85.70、校正 85.45、寫出 83.16、全曲 CTC 85.59）被 Central 以 previous-tail-ownership-unknown / insufficient-minimum-proof 拒絕，跟該行其他候選一樣；第四輪起門檻把它當成全曲 CTC 的確認——錯在 Central 沒有證明時的 provisional 選擇，不是 CTC 路徑。v1.9.0 的對齊準確度與 v1.8.0 相同；「36 首抓到 6 行大錯」是離線結構圖評估的數字，生產路徑這 6 行目前碰不到（My Dearest 錨點不足被跳過、影色舞走 SEGMENT_CURRENT）。
- **整首高風險（Choir 類）。** 結構圖幾乎抓不到錨點（可信行 < 20%）或至少一半（≥ 8 行）的句子需審的歌，審核頁標題旁顯示「整首高風險 N/M 句需審」並在工作區說明，建議整首聽過再逐句確認。對齊本身不變。
- **審核頁預設列出整首歌詞。** 清單照歌詞順序列出每一句，不再只列待審的句子；沒被標記的句子寫「未標記」，偵測漏掉的錯也能直接點那句修正，修正會記進 review-decisions.jsonl（含 `review` 欄位），可以拿來統計漏標。剩餘句數仍只算待審的句子。清單下方的按鈕或 `?` 視窗可切回只看待審（依風險分組），選擇記在瀏覽器裡。
- **評估集重建。** 45 份校正 LRC 依「和任一工具輸出到百分秒完全相同的行比例」分組：15 份獨立（562 行）；22 份衍生（相同行 > 10%），其中 B2w3 有配對的 21 首、813 行當回歸；8 份對不到任何工具輸出、不進評估（其中远航星的告别、The Day the Starlight Arrived、ビビッド 3 份是 0.1 秒格手標）。評估以 15 份獨立校正為主，衍生校正只當回歸（不能變差），審聽紀錄（37 行）另計。起點：independent bad（> 0.5 秒）16 行、derived 40 行（Choir ‘S’ Choir 17 行）。
- **審核頁：匯出到音檔的驗證與歸檔。** 驗證改為直接比對音訊內容的位元組（FLAC 比對音訊幀、M4A 比對 `mdat`，只有無法解析容器時才退回 ffmpeg 解碼比對）；匯出成功後該首 `.lrc` 預設搬到 `checked\`（環境變數 `LRC_EXPORT_ARCHIVE_DIR`，見 README）。
- **審核頁：整行刪除。** 歌詞裡不該存在的一行，可以在該句的卡片按「刪除」，標成「待刪除」，按 `Ctrl+S` 時才連同其他修改一起從 LRC 拿掉，「復原刪除」可取消。刪除不會影響其他句的「已確認」標記與草稿；刪掉會讓前後兩句併成一句時存檔被拒絕；存檔出錯時 LRC 還原成存檔前的樣子；被刪的行記在編輯紀錄裡。
- **審核頁：可略過隱藏與免審。** 可略過的句子預設不列出（`?` 視窗可勾選顯示）；只剩可略過句子的歌標「免審」，排在待確認的最後面。
- **審核頁：間隔過短。** 沒被標為待審、但到下一句的間隔不到這首歌一般間隔中位數三分之一的句子，加上「間隔過短」小標記並歸入「一般」組；只是提醒，不改時間，有這種句子的歌不標「免審」。
- **審核頁：直接輸入時間。** 選定那句的時間是輸入框，可打 `mm:ss.xx`、`m:ss.x`、純秒數，或 `+0.1`／`-0.05` 的相對值；`Enter` 套用、`Esc` 取消，格式不對會標紅且不改任何東西。
- **審核頁：羅馬字與讀音覆寫表。** 目前這句下方顯示羅馬字（只供參考，不影響對齊用的讀音），讀音依「手動 > 振假名（UtaTen）> 字典 > 分析器」決定，並標出來源（自動／字典／手動）；點羅馬字那一行就能直接改，結果存在該首旁邊，也可以選擇加進所有歌共用的 `scripts\reading_overrides.tsv`；`scripts\furigana_audit.py` 會拿振假名比對快取的辨識結果，讀音可能不同的句子標徽章並寫出 `romaji_audit.md`。
- **審核頁：草稿與固定連接埠。** 還沒儲存的修改會自動存成草稿，重新整理或重開後還原（LRC 沒變才還原，舊草稿可選「捨棄」或「仍然套用」）；兩個分頁同時修改同一首歌不會互相蓋掉。審核頁連接埠固定為 58400（環境變數 `LRC_REVIEW_PORT`，被占用時往後找並在頁面上通知）。
- **審核頁：熱更新與關閉伺服器。** 程式更新時，閒置中的審核伺服器原地換成新版，連接埠不變、草稿保留（`scripts\review_hot_update.py`）；頁面頂欄多「關閉伺服器」按鈕（要確認，存檔、匯出或重掃進行中會拒絕）。審核伺服器一定有可見的視窗。
- **審核頁：移除唯讀狀態。** 一律以 LRC 檔為準：報告對不上時改用 LRC 本身的時間標記分組，只有找不到、已匯出或無法解析的 LRC 才唯讀；手標（`*`）的歌不再被藏起來。
- **審核頁：更快、更穩。** 開歌、匯出、播放都不再觸發整個資料夾重掃，儲存只寫目前開著的那一首，伺服器自己的寫入不會讓頁面重新整理；匯出的等待時間縮短，狀態列用黃（匯出中，顯示秒數）、綠（已寫入並驗證）、紅（失敗）三色。
- **審核頁：括號歌詞標「可能沒唱」。** 歌詞括號裡的內容（和聲、合唱）可能沒被唱出來，審核頁在那句旁加安靜的「可能沒唱（括號）」小標記（由 lyricsee 產生，只是提醒，不改時間）。
- **審核頁：和聲候選與只聽和聲軌。** 括號歌詞行多一顆「和聲候選」按鈕，按下去跳到和聲軌上找到的起點並試聽，不會改這句的時間；頂欄的「只聽和聲軌」只播放和聲軌（同一條時間軸）。候選由 `scripts\harmony_candidates.py` 事先產生。候選按鈕也固定依 1 2 3（維持排最後）排列，不再依時間排序。
- **審核頁：審核理由寫實話。** 每句要嘛寫「偵測到問題」（附訊號與數字），要嘛寫「未自動確認」（附缺少什麼證據）；候選全部一致、沒發現問題的句子歸入可略過。
- **試過後移除。** 按 `T` 設定起點、波形上的候選刻度，加入不久就移除了；全域「每句起點提前 100 ms」試過後預設改回 0（`--start-lead-ms`／`LRC_START_LEAD_MS` 仍可開啟）。
- **對齊：阿拉伯數字讀成漢數字。** 只用在對齊用的文字，畫面上的歌詞不變；含阿拉伯數字的歌，對齊結果可能與 v1.8.0 不同。
- **對齊：接受 `.m4a`。** 對齊、批次流程與審核頁都能處理 M4A。
- **lyricsee：一律輸出繁體（台灣）中文。** 原文歌詞只轉真正的簡體字，翻譯一律轉。
- **lyricsee：搜尋更廣。** 多個搜尋引擎、多組查詢（Yahoo JP、Bing、`site:`）並用檔案自己的標籤與專輯資料夾名；`--cdp`（或 `LYRICSEE_CDP=1`）才會用執行中的 Chrome 做最後一輪 Google 搜尋。
- **lyricsee：自動挑候選。** 依跨來源一致與辨識結果比對自動選歌詞；審核頁可接受或拒絕候選，沒驗證的候選留給人工看，接受時寫出清理過的原文歌詞。
- **lyricsee：翻譯貼文與翻譯後端。** 接受歌詞翻譯貼文並寫入人工翻譯（要確認歌手）；機器翻譯改為 Gemini 優先、其次 OOGG（`--translator gemini|oogg|auto`），`sources.json` 記錄用了哪個後端與模型。
- **lyricsee：補漏句。** 主要來源漏掉的短副歌或結尾句，若另一個一致的來源有，就補回原本的位置（最多 3 行、不取自部落格頁、有記錄）。
- **lyricsee：歌詞品質閘門。** 偵測並去掉譯者註解與曲目列，檢查翻譯串到隔壁行、順序、日文異體字、未翻譯與長度比；`sources.json` 記錄 `needs_review` 與問題清單。
- **`auto_lrc.py` 拆成模組。** 先拆成 15 個模組，再把其中 5 個細分成 16 個更小的模組，全部是純搬移，`auto_lrc` 仍轉出原有名稱；演算法來源 hash 改為涵蓋全部模組檔（任一檔案變動都會讓快取 identity 改變）。
- **測試。** `test_core_logic.py` 拆成依主題命名的 `test_core_*` 檔；新增拆分守門測試（模組清單、名稱集合、import 無循環、patch 落在讀取該名稱的模組等）。
- **文件。** README 重畫演算流程圖，標出每個步驟用的模型。
- **測試。** `scripts\test_segment_realign.py`（+6）、`scripts\test_v2_segment_realign_stage.py`（新，fake helper 8 題）、`scripts\test_review_presentation.py`（+3）；`check_public.py` 納入新測試。

## v1.8

### v1.8.0
- **審核句子的「可略過」層多一條規則（R5）。** 一般層的句子如果跟前後兩句銜接得合理（上一句唱得完、這一句塞得進下一句之前、至少一側相鄰句在 2 秒內、CTC 辨識長度不超過預估的兩倍），也歸入可略過。36 首有校正歌詞的歌上多略過 47 句（44 句在 0.2 秒內、3 句在 0.5 秒內、沒有超過 0.5 秒的），要人工看的句子 161 → 114；可略過層漏掉的大錯維持 2 句。每句多了 `risk_basis`（agreement／fit／model-disagreement／many-codes／default），審核紀錄也寫進去。
- **審核頁更快的操作（R5）。** 「換句時自動播放」（Enter／K／↑↓ 跳到下一句就先播開頭）和可略過層的「全部維持」按鈕預設開啟，`?` 視窗可關；新快捷鍵 `Shift+A`／`Shift+B` 直接採用 A／B 並跳下一句。候選列加入對齊時權衡過但沒選的 alignment hypotheses。
- **審核頁音量滑桿。** 頂欄以 dB 顯示音量（0 ～ −100 dB，與 foobar2000 相同），滾輪每次 ±1 dB，`M` 靜音；音量記在瀏覽器裡。
- **審核句子依風險分組。** 每句需審的句子在載入時分成「高風險」「一般」「可略過」：帶模型不一致碼、或理由碼超過六個且沒有 WhisperX 逐句證據的是高風險；五個以上來源在 0.3 秒內一致、且 0.5 秒外沒有強競爭者的是可略過。可略過的句子預設收起、不算在剩餘句數裡；每筆審核紀錄都帶 `risk` 欄位。36 首驗證集上，誤差超過 0.5 秒的 45 句有 38 句落在高風險、2 句落在可略過。
- **歌曲清單列出所有跑過的歌。** 不帶參數的 `Review LRC.bat` 和批次結束後打開的頁面都開整個報告目錄；左側分「待確認」和可收合的「已確認」。
- **審核頁載入加速。** 每次載入只解析每份報告一次（原本每個 FLAC 目標都重新解析全部報告，O(n²)）。180 首合成報告由 FLAC 路徑載入：250.8 秒 → 3.8 秒，頁面資料 byte-identical。
- **最終 pass 加速。** 檔案摘要依 stat 身分記住（`scripts\file_digest.py`，64 MiB 以上的檔案另外存在 `cache\runtime-identity`），同一個程序不再重讀 3 GB 的 Whisper 模型；WhisperX 對齊模型查詢結果記在磁碟，只要直譯器、helper、語言和 hub cache 沒變就不再重新探測；尾音證據的 context 驗證和候選區段分析依物件身分記住。
- **長歌名修正。** reviewer 暫存路徑不再超過 Windows MAX_PATH。
- **lyricsee。** 輸出改回 `<歌名>.lyrics.txt`，舊的 `.txt` 檔自動搬移。Neutron 播放器讀 `.txt` 比 `.lrc` 先，手動檢查會暴雷；LRC tools 本來就先讀 `.lyrics.txt`。
- **lyricsee 歌詞來源改為 uta-net 優先並交叉驗證。** 先以標題搜尋 uta-net，只接受標題與歌手都對上的那一列，再取 `div#kashi_area`；UtaTen（うたてん，同為授權歌詞站，取 `div.hiragana` 並去掉振假名）為第二來源，J-Lyric（完全一致搜尋，取 `p#Lyric`）為第三來源；LRCLIB 與歌詞頁改為備援。DuckDuckGo 在同一次執行連續超時兩次後就略過，不再每首耗 40 秒。兩個獨立來源同意（假名／漢字、ラララ、標點、全半形等寫法差異不算，不同字才算）或 uta-net 加內容健全性檢查才記為 `verified`；只有單一來源時記為 `unverified` 並在下次執行重抓。run table 與 provenance 新增 `verification`、`verified_by`、`sources`、`diff_lines`、`notation_diffs`，差異只記行號與片段。抓錯歌（例如 `Call you` 對到 `I Call Your Name`）在標題／歌手關卡就被擋下；同名多列但歌手對不上時，用 LRCLIB 的文字挑出歌い出し相符的那一列，仍須全文同意才採用。兩份歌詞的比對是在整段文字上對齊再回推行號，所以 uta-net 與 LRCLIB 斷行方式不同也不會被當成缺行。
- **測試。** 新增 `scripts\test_final_pass_memo.py`（尾音 context 驗證記憶、WhisperX 模型查詢磁碟記憶、hub 指紋）、`file_digest` 的 memo 讀寫測試、審核頁的音量滑桿／待確認已確認分組／風險分組測試、以及審核頁「每份報告只解析一次」的回歸測試。

## v1.7

### v1.7.2
- README 改寫成中文使用說明：安裝、產生 LRC、審核、快捷鍵、產生的檔案、常見問題和已知限制。版本紀錄移到 `CHANGELOG.md`，演算法與評估細節移到 `docs/TECHNICAL.md`。
- 審核卡片下方的「上一句」「下一句」分成兩行顯示。
- 對齊結果和存檔流程與 v1.7.1 相同。

### v1.7.1
- 審核頁會記錄每一句的審核結果：按「維持」（K）或「接受，下一筆」（Enter）時，在報告旁的 `<歌名>.review-decisions.jsonl` 追加一行，內容是維持或修改、選定的時間，以及這句的狀態和理由碼。不需要按儲存。
- 新增 `scripts\review_decisions_summary.py`：統計每種理由碼最後被維持和被修改的比例，用來依真實結果調整審核門檻。
- 匯入面板的佇列只顯示最新一次和正在跑的工作，「開始審核」只會有一顆。

### v1.7.0
- **在審核頁新增歌曲。** 按「＋ 新增歌曲」，用 Windows 選檔視窗選 FLAC 或資料夾（也可以貼路徑）。面板會顯示每首找到的歌詞檔（順序同命令列：`.lyrics.lrc` → `.lyrics.txt` → `.txt`），缺歌詞可直接貼上，存成 FLAC 旁的 `<歌名>.lyrics.txt`。已有 LRC 的歌要勾「覆蓋」才會重跑。按「開始對齊」後一次跑一首，跑完自動出現在歌曲清單，失敗的會顯示原因和紀錄檔，可以重試。佇列狀態存在 `outputs\jobs`。不支援把檔案直接拖進瀏覽器，因為瀏覽器拿不到檔案的真實路徑。
- **哪裡拖進來就在哪裡審。** 把資料夾、FLAC 或 LRC 拖到 `Review LRC.bat`，就審核並存回那個資料夾裡的檔案，不管歌曲原本在哪裡對齊的。FLAC 或 LRC 被搬走時，會在另一個檔旁邊找；沒有 FLAC 時改播人聲 stem。不帶參數執行 `Review LRC.bat` 只開上一次執行的歌。只有 `LRC bk` 資料夾不會被列入。
- **自動重新整理。** 頁面每 3 秒檢查一次，有新的 FLAC、LRC 變動或新的對齊結果時自動更新，已暫存的修改會保留。
- **審核門檻（B2 階梯，中間檔）。** 寫出結果時，理由碼全部屬於弱理由的 REVIEW 句會降成 UNTRUSTED（未驗證），不會升成 TRUSTED。在 36 首的 B2 測試集上，REVIEW 從 538 句降到 232 句，沒有任何一句時間被改動，誤差超過 1 秒的 37 句裡有 35 句仍留在 REVIEW。報告會記錄 `weak_review_policy`。
- **小修正。** 批次摘要只涵蓋這次排入的歌；空白的審核頁會說明哪些報告被略過和原因；進度數字一致；沒有改動時按 Ctrl+S 會說明；缺少 `ffprobe` 不再讓標題處理當掉。
- 內含 **lyricsee v2**（抓歌詞與 OOGG 翻譯，位於 `lyricsee\`）。

## v1.6

v1.6.1: songs whose LRC no longer exists (`lrc-missing`, typically reports left behind by old test runs) are no longer shown as finished; the song list folds them into one "另有 N 首找不到 LRC" line and the page says why they cannot be reviewed. `scripts/archive_stale_reports.py` lists those reports and, with `--apply`, moves them and their sidecars into `outputs/reports/_archive/`. Alignment unchanged.

Review page redesign. Line timing policy, report format and the save flow are unchanged; v1.6 only changes how a review row is presented and operated.

- **One line at a time.** The page shows the current line as one card: lyric, a one-sentence reason in plain language, the waveform, and at most three timing options, A / B / keep (`1` / `2` / `3`). Candidates closer than 0.25 s are merged into one option; candidates within 0.15 s of the current timestamp fold into "keep". The raw candidate list, internal source names, severity and reason codes sit in a collapsible "詳細" fold.
- **Reason as a sentence.** `row["reason_text"]` is derived server-side from the reason codes by priority (vocal absent → order problem → early opening → detector disagreement → silent risk → repeated line → weak evidence); the per-code labels remain in the fold.
- **Waveform that explains itself.** Markers for the current time, options A/B and the previous/next line; a 0.5 s ruler; when the vocal stem cannot be read the page decodes the FLAC in the browser instead, and when neither works it says why instead of showing an empty box.
- **Progress, not tabs.** A song list with remaining counts replaces the tab wall; the page opens on the first song that still has rows to review; stat tiles show this song's progress, remaining rows here and overall, and unsaved edits; the per-song queue is a list of one-line rows with a verdict chip. `Enter` accepts and moves on, `K` keeps, `U` undoes, `← →` nudge, `Tab` opens the fold, `?` lists the keys.
- **New module** `scripts/review_presentation.py` (`present_options`, `reason_sentence`) with tests; the review server adds `options` and `reason_text` to each row and keeps every previous field.

## v1.5

Architecture update: reproducible runs on any install path, visible reviewer health, less review noise. Line timing policy unchanged.

- **Portable model cache (schema 2).** Cache identities no longer embed absolute paths or machine-specific strings, so a cache copied to another folder or drive replays byte-identically. `scripts/migrate_model_cache.py --src --dst` upgrades an existing cache (add-only; the source is never modified). The r2 reviewer sidecars are now cached too, so a cache-only replay reproduces the full reviewer-validity run instead of silently degrading.
- **`scripts/runtime_paths.py`** is the single source of runtime locations, with environment overrides: `LRC_VENV_PYTHON`, `LRC_WHISPER_CLI`, `LRC_WHISPER_MODEL`, `LRC_FFMPEG`, `HF_HUB_CACHE`/`HF_HOME`, `LRC_MODEL_CACHE_DIR`, `LRC_REPORT_DIR`. `doctor.py` reports them.
- **Reviewer status on every report.** `report["reviewer_status"]` lists each reviewer step with its exit code and status (`OK`, `FAILED`, `MISSING_UNSUPPORTED`, `SKIPPED_DEPENDENCY`, `TIMEOUT`, `LAUNCH_ERROR`); the batch summary shows reviewers OK/total. `--strict-reviewers` makes r2 exit 4 when a step is not acceptable. Subprocesses honour `LRC_SUBPROCESS_TIMEOUT_SECONDS` (default 7200) and GPU lock waits honour `LRC_LOCK_TIMEOUT_SECONDS` (default 1800); the persistent helper workers exit when their parent process disappears.
- **Single writer for the review summary.** `review_required`, its count/percent and `verification_counts` are derived in one place and checked against the per-row reason classes; `scripts/report_diff.py` compares two reports key by key for regression gates.
- **Review noise: F4 demoted.** `F4-ctc-final-disagreement` alone no longer forces a row into REVIEW (audit: it never pointed at a line that needed a human). The code is still recorded; the row's status follows its timing evidence. On the validation pool REVIEW rows drop from 596 to 574 with no change to TRUSTED rows.
- **Repository hygiene.** All `scripts/*.py` and docs are tracked (the old `.gitignore` pattern dropped scripts silently).

Measured on the 39-song / 1487-line validation pool (v1.5 baseline B2, cache-only replay byte-identical 39/39):

| Measure | v1.4.0 (B1) | v1.5.0 (B2) |
|---|---|---|
| Lines within 0.2 s (PCO@0.2) | 1362 / 1487 | 1360 / 1487 |
| Lines off by more than 0.5 s | 59 | 60 |
| Lines off by more than 1 s | 40 | 40 |
| TRUSTED lines off by more than 1 s | 0 | 0 |
| REVIEW / UNTRUSTED / TRUSTED rows | 584 / 390 / 513 | 574 / 329 / 584 |

The small timing difference comes from the r2 reviewers now running (and being cached) on every song; in v1.4 a reviewer failure degraded silently. 19 of 39 LRCs differ from v1.4.0 by at least one line; 5 lines move by more than 0.2 s.

## v1.4

- Review page opens automatically after a batch alignment that produced review rows; `LRC_NO_REVIEW=1` disables it; install paths with spaces are supported.
- Candidates can be listened to and applied by click or digit key; each chip shows how many other candidates agree within ±0.15 s; overflow candidates sit in a collapsible list.
- A/B playback alternates the current and the selected candidate timestamps.
- Vocal-stem waveform strip for the selected row with drag adjustment, plus visible ±0.1 s nudges and JIS-safe bracket keys.
- Plain-language reason text for every review row.
- Transactional save: the LRC, the first-save `.auto.lrc` and the edit log are staged and published together; a failed save leaves the files unchanged.
- Timing and alignment algorithm unchanged from v1.3.1 (39-song cache-only replay byte-identical).

## v1.3

v1.3.1 is an installation and packaging update. It does not change the v1.3 timing or alignment policy. The setup path now builds the repository-local ASR environment, pins the validated dependencies and third-party binaries, can prefetch the production models, and finishes with a doctor check.

v1.3 adds a post-Central multimodel consensus layer and stronger review flagging on top of the v1.2 architecture.

- **Multimodel consensus (post-Central):** rows that Central leaves unresolved are re-aligned by MMS, MMS-1B (eng/jpn), three English CTC models and a Japanese CTC model. A new time is accepted only when at least three model families agree within 0.10 s (MMS required) and the occurrence/boundary guards pass.
- **Review flags:** `model-disagreement` and `silent-risk` mark lines where the models disagree or the timing pattern is risky, so large errors are surfaced for review instead of being written silently.
- **Reproducible reruns:** model outputs are cached by execution identity, so cache-only replays reproduce a run exactly.

Measured on the 39-song / 1487-line manually checked validation pool (cache-only replay of the v1.3.0 release):

| Measure | v1.3.0 |
|---|---|
| Lines within 0.2 s (PCO@0.2) | 1362 / 1487 (91.6%) |
| Lines off by more than 0.5 s | 59 |
| Lines off by more than 1 s | 40, all flagged for review |
| TRUSTED lines off by more than 1 s | 0 |
| Test suite | 1031 passed, 5 skipped |

These results describe this corpus and do not predict accuracy on arbitrary songs. The v1.2 sections below are kept for history.

## v1.2

Architecture rewrite around Central arbitration and independent reviewer evidence (tag `v1.2.0`, 2026-10-04).

- Central becomes the single authority that selects the timestamp written to each lyric row; CTC and Whisper-family systems become evidence producers instead of competing final writers.
- R1 `gross-rescue` and R2 `reviewer-validity` arbiter modes are introduced. R2 can validate only registered soft evidence gaps, using independent HUBP / WhisperX / XLSR evidence, and otherwise fails closed.
- User-facing runs acquire reviewer evidence automatically; reviewer trust labels stay diagnostic and separate from timestamp selection.
- Automatic inference is separated from checked-reference timing; checked timestamps remain available only through explicit assisted modes.
- Validation and reporting are expanded around per-row evidence, review status and reproducible evaluation (see "Current architecture", "Arbiter modes" and "Evaluation method" below).

## v1.1

CTC becomes the primary forced-alignment path and is evaluated alongside the original WhisperX-assisted pipeline (June–July 2026, no release tag).

- Added MMS/CTC forced alignment (`torchaudio.pipelines.MMS_FA`) over the known lyric sequence, with Japanese lyrics romanized for the CTC/Viterbi pass.
- `auto` runs the CTC and the whisper.cpp + WhisperX candidates and selects by backend-aware report quality; near-ties favour CTC because it is constrained to the prepared lyric order.
- Added auditable CTC reports, alignment against isolated vocal stems, conservative acoustic onset correction and experimental vocal-onset refinement.
- Added quantitative checked-song regression gates and alignment summaries.
- Hardened repeated-line and late-ASR cases while preserving the prepared lyric order.

## v1.0

Initial public release of the local timeline aligner (2026-06-16).

- Align prepared lyrics to FLAC without generating or rewriting lyric text.
- Use whisper.cpp ASR anchors plus WhisperX forced alignment for untimed lyrics, with CUDA acceleration when available.
- Reuse checked LRC timing when explicitly supplied and the text order matches.
- Write a same-name `.lrc` together with an auditable alignment report.
- Establish fail-loudly / report-first behaviour and private checked-song regression gates.
