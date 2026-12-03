## LRC Timeline Aligner v1.12.4

v1.12.4 讓審核清單跟著 DF 清單走，並讓壞掉的 FLAC 也能解碼。完整紀錄見 `CHANGELOG.md`。

### 審核清單
- **只列出該審的歌。** 審核頁面只列出 DF 清單中「未審」和 LOSS 的歌，加上 `outputs\review_focus.txt`（今晚修正）裡的歌；其餘的歌只在記憶體中隱藏，磁碟上的檔案完全不變。
- **清單路徑來源。** `--checklist`、環境變數 `LRC_REVIEW_CHECKLIST`，或安裝資料夾裡的 `review_checklist.cfg`。清單缺少或讀不到時，所有歌都會顯示並出現提示橫幅。
- **今晚修正名單。** `scripts/review_focus_add.py` 可以安全地把歌加入名單。

### 解碼
- **容錯的 FLAC 解碼。** FLAC 裡有壞掉的影格（例如 #255）時，會略過壞影格繼續解碼，不再整首失敗；正常檔案的解碼結果與原本逐位元相同。

### English
- The Review list follows the DF checklist: only 未審 and LOSS rows are listed, plus the songs in `outputs\review_focus.txt`; everything else is hidden in memory only and nothing on disk changes. The checklist path comes from `--checklist`, the env var `LRC_REVIEW_CHECKLIST` or `review_checklist.cfg`; a missing or unreadable checklist shows everything with a banner. `scripts/review_focus_add.py` appends to the focus list safely.
- Tolerant FLAC decode: a song whose FLAC has a broken frame (e.g. #255) now decodes with the bad frame skipped instead of failing; normal files decode byte-identical.
