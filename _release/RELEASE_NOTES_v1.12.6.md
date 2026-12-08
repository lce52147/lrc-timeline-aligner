## LRC Timeline Aligner v1.12.6

v1.12.6 修正審核頁把基準測試用的 LRC 當成歌詞的問題。完整紀錄見 `CHANGELOG.md`。

### 審核頁
- **不再提供或編輯外來的 LRC。** 報告的輸出 LRC 不在音檔旁邊（例如 `01. 雨模様` 對到 `rain_auto_selection_benchmark.lrc`）時，音檔旁的 LRC 優先，沒有就顯示沒有 PC 歌詞；同一首歌已有報告擁有該 LRC 時，外來輸出的報告不再列成第二首歌。儲存、轉換、備份與拖放套用同一規則。
- **手機查詢。** 同名歌曲優先選音檔存在的那一首；只有請求長度為正且相符時才收斂，否則回 409 不明確。
- 審核伺服器下次啟動即套用。

### English
- Review no longer serves or edits a benchmark/test LRC as a song's lyrics: when a report's output LRC is not beside its audio (e.g. 01. 雨模様 resolving to rain_auto_selection_benchmark.lrc), the LRC beside the audio wins, otherwise the song shows no PC lyrics; such a foreign-output report is not listed as a second song when another report of the same audio owns the LRC. Save, convert, backup and drag-in follow the same rule.
- Phone lookup prefers the song whose audio exists and narrows a shared stem only on a positive, matching duration; otherwise 409 ambiguous.
- Applies the next time the Review server starts.