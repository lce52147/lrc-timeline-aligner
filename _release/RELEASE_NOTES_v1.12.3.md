## LRC Timeline Aligner v1.12.3

v1.12.3 讓順序強制保留有依據的時間。完整紀錄見 `CHANGELOG.md`。

### 對齊
- **有依據的時間不再被移動。** 某一行的原寫入時間若有至少兩個來源支持（CTC 與模型家族，差距在 0.10 秒內），順序強制不會移動它；提議的時間會在 Review 頁面顯示為建議，該行標記為待檢查。
- **對現有 95 份報告（66＋29 首，共 3389 行）的影響：** 3 行改變，全部回到已審核的時間，其餘完全相同。
- **副作用：** 保留的那一行與它前一行都會標記為待檢查；相鄰一行可能失去「壓縮」標記（該標記原本只因被推擠而出現）。
- **未改變：** 跨度救援與重試階段。

### English
- Order enforcement no longer moves a line whose written time is supported by at least two sources (CTC + model families within 0.10 s); the proposed time is shown in the Review page as a suggestion and the line is marked for review.
- On the 95 stored reports (66 + 29 songs, 3389 lines) 3 lines change, all back to the reviewed time; everything else is identical.
- Side effects: a kept line and the line before it are both marked for review; a neighbouring line can lose the "compressed" mark that only existed because of the push.
- Not changed: span rescue, retry stage.
