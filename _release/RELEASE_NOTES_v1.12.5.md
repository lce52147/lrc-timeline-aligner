## LRC Timeline Aligner v1.12.5

v1.12.5 修正振假名歌詞的讀音，並收斂審核者背書的影響範圍。完整紀錄見 `CHANGELOG.md`。

### 讀音
- **振假名只用讀音。** 歌詞寫成 `足早(あしばや)`、`溢(こぼ)れ`、`理想(エデン)`、`世界[ほし]` 時，對齊與審核只用括號內的讀音，不再把漢字和讀音都當成要唱的字；和聲／回音括號照舊。沒有振假名的歌，讀音文字完全不變。
- **數字與量詞。** 修正 `ヶ月`、`か所` 等量詞前的數字讀法；單獨的 0 讀作 `ゼロ`。

### 可信度
- **審核者背書不再壓過有效候選。** 同一時間點上已有有效候選時，審核者背書不會把它蓋掉（#131 可信度 37.93% → 41.38%）；其他情況維持原判定。

### English
- Ruby readings: lyrics written as `足早(あしばや)`, `溢(こぼ)れ`, `理想(エデン)` or `世界[ほし]` are now aligned and reviewed on the bracketed reading only, instead of treating both the kanji and the reading as sung text; harmony/echo brackets are unchanged, and songs without ruby get identical reading text.
- Numerals and counters: fixed readings before counters such as `ヶ月` and `か所`; a standalone 0 reads `ゼロ`.
- Trust: a reviewer endorsement no longer overrides a candidate that is already valid at the same time point (#131 trust 37.93% → 41.38%); every other case keeps its previous verdict.
