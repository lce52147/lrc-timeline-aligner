'use strict';
// Batch export ("全部 ✓ 寫入音檔") scenarios for scripts/review_page/index.html: real page script, getElementById-only DOM shim,
// a fake server that records every export call. Run: node scripts/test_review_batch_export.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const page = fs.readFileSync(path.join(__dirname, 'review_page', 'index.html'), 'utf8').replace(/\r\n/g, '\n');
let source = page.split('<script>', 2)[1].split('</script>')[0];
const hook = '  load().then(() => { refreshJobs(); watchFiles(); });\n})();';
assert.ok(source.includes(hook), 'page bootstrap hook moved');
source = source.replace(hook, '  globalThis.__t = {state, openBatch, runBatch, load, render, openExport, doExport, save, stage, toggleDelete, refreshJobs};\n  load().then(() => { refreshJobs(); watchFiles(); });\n})();');

function element(id = '') {
  return {id, children: [], dataset: {}, className: '', textContent: '', disabled: false, hidden: false, listeners: {}, value: '',
    addEventListener(type, fn) { this.listeners[type] = () => fn({type, currentTarget: this, target: this, preventDefault() {}, stopPropagation() {}}); },
    appendChild(child) { this.children.push(child); }, querySelectorAll() { return []; }, blur() {}, setAttribute() {},
    set innerHTML(value) { this._html = value; this.children = []; }, get innerHTML() { return this._html || ''; }};
}
const settle = async () => { for (let i = 0; i < 16; i++) await new Promise(resolve => setImmediate(resolve)); };
const response = (ok, status, data) => ({ok, status, statusText: 'x', json: async () => data});

// spec: {name, rows?, targets (array of audio names), check?: {status, body}, exportFail?: {status, body}, readOnly?}
async function boot(specs, opts = {}) {
  const elements = new Map(), docListeners = {}, intervals = new Map(), timers = [], storage = new Map();
  let intervalId = 0;
  const server = {songs: specs.map((spec, index) => Object.assign({index, report: 'R' + index, exported: false}, spec)), calls: [], urls: [], inflight: 0, maxInflight: 0, gates: new Map(), checkGates: new Map(), loads: 0, jobs: [], serverReadOnly: !!opts.serverReadOnly, versionFail: false,
    // a rescan on the server: new songs sort in front, every live song gets a new index
    reindex() { this.songs.filter(song => !song.exported).forEach((song, i) => { song.index = i; }); },
    insertFront(count) { for (let k = count; k >= 1; k--) this.songs.unshift({index: 0, report: 'N' + k + '_' + this.songs.length, exported: false, name: 'new' + k, targets: ['new' + k + '.flac'], rows: [1]}); this.reindex(); }};
  const doc = {querySelector() { throw Error('no element'); }, getElementById(id) { if (!elements.has(id)) elements.set(id, element(id)); return elements.get(id); }, createElement() { return element(); },
    addEventListener(type, fn) { docListeners[type] = fn; }, visibilityState: 'visible'};
  const live = () => server.songs.filter(song => !song.exported);
  const byIndex = n => live().find(song => song.index === n);
  const rowOf = entry => ({entry, current_cs: 100, auto_cs: 100, review: 'REVIEW', lyrics: ['l'], candidates: [{cs: 200, sources: ['ctc'], diagnostic_only: false}], severity_score: 1});
  const context = {console, document: doc, localStorage: {getItem: key => storage.has(key) ? storage.get(key) : null, setItem: (key, value) => { storage.set(key, String(value)); }, removeItem: key => { storage.delete(key); }}, location: {search: '?t=test', hash: '', origin: 'http://test', hostname: opts.hostname || '127.0.0.1', reload() {}}, addEventListener() {},
    URLSearchParams, queueMicrotask, encodeURIComponent, Map, Set, Number, String, Math, JSON, Object, Error, RegExp, Date, Promise, Array,
    setTimeout(fn) { timers.push(fn); return 0; }, clearTimeout() {}, setInterval(fn) { const id = ++intervalId; intervals.set(id, fn); return id; }, clearInterval(id) { intervals.delete(id); },
    fetch: async (url, options = {}) => {
      server.urls.push(url);
      if (url === '/api/songs') { server.loads++; return response(true, 200, live().map(song => ({index: song.index, song: song.name, report: song.report, read_only: !!song.readOnly, has_flac: true, has_stem: false}))); }
      let m = /^\/api\/song\/(\d+)\/export$/.exec(url);
      if (m) {
        const song = byIndex(Number(m[1])), body = JSON.parse(options.body);
        const stale = !song || body.song_id !== song.report;   // the server's own guard: the index no longer names that report
        server.calls.push({index: Number(m[1]), name: song ? song.name : null, body, stale});
        if (stale) return response(false, 409, {error: '歌曲清單已變動，這個頁面的資料已過期；請重新載入頁面', song_changed: true});
        if (body.check) {
          if (server.checkGates.has(song.name)) await server.checkGates.get(song.name);
          if (song.onCheck) { const hook = song.onCheck; song.onCheck = null; hook(server); }   // once, after this probe's own answer is decided
          return song.check ? response(false, song.check.status, song.check.body) : response(true, 200, {targets: song.targets.map(name => ({name, tag: 'LYRICS', has_lyrics: false, lines: 0})), lrc_lines: 3});
        }
        server.inflight++; server.maxInflight = Math.max(server.maxInflight, server.inflight);
        try {
          if (server.gates.has(song.name)) await server.gates.get(song.name);
          if (song.exportThrow) throw new TypeError('network down');
          if (song.exportFail) return response(false, song.exportFail.status, song.exportFail.body);
          song.exported = true;
          if (song.onExport) song.onExport(server);
          return response(true, 200, {name: body.audio, tag: 'LYRICS', lines: 3, seconds: 1, marks_removed: song.marks || 0, archive: song.archiveFail ? {error: song.archiveFail} : {mode: 'move', to: 'D:/checked/' + song.name + '.lrc'}, generation: server.calls.length});
        } finally { server.inflight--; }
      }
      m = /^\/api\/song\/(\d+)$/.exec(url);
      if (m && !options.method) {
        const song = byIndex(Number(m[1]));
        if (!song) return response(false, 404, {error: 'gone'});
        return response(true, 200, {base_sha256: 'x', server_read_only: server.serverReadOnly, has_flac: true, has_stem: false, rows: (song.rows || []).map(rowOf).concat(song.okRows ? [Object.assign(rowOf(9), {review: 'OK'})] : [])});
      }
      if (url === '/api/jobs') return response(true, 200, {import_enabled: false, jobs: server.jobs});
      if (url === '/api/status') return response(true, 200, {export: {active: true, step: 'verify'}});
      if (url.split('?')[0] === '/api/version') { if (server.versionFail) throw new TypeError('down'); return response(true, 200, {generation: 0}); }
      throw Error('unexpected fetch ' + url);
    }};
  context.globalThis = context;
  vm.runInNewContext(source, context);
  await settle();
  const el = id => doc.getElementById(id);
  const page = {server, t: context.__t, el, docListeners, intervals, timers, storage,
    tick: async () => { const fn = timers.filter(f => f.name === 'watchFiles').pop(); timers.length = 0; await fn(); await settle(); },
    click: async id => { el(id).listeners.click(); await settle(); },
    exportCalls: () => server.calls.filter(call => !call.body.check && !call.stale),
    staleCalls: () => server.calls.filter(call => call.stale),
    railButton: () => el('rail').children.find(child => child.id === 'batch-open'),
    mobileButton: () => el('batch-open-m')};
  return page;
}

const done = name => ({name, targets: [name + '.flac']});          // no rows: every line confirmed (✓ in the rail)
const base = () => [
  done('ok1'), done('ok2'),
  Object.assign(done('dirty'), {}),
  {name: 'multi', targets: ['multi.flac', 'multi.m4a']},
  Object.assign(done('fail'), {exportFail: {status: 422, body: {error: '驗證失敗，已還原'}}}),
  Object.assign(done('enc'), {check: {status: 409, body: {error: '編碼不確定', code: 'encoding_uncertain', message: '編碼不確定，請先確認文字'}}}),
  Object.assign(done('noaudio'), {check: {status: 403, body: {error: '找不到這首歌的音檔'}}}),
  Object.assign(done('nolrc'), {check: {status: 403, body: {error: 'lrc-missing'}}}),
  done('ok3'),
  {name: 'todo', targets: ['todo.flac'], rows: [1]},                 // a line is still unconfirmed: not ✓
];

(async () => {
  // eligibility: every skip reason, and only ✓ songs are probed
  {
    const p = await boot(base());
    p.t.state.edits.set('2:1', {entry: 1, cs: 150, source: 'manual'});   // the "dirty" song has an unsaved edit
    assert.ok(p.railButton(), 'the rail carries the batch button');
    assert.match(p.railButton().innerHTML, /全部 ✓ 寫入音檔（9）/, 'the button shows how many songs are ✓');
    await p.t.openBatch(); await settle();
    assert.equal(p.el('batch-box').hidden, false, 'the confirm box opens');
    const probed = p.server.calls.filter(call => call.body.check).map(call => call.name);
    assert.deepEqual(probed, ['ok1', 'ok2', 'multi', 'fail', 'enc', 'noaudio', 'nolrc', 'ok3'], 'only ✓ songs without unsaved edits are probed; the one with lines left never is');
    const html = p.el('batch-body').innerHTML;
    assert.match(html, /會匯出 4 首/, 'four songs will be exported');
    assert.match(html, /不會匯出 5 首/, 'five songs will not');
    assert.match(html, /dirty[^<]*<span[^>]*>— 有尚未儲存的改動，請先存檔/, 'unsaved edits: save first');
    assert.match(html, /multi[^<]*<span[^>]*>— 有多個音檔，請單首匯出/, 'several audio targets');
    assert.match(html, /enc[^<]*<span[^>]*>— 編碼不確定，請先確認文字/, 'encoding refusal shows the server sentence, not the generic 403 text');
    assert.match(html, /noaudio[^<]*<span[^>]*>— 找不到這首歌的音檔/, 'missing audio shows the server reason');
    assert.match(html, /nolrc[^<]*<span[^>]*>— 找不到 LRC 檔/, 'missing LRC');
    assert.doesNotMatch(html, /todo/, 'a song with lines left is in neither list');
    assert.equal(p.exportCalls().length, 0, 'opening the box writes nothing');
    assert.equal(p.el('batch-go').disabled, false, 'start is enabled');
    // a read-only song and a read-only server
    const q = await boot([done('a'), Object.assign(done('b'), {readOnly: true, rows: [1]})]);
    await q.t.openBatch(); await settle();
    assert.match(q.el('batch-body').innerHTML, /會匯出 1 首/, 'a read-only song with rows is not ✓ and is not offered');
    const r = await boot([done('a')], {serverReadOnly: true});
    assert.equal(r.railButton(), undefined, 'no button when the server is read-only');
    r.el('batch-box').hidden = true;
    await r.t.openBatch(); await settle();
    assert.equal(r.el('batch-box').hidden, true, 'the shortcut does nothing when the server is read-only');
    const none = await boot([{name: 'todo', targets: ['t.flac'], rows: [1]}]);
    assert.equal(none.railButton(), undefined, 'no ✓ song, no button');
  }

  // phone layout: the button under the song picker is the same button (count, read-only gating, openBatch)
  {
    const p = await boot(base());
    assert.equal(p.mobileButton().hidden, false, 'the phone button is shown when songs are ✓');
    assert.match(p.mobileButton().textContent, /全部 ✓ 寫入音檔（9）/, 'same count as the rail button');
    assert.equal(p.mobileButton().textContent, p.railButton().innerHTML.replace(/<[^>]*>/g, ''), 'same label as the rail button');
    assert.equal(p.mobileButton().disabled, false);
    p.el('batch-box').hidden = true;   // the shim starts every element visible
    await p.click('batch-open-m'); await settle();
    assert.equal(p.el('batch-box').hidden, false, 'tapping it opens the same confirm box');
    assert.match(p.el('batch-body').innerHTML, /會匯出 \d+ 首/, 'with the same plan');
    assert.equal(p.exportCalls().length, 0, 'opening writes nothing');
    const ro = await boot([done('a')], {serverReadOnly: true});
    assert.equal(ro.mobileButton().hidden, true, 'hidden when the server is read-only');
    const none = await boot([{name: 'todo', targets: ['t.flac'], rows: [1]}]);
    assert.equal(none.mobileButton().hidden, true, 'hidden when no song is ✓');
    // disabled while an export runs, like the rail button
    const busy = await boot([done('a')]);
    busy.t.state.exporting = true; busy.t.render();
    assert.equal(busy.mobileButton().disabled, true, 'disabled while exporting');
  }

  // order, one at a time, failure continues, summary, one refresh, nothing else written
  {
    const p = await boot(base());
    p.t.state.edits.set('2:1', {entry: 1, cs: 150, source: 'manual'});
    await p.t.openBatch(); await settle();
    const loadsBefore = p.server.loads;
    let release; p.server.gates.set('ok2', new Promise(resolve => { release = resolve; }));
    await p.click('batch-go');
    assert.equal(p.t.state.exporting, true, 'the existing exporting guard is held during the batch');
    assert.equal(p.el('batch-stop').hidden, false, 'stop is offered while running');
    assert.match(p.el('batch-body').innerHTML, /匯出中 2 \/ 4[\s\S]*ok2/, 'progress shows n/N and the current song');
    await p.t.openBatch(); await p.t.openBatch();
    assert.equal(p.exportCalls().length, 2, 'no second batch starts while one runs');
    for (const fn of p.intervals.values()) await fn();
    await settle();
    assert.match(p.el('batch-body').innerHTML, /驗證/, 'the step of the running export is shown');
    release(); await settle();
    assert.deepEqual(p.exportCalls().map(call => [call.name, call.body.audio, call.body.song_id]), [['ok1', 'ok1.flac', 'R0'], ['ok2', 'ok2.flac', 'R1'], ['fail', 'fail.flac', 'R4'], ['ok3', 'ok3.flac', 'R8']], 'songs go one by one, in rail order, through the per-song endpoint with their audio and song_id');
    assert.equal(p.server.maxInflight, 1, 'never two exports at once');
    assert.equal(p.t.state.exporting, false, 'the guard is released at the end');
    assert.equal(p.intervals.size, 0, 'the step poll stops');
    const html = p.el('batch-body').innerHTML;
    assert.match(html, /成功 3 首、失敗 1 首、略過 5 首/, 'summary counts');
    assert.match(html, /fail[^<]*<span[^>]*>— 驗證失敗，已還原/, 'a failure shows the server error');
    assert.match(html, /dirty/, 'skipped songs stay in the summary');
    assert.equal(p.server.loads, loadsBefore + 1, 'the list is refreshed once after the batch');
    assert.deepEqual(p.t.state.songs.map(song => song.song), ['dirty', 'multi', 'fail', 'enc', 'noaudio', 'nolrc', 'todo'], 'exported songs drop out as after a single export');
    assert.equal(p.el('batch-go').hidden, true, 'start is gone once finished');
    assert.equal(p.el('batch-close').disabled, false, 'close is available again');
    await p.click('batch-close');
    assert.equal(p.el('batch-box').hidden, true);
  }

  // stop: finishes the current song, exports no more, the rest are listed as skipped
  {
    const p = await boot([done('s1'), done('s2'), done('s3')]);
    await p.t.openBatch(); await settle();
    let release; p.server.gates.set('s1', new Promise(resolve => { release = resolve; }));
    await p.click('batch-go');
    await p.click('batch-stop');
    assert.equal(p.el('batch-stop').disabled, true, 'stop is pressed once');
    assert.equal(p.exportCalls().length, 1, 'the current song is still being written');
    release(); await settle();
    assert.deepEqual(p.exportCalls().map(call => call.name), ['s1'], 'nothing after the current song');
    assert.match(p.el('batch-body').innerHTML, /成功 1 首、失敗 0 首、略過 2 首/);
    assert.match(p.el('batch-body').innerHTML, /s2[^<]*<span[^>]*>— 已按停止/);
    assert.equal(p.t.state.exporting, false);
  }

  // an edit staged after the box opened: that song is not exported
  {
    const p = await boot([done('a'), done('b'), done('c')]);
    await p.t.openBatch(); await settle();
    let release; p.server.gates.set('a', new Promise(resolve => { release = resolve; }));
    await p.click('batch-go');
    p.t.state.edits.set('2:1', {entry: 1, cs: 150, source: 'manual'});   // song c edited while a is being written
    release(); await settle();
    assert.deepEqual(p.exportCalls().map(call => call.name), ['a', 'b'], 'no export for a song that became dirty');
    assert.match(p.el('batch-body').innerHTML, /c[^<]*<span[^>]*>— 有尚未儲存的改動，請先存檔/);
  }

  // nothing eligible: start stays disabled; a network failure of the check is a reason, not a crash
  {
    const p = await boot([Object.assign(done('x'), {check: {status: 500, body: {error: 'boom'}}})]);
    await p.t.openBatch(); await settle();
    assert.equal(p.el('batch-go').disabled, true, 'nothing to export, nothing to start');
    assert.match(p.el('batch-body').innerHTML, /x[^<]*<span[^>]*>— boom/);
    // Escape closes the box when idle
    p.docListeners.keydown({key: 'Escape', ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, preventDefault() {}, target: {}});
    assert.equal(p.el('batch-box').hidden, true, 'Escape closes it');
  }

  // shortcut and help table; remote page behaves like a local one
  {
    const p = await boot([done('a')], {hostname: 'pc.test.ts.net'});
    p.el('batch-box').hidden = true;
    p.docListeners.keydown({key: 'E', ctrlKey: true, shiftKey: true, altKey: false, metaKey: false, preventDefault() {}, target: {}});
    await settle();
    assert.equal(p.el('batch-box').hidden, false, 'Ctrl+Shift+E opens it (remote page too)');
    assert.match(page, /<td>Ctrl\+Shift\+E<\/td><td>全部 ✓ 寫入音檔/, 'the help table lists the shortcut');
  }
  // song-level 唯讀 reason, and a stored draft (real localStorage) that is not in state.edits
  {
    const p = await boot([done('a'), Object.assign(done('ro'), {readOnly: true, okRows: 1}), done('drafted'), done('c')]);
    p.storage.set('lrc-review-drafts', JSON.stringify({R2: {saved_at: 1, edits: [{entry: 1, cs: 150}]}}));
    await p.t.openBatch(); await settle();
    const html = p.el('batch-body').innerHTML;
    assert.match(html, /ro[^<]*<span[^>]*>— 這首歌是唯讀/, 'a read-only ✓ song says so');
    assert.match(html, /drafted[^<]*<span[^>]*>— 有尚未儲存的改動，請先存檔/, 'a stored draft counts as unsaved');
    assert.deepEqual(p.server.calls.filter(call => call.body.check).map(call => call.name), ['a', 'c'], 'neither is probed');
    p.storage.set('lrc-review-drafts', JSON.stringify({R2: {saved_at: 1, edits: [{entry: 1, cs: 150}]}, R3: {saved_at: 1, edits: [{entry: 1, cs: 160}]}}));   // a draft written after the box opened
    await p.click('batch-go');
    assert.deepEqual(p.exportCalls().map(call => call.name), ['a'], 'a song that got a stored draft meanwhile is not exported');
    assert.match(p.el('batch-body').innerHTML, /c[^<]*<span[^>]*>— 有尚未儲存的改動，請先存檔/);
  }

  // the list is renumbered mid-batch: the rest still export, each under its current index, with one reload and no 409 storm
  {
    const p = await boot([Object.assign(done('A'), {onExport: server => server.insertFront(2)}), done('B'), done('C'), done('D')]);
    await p.t.openBatch(); await settle();
    const loadsBefore = p.server.loads;
    await p.click('batch-go');
    assert.deepEqual(p.exportCalls().map(call => [call.name, call.index]), [['A', 0], ['B', 2], ['C', 3], ['D', 4]], 'B, C and D go out under the indices they have after the rescan');
    assert.equal(p.staleCalls().length, 1, 'exactly one stale POST (B, once), then the page re-resolved');
    assert.equal(p.server.loads, loadsBefore + 2, 'one reload for the 409, one after the batch; no per-song load storm');
    assert.match(p.el('batch-body').innerHTML, /成功 4 首、失敗 0 首/);
    assert.deepEqual(p.t.state.songs.map(song => song.song), ['new1', 'new2'], 'the rescanned list is what the page shows afterwards');
    assert.equal(p.t.state.exporting, false);
    // a song that left the list meanwhile is skipped with a reason
    const q = await boot([Object.assign(done('A'), {onExport: server => { server.songs[2].exported = true; server.reindex(); }}), done('B'), done('C')]);
    await q.t.openBatch(); await settle();
    await q.click('batch-go');
    assert.deepEqual(q.exportCalls().map(call => call.name), ['A', 'B'], 'C is gone and never posted');
    assert.match(q.el('batch-body').innerHTML, /成功 2 首、失敗 0 首、略過 1 首/);
    assert.match(q.el('batch-body').innerHTML, /C[^<]*<span[^>]*>— 歌曲已不在清單/);
  }

  // a 200 whose archive step failed is not a clean success
  {
    const p = await boot([Object.assign(done('x'), {archiveFail: 'denied', marks: 2}), done('y')]);
    await p.t.openBatch(); await settle();
    await p.click('batch-go');
    const html = p.el('batch-body').innerHTML;
    assert.match(html, /成功 1 首、已寫入但 LRC 沒有歸檔 1 首、失敗 0 首、略過 0 首/, 'counted apart from clean successes');
    assert.match(html, /x <span[^>]*>— 已寫入（3 行；已移除 2 個 \* 標記），LRC 沒有歸檔（denied），仍留在原處/, 'same wording as the single export, with the removed marks');
    assert.match(html, /y <span[^>]*>（3 行）/, 'a clean success carries no archive warning');
  }

  // a network failure for one song, and an exception inside the batch itself: the box always ends in done
  {
    const p = await boot([done('n1'), Object.assign(done('n2'), {exportThrow: true}), done('n3')]);
    await p.t.openBatch(); await settle();
    await p.click('batch-go');
    assert.match(p.el('batch-body').innerHTML, /成功 2 首、失敗 1 首/);
    assert.match(p.el('batch-body').innerHTML, /n2[^<]*<span[^>]*>— network down/);
    assert.equal(p.el('batch-close').disabled, false);
    assert.equal(p.t.state.exporting, false);
    const q = await boot([done('r1'), done('r2'), done('r3')]);
    await q.t.openBatch(); await settle();
    const body = q.el('batch-body');
    Object.defineProperty(body, 'innerHTML', {get: () => body._html || '', set(html) { if (/匯出中 2 \/ 3/.test(html)) throw Error('render boom'); body._html = html; }});
    await q.click('batch-go');
    assert.equal(q.t.state.exporting, false, 'the exporting guard is released');
    assert.match(body.innerHTML, /批次中斷：render boom/, 'the error is in the summary');
    assert.match(body.innerHTML, /成功 1 首、失敗 0 首、略過 2 首/, 'songs that never ran are listed as skipped');
    assert.doesNotMatch(body.innerHTML, /匯出中/, 'never the running text after the batch');
    assert.equal(q.el('batch-go').hidden, true);
    assert.equal(q.el('batch-close').disabled, false, 'close works');
    q.docListeners.keydown({key: 'Escape', ctrlKey: false, shiftKey: false, altKey: false, metaKey: false, preventDefault() {}, target: {}});
    assert.equal(q.el('batch-box').hidden, true, 'Escape works');
  }

  // during a batch: single export and save are refused, a second start does nothing, the live refresh waits
  {
    const p = await boot([done('a'), done('b'), done('c')]);
    await p.t.openBatch(); await settle();
    const loadsBefore = p.server.loads;
    let release; p.server.gates.set('a', new Promise(resolve => { release = resolve; }));
    p.t.runBatch(); p.t.runBatch(); await settle();   // two starts in one tick
    p.t.state.activeSong = 1;
    const urlsBefore = p.server.urls.length;
    await p.t.openExport(); await p.t.doExport();
    p.t.state.dirty = true; await p.t.save();
    assert.equal(p.server.urls.length, urlsBefore, 'a single export and a save send nothing while the batch runs');
    assert.match(p.t.state.notice, /批次匯出中/, 'the save says why');
    p.server.versionFail = true; await p.tick(); p.server.versionFail = false; await p.tick();   // the server came back: a refresh is wanted
    assert.equal(p.server.loads, loadsBefore, 'the live refresh does not run while exporting');
    release(); await settle();
    assert.deepEqual(p.exportCalls().map(call => call.name), ['a', 'b', 'c'], 'each song exactly once');
    assert.equal(p.server.maxInflight, 1);
    assert.equal(p.server.loads, loadsBefore + 1, 'only the batch own refresh so far');
    await p.tick();
    assert.equal(p.server.loads, loadsBefore + 2, 'the deferred refresh runs after the batch');
  }

  // a single export that starts while the box is checking or confirming: start is off, the plan is re-run, the exported song is not offered
  {
    const p = await boot([done('a'), done('b'), done('c')]);
    let releaseCheck; p.server.checkGates.set('b', new Promise(resolve => { releaseCheck = resolve; }));
    const opening = p.t.openBatch(); await settle();
    p.t.state.activeSong = 0;
    await p.t.openExport(); await settle();
    await p.t.doExport(); await settle();
    releaseCheck(); await opening; await settle();
    assert.equal(p.t.state.exporting, false);
    assert.equal(p.el('batch-go').disabled, false, 'start works again after the re-check');
    assert.match(p.el('batch-body').innerHTML, /會匯出 2 首/);
    assert.doesNotMatch(p.el('batch-body').innerHTML, /a <span/, 'the song just exported is not offered');
    await p.click('batch-go');
    assert.deepEqual(p.exportCalls().map(call => call.name), ['a', 'b', 'c'].slice(0, 1).concat(['b', 'c']), 'a once (single), then b and c');
    const q = await boot([done('a'), done('b')]);
    await q.t.openBatch(); await settle();
    let release; q.server.gates.set('a', new Promise(resolve => { release = resolve; }));
    q.t.state.activeSong = 0;
    await q.t.openExport(); await settle();
    const single = q.t.doExport(); await settle();
    assert.equal(q.el('batch-go').disabled, true, 'start is off while the single export runs');
    assert.match(q.el('batch-body').innerHTML, /單首匯出進行中/, 'with a visible note');
    release(); await single; await settle();
    assert.equal(q.el('batch-go').disabled, false, 'the plan was re-run when the single export ended');
    assert.match(q.el('batch-body').innerHTML, /會匯出 1 首/);
    assert.doesNotMatch(q.el('batch-body').innerHTML, /a <span/);
  }
  // a rescan while the box is checking: one load for it (not one per 409), every eligible song is still offered
  {
    const p = await boot([Object.assign(done('A'), {onCheck: server => server.insertFront(2)}), done('B'), done('C'), done('D')]);
    const loadsBefore = p.server.loads;
    await p.t.openBatch(); await settle();
    assert.ok(p.server.loads - loadsBefore <= 1, 'checking starts at most one load, got ' + (p.server.loads - loadsBefore));
    assert.equal(p.server.loads - loadsBefore, 1, 'and it does run once, so the retry sees the new list');
    const html = p.el('batch-body').innerHTML;
    assert.match(html, /會匯出 4 首/, 'A, B, C and D are all offered');
    assert.match(html, /不會匯出 0 首/);
    assert.doesNotMatch(html, /歌曲清單已變動/, 'a rescan is never a reason');
    assert.equal(p.staleCalls().length, 1, 'one stale probe (B), then re-resolved');
    assert.equal(p.t.state.checking, false, 'the checking flag is released');
    await p.click('batch-go');
    assert.deepEqual(p.exportCalls().map(call => call.name), ['A', 'B', 'C', 'D']);
    // outside checking a 409 still queues its own load (the non-batch path)
    const q = await boot([done('A'), done('B')]);
    const before = q.server.loads;
    q.server.insertFront(1);
    q.t.state.activeSong = 1; await q.t.openExport(); await q.t.doExport(); await settle();
    assert.ok(q.server.loads > before, 'a single export hitting 409 reloads the list');
  }

  // the in-flight export guard follows the song, not its index: a renumber during the export moves nothing
  {
    const guard = async single => {
      const p = await boot([Object.assign(done('A'), {rows: [1]}), Object.assign(done('B'), {rows: [1]})]);
      let release; p.server.gates.set('A', new Promise(resolve => { release = resolve; }));
      p.t.state.activeSong = 0;
      let running;
      if (single) { await p.t.openExport(); running = p.t.doExport(); }
      else { p.t.state.rows = p.t.state.rows; await p.t.openBatch(); await settle(); running = null; }
      return {p, release, running};
    };
    const {p, release, running} = await guard(true);
    await settle();
    assert.equal(p.t.state.exporting, true);
    p.server.insertFront(2); await p.t.load();   // A is now index 2, B index 3
    const itemOf = name => p.t.state.rows.find(row => row.song.song === name);
    p.t.stage(itemOf('A'), 150, 'manual', 50);
    assert.equal(p.t.state.edits.size, 0, 'an edit on the exporting song is refused after the renumber');
    assert.match(p.t.state.notice, /匯出中，請等匯出完成再修改/);
    p.t.stage(itemOf('B'), 150, 'manual', 50);
    assert.equal(p.t.state.edits.size, 1, 'the other song stays editable');
    p.t.toggleDelete(itemOf('A'));
    assert.equal(p.t.state.edits.size, 1, 'delete on the exporting song is refused too');
    p.t.toggleDelete(itemOf('B'));
    assert.equal(p.t.state.edits.size, 1, 'delete on the other song is staged (replaces its time edit)');
    release(); await running; await settle();
    assert.equal(p.t.state.exportId, null);
    // a batch: same guard while a song is being written
    const q = await boot([done('A'), Object.assign(done('B'), {rows: [1]})]);
    await q.t.openBatch(); await settle();
    let releaseA; q.server.gates.set('A', new Promise(resolve => { releaseA = resolve; }));
    const batchRun = q.t.runBatch(); await settle();
    assert.equal(q.t.state.exportId, 'R0', 'the batch names the exporting song by report path');
    q.server.insertFront(2); await q.t.load();
    const bItem = q.t.state.rows.find(row => row.song.song === 'B');
    q.t.stage(bItem, 150, 'manual', 50);
    assert.equal(q.t.state.edits.size, 1, 'an unrelated song is editable during the batch');
    releaseA(); await batchRun; await settle();
    assert.equal(q.t.state.exportId, null);
  }

  // a finished alignment job during an export does not reload the list mid-export; it is refreshed right after
  {
    const p = await boot([done('a'), done('b')]);
    let release; p.server.gates.set('a', new Promise(resolve => { release = resolve; }));
    p.t.state.activeSong = 0;
    await p.t.openExport(); const single = p.t.doExport(); await settle();
    const loadsBefore = p.server.loads;
    p.server.jobs = [{id: 'j1', items: [{audio: 'x.flac', status: 'done'}]}];
    await p.t.refreshJobs(); await settle();
    assert.equal(p.server.loads, loadsBefore, 'refreshJobs does not load while exporting');
    release(); await single; await settle();
    const afterExport = p.server.loads;   // the export's own song refresh may read the list; the job's refresh is the next one
    await p.tick();
    assert.equal(p.server.loads, afterExport + 1, 'the deferred refresh runs after the export');
    // and with nothing in flight it loads at once
    p.server.jobs = [{id: 'j1', items: [{audio: 'x.flac', status: 'done'}, {audio: 'y.flac', status: 'done'}]}];
    await p.t.refreshJobs(); await settle();
    assert.equal(p.server.loads, afterExport + 2, 'an idle page loads straight away');
  }
  console.log('review batch export tests: PASS');
})().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
