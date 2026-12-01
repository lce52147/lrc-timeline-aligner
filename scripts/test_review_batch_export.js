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
source = source.replace(hook, '  globalThis.__t = {state, openBatch, runBatch, load, render};\n  load().then(() => { refreshJobs(); watchFiles(); });\n})();');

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
  const elements = new Map(), docListeners = {}, intervals = new Map();
  let intervalId = 0;
  const server = {songs: specs.map((spec, index) => Object.assign({index, report: 'R' + index, exported: false}, spec)), calls: [], inflight: 0, maxInflight: 0, gates: new Map(), loads: 0, serverReadOnly: !!opts.serverReadOnly};
  const doc = {querySelector() { throw Error('no element'); }, getElementById(id) { if (!elements.has(id)) elements.set(id, element(id)); return elements.get(id); }, createElement() { return element(); },
    addEventListener(type, fn) { docListeners[type] = fn; }, visibilityState: 'visible'};
  const live = () => server.songs.filter(song => !song.exported);
  const rowOf = entry => ({entry, current_cs: 100, auto_cs: 100, review: 'REVIEW', lyrics: ['l'], candidates: [{cs: 200, sources: ['ctc'], diagnostic_only: false}], severity_score: 1});
  const context = {console, document: doc, localStorage: {getItem: () => null, setItem() {}, removeItem() {}}, location: {search: '?t=test', hash: '', origin: 'http://test', hostname: opts.hostname || '127.0.0.1', reload() {}}, addEventListener() {},
    URLSearchParams, encodeURIComponent, Map, Set, Number, String, Math, JSON, Object, Error, RegExp, Date, Promise, Array,
    setTimeout() { return 0; }, clearTimeout() {}, setInterval(fn) { const id = ++intervalId; intervals.set(id, fn); return id; }, clearInterval(id) { intervals.delete(id); },
    fetch: async (url, options = {}) => {
      if (url === '/api/songs') { server.loads++; return response(true, 200, live().map(song => ({index: song.index, song: song.name, report: song.report, read_only: !!song.readOnly, has_flac: true, has_stem: false}))); }
      let m = /^\/api\/song\/(\d+)\/export$/.exec(url);
      if (m) {
        const song = server.songs[Number(m[1])], body = JSON.parse(options.body);
        server.calls.push({index: song.index, body});
        if (body.check) return song.check ? response(false, song.check.status, song.check.body) : response(true, 200, {targets: song.targets.map(name => ({name, tag: 'LYRICS', has_lyrics: false, lines: 0})), lrc_lines: 3});
        server.inflight++; server.maxInflight = Math.max(server.maxInflight, server.inflight);
        try {
          if (server.gates.has(song.name)) await server.gates.get(song.name);
          if (song.exportFail) return response(false, song.exportFail.status, song.exportFail.body);
          song.exported = true;
          return response(true, 200, {name: body.audio, tag: 'LYRICS', lines: 3, seconds: 1, archive: {mode: 'move', to: 'D:/checked/' + song.name + '.lrc'}, generation: server.calls.length});
        } finally { server.inflight--; }
      }
      m = /^\/api\/song\/(\d+)$/.exec(url);
      if (m && !options.method) { const song = server.songs[Number(m[1])]; return response(true, 200, {base_sha256: 'x', server_read_only: server.serverReadOnly, has_flac: true, has_stem: false, rows: (song.rows || []).map(rowOf)}); }
      if (url === '/api/jobs') return response(true, 200, {import_enabled: false, jobs: []});
      if (url === '/api/status') return response(true, 200, {export: {active: true, step: 'verify'}});
      if (url.split('?')[0] === '/api/version') return response(true, 200, {generation: 0});
      throw Error('unexpected fetch ' + url);
    }};
  context.globalThis = context;
  vm.runInNewContext(source, context);
  await settle();
  const el = id => doc.getElementById(id);
  const page = {server, t: context.__t, el, docListeners, intervals,
    click: async id => { el(id).listeners.click(); await settle(); },
    exportCalls: () => server.calls.filter(call => !call.body.check),
    railButton: () => el('rail').children.find(child => child.id === 'batch-open')};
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
    const probed = p.server.calls.filter(call => call.body.check).map(call => p.server.songs[call.index].name);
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
    assert.deepEqual(p.exportCalls().map(call => [p.server.songs[call.index].name, call.body.audio, call.body.song_id]), [['ok1', 'ok1.flac', 'R0'], ['ok2', 'ok2.flac', 'R1'], ['fail', 'fail.flac', 'R4'], ['ok3', 'ok3.flac', 'R8']], 'songs go one by one, in rail order, through the per-song endpoint with their audio and song_id');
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
    assert.deepEqual(p.exportCalls().map(call => p.server.songs[call.index].name), ['s1'], 'nothing after the current song');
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
    assert.deepEqual(p.exportCalls().map(call => p.server.songs[call.index].name), ['a', 'b'], 'no export for a song that became dirty');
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
  console.log('review batch export tests: PASS');
})().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
