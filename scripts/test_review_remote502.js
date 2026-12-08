'use strict';
// Remote-load and rollback scenarios for scripts/review_page/index.html: real page script, getElementById-only DOM shim, a fake server.
// Run: node scripts/test_review_remote502.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const page = fs.readFileSync(path.join(__dirname, 'review_page', 'index.html'), 'utf8').replace(/\r\n/g, '\n');
let source = page.split('<script>', 2)[1].split('</script>')[0];
const hook = '  load().then(() => { refreshJobs(); watchFiles(); });\n})();';
assert.ok(source.includes(hook), 'page bootstrap hook moved');
source = source.replace(hook, '  globalThis.__t = {state, load, render, retrySong, openRollback, doRollback, runFind, forgetSongState, fetchDetail, rollback, DETAIL_TRIES, batchPlan};\n  load().then(() => { refreshJobs(); watchFiles(); });\n})();');

function element(id = '') {
  return {id, children: [], dataset: {}, className: '', textContent: '', disabled: false, hidden: false, listeners: {}, value: '',
    addEventListener(type, fn) { this.listeners[type] = () => fn({type, currentTarget: this, target: this, preventDefault() {}, stopPropagation() {}}); },
    appendChild(child) { this.children.push(child); }, querySelectorAll() { return []; }, blur() {}, focus() {}, setAttribute() {},
    set innerHTML(value) { this._html = value; this.children = []; }, get innerHTML() { return this._html || ''; }};
}
const settle = async () => { for (let i = 0; i < 40; i++) await new Promise(resolve => setImmediate(resolve)); };
const response = (ok, status, data) => ({ok, status, statusText: status === 502 ? 'Bad Gateway' : 'x', json: async () => { if (status === 502) throw Error('html body'); return data; }});
const rowOf = entry => ({entry, current_cs: 100, auto_cs: 100, review: 'REVIEW', lyrics: ['l'], candidates: [{cs: 200, sources: ['ctc'], diagnostic_only: false}], severity_score: 1});

// plan(index, attempt) -> undefined (answer normally) | 'network' | status number
async function boot(count, plan = () => undefined) {
  const elements = new Map(), storage = new Map(), timers = [];
  const server = {attempts: new Map(), inflight: 0, maxInflight: 0, calls: [], urls: [], songs: Array.from({length: count}, (_, index) => ({index, name: 's' + index, report: 'R' + index, readOnly: false})), find: [], rollbackFail: null, generation: 0, listFailures: 0};
  const doc = {querySelector() { throw Error('no element'); }, getElementById(id) { if (!elements.has(id)) elements.set(id, element(id)); return elements.get(id); }, createElement() { return element(); },
    addEventListener() {}, visibilityState: 'visible'};
  const context = {console, document: doc, localStorage: {getItem: key => storage.has(key) ? storage.get(key) : null, setItem: (key, value) => { storage.set(key, String(value)); }, removeItem: key => { storage.delete(key); }},
    location: {search: '?t=test', hash: '', origin: 'http://test', hostname: '127.0.0.1', reload() {}}, addEventListener() {},
    URLSearchParams, queueMicrotask, encodeURIComponent, Map, Set, Number, String, Math, JSON, Object, Error, RegExp, Date, Promise, Array, TypeError,
    setTimeout(fn, ms) { if (ms === 3000) timers.push({fn, ms}); else setImmediate(fn); return timers.length; }, clearTimeout() {}, setInterval() { return 1; }, clearInterval() {},
    fetch: async (url, options = {}) => {
      server.urls.push(url);
      if (url === '/api/songs') { if (server.listFailures > 0) { server.listFailures--; throw new TypeError('connection refused'); } return response(true, 200, server.songs.map(song => ({index: song.index, song: song.name, report: song.report, read_only: song.readOnly, has_flac: true, has_stem: false}))); }
      let m = /^\/api\/song\/(\d+)\/rollback$/.exec(url);
      if (m) {
        const body = JSON.parse(options.body);
        server.calls.push({index: Number(m[1]), body});
        if (server.rollbackFail) return response(false, server.rollbackFail.status, server.rollbackFail.body);
        if (body.check) return response(true, 200, {audio: 's.flac', lines: 3, lrc_exists: true, lrc_name: 's.lrc', unchanged: false});
        server.generation = 7;
        return response(true, 200, {audio: 's.flac', lines: 3, unchanged: false, lrc_name: 's.lrc', backup: 's.lrc.pre-rollback-ab12cd34.bak', parked: [], index: Number(m[1]), generation: 7});
      }
      m = /^\/api\/song\/(\d+)$/.exec(url);
      if (m && !options.method) {
        const index = Number(m[1]), attempt = (server.attempts.get(index) || 0) + 1;
        server.attempts.set(index, attempt);
        server.inflight++; server.maxInflight = Math.max(server.maxInflight, server.inflight);
        try {
          await new Promise(resolve => setImmediate(resolve));   // a request is in flight for a moment: that is what the concurrency bound is measured on
          const verdict = plan(index, attempt);
          if (verdict === 'network') throw new TypeError('connection refused');
          if (typeof verdict === 'number') return response(false, verdict, {error: 'x'});
          return response(true, 200, {base_sha256: 'x', server_read_only: false, has_flac: true, has_stem: false, rows: [rowOf(1)]});
        } finally { server.inflight--; }
      }
      if (url.startsWith('/api/find')) return response(true, 200, {songs: server.find, hidden_total: server.find.length});
      if (url === '/api/jobs') return response(true, 200, {import_enabled: false, jobs: []});
      if (url === '/api/status') return response(true, 200, {});
      if (url.split('?')[0] === '/api/version') return response(true, 200, {generation: server.generation});
      if (url === '/api/excluded') return response(true, 200, {excluded_files: []});
      throw Error('unexpected fetch ' + url);
    }};
  context.globalThis = context;
  vm.createContext(context);
  vm.runInContext(source, context);
  await settle();
  return {t: context.__t, server, elements, storage, context, timers};
}

const tabs = h => (h.elements.get('rail').children || []).filter(child => /^song-tab/.test(child.className) && !/group/.test(child.className));
const options = h => h.elements.get('song-picker').children || [];

(async () => {
  // 1. page detail fetches are unbatched, as requested
  {
    const h = await boot(42);
    assert.equal(h.t.state.songs.length, 42);
    assert.ok(h.server.maxInflight > 4, 'all details may load concurrently (saw ' + h.server.maxInflight + ')');
    assert.ok(h.t.state.songs.every(song => !song.detail.load_failed), 'every song loaded');
    console.log('remote502 unbatched detail fetch: PASS (max in flight ' + h.server.maxInflight + ')');
  }
  // 2. a transient 502 / dropped connection is asked again and ends loaded
  {
    const h = await boot(6, (index, attempt) => (index === 2 && attempt <= 2 ? 502 : index === 4 && attempt === 1 ? 'network' : index === 5 && attempt === 1 ? 503 : undefined));
    assert.deepEqual([2, 4, 5].map(i => h.server.attempts.get(i)), [3, 2, 2], 'retried until it answered');
    assert.ok(h.t.state.songs.every(song => !song.detail.load_failed && song.detail.rows.length === 1), 'all songs have their rows');
    console.log('remote502 transient retry: PASS');
  }
  // 3. a song that keeps failing is a 載入失敗, never a ✓ and never batch-exported; retry brings it back
  {
    let failing = true;
    const h = await boot(5, index => (index === 3 && failing ? 502 : undefined));
    assert.equal(h.server.attempts.get(3), h.t.DETAIL_TRIES, 'gave up after exactly ' + h.t.DETAIL_TRIES + ' tries');
    const bad = h.t.state.songs[3];
    assert.equal(bad.detail.load_failed, true);
    const tab = tabs(h).find(child => /s3/.test(child.innerHTML));
    assert.match(tab.innerHTML, /載入失敗/); assert.doesNotMatch(tab.innerHTML, /✓/);
    assert.match(tab.className, /load-failed/);
    const opt = options(h).find(child => /s3/.test(child.textContent));
    assert.match(opt.textContent, /載入失敗/); assert.doesNotMatch(opt.textContent, /✓/);
    const headings = (h.elements.get('rail').children || []).filter(child => child.className === 'rail-sec').map(child => child.textContent);
    assert.ok(headings.includes('載入失敗 1'), 'its own group: ' + headings);
    assert.ok(!(await h.t.batchPlan() || {}).will?.some?.(item => /s3/.test(JSON.stringify(item))), 'a failed song is never offered to the batch export');
    h.t.state.activeSong = 3; h.t.render();
    const retryBox = (h.elements.get('queue').children || []).find(child => /load-failed-box/.test(child.className));
    assert.ok(retryBox, 'the open failed song shows its retry box');
    failing = false;
    await h.t.retrySong(3); await settle();
    assert.equal(h.t.state.songs[3].detail.load_failed, undefined, 'the retry replaced the failed detail');
    assert.equal(h.t.state.songs[3].detail.rows.length, 1);
    assert.ok(!tabs(h).some(child => /載入失敗/.test(child.innerHTML)), 'no failed tab left');
    console.log('remote502 load-failed state and retry: PASS');
  }
  // 3b. a complete detail outage is bounded to one three-attempt cycle and stays manually retryable
  {
    const h = await boot(4, () => 502);
    const timersBefore = h.timers.length;
    assert.equal(h.server.urls.filter(url => /^\/api\/songs$/.test(url)).length, 1, 'the page list is not reloaded in a loop');
    assert.equal(h.server.urls.filter(url => /^\/api\/song\/\d+$/.test(url)).length, 4 * h.t.DETAIL_TRIES, 'only the bounded per-song attempts ran');
    assert.ok(h.t.state.songs.every(song => song.detail.load_failed), 'all failures remain visible for a per-song retry');
    assert.equal(h.timers.slice(timersBefore).filter(timer => timer.ms === 3000).length, 0, 'detail failures do not schedule a full-page retry');
    console.log('remote502 all-details-fail requests bounded: PASS');
  }
  // 3c. a failed song-list request retries after 3 seconds, but a successful list ends the retry chain even if details fail
  {
    const h = await boot(2, () => 502), timersBefore = h.timers.length, detailsBefore = h.server.urls.filter(url => /^\/api\/song\/\d+$/.test(url)).length;
    h.server.listFailures = 1;
    await h.t.load();
    const retry = h.timers.slice(timersBefore).filter(timer => timer.ms === 3000);
    assert.equal(retry.length, 1, 'a failed song-list request schedules one 3-second retry');
    retry[0].fn(); await settle();
    assert.equal(h.server.urls.filter(url => /^\/api\/songs$/.test(url)).length, 3, 'the retry re-fetches the list once');
    assert.equal(h.server.urls.filter(url => /^\/api\/song\/\d+$/.test(url)).length - detailsBefore, 2 * h.t.DETAIL_TRIES, 'details get only their bounded attempts');
    assert.ok(h.t.state.songs.every(song => song.detail.load_failed), 'detail failures remain visible');
    assert.equal(h.timers.filter(timer => timer.ms === 3000).length, 2, 'the successful list does not schedule another full-page retry');
    console.log('remote502 list-down retry and detail-stop: PASS');
  }
  // 4. a 404 is a real answer: not retried
  {
    const h = await boot(3, index => (index === 1 ? 404 : undefined));
    assert.equal(h.server.attempts.get(1), 1);
    assert.equal(h.t.state.songs[1].detail.load_failed, true);
    console.log('remote502 no retry for 4xx: PASS');
  }
  // Re-review marker promotes every line to pending and forces whole-song view, even without risk data.
  {
    const h = await boot(1), t = h.t, song = t.state.songs[0];
    song.detail.review_all_pending = true;
    song.detail.rows = [{...rowOf(1), review:'PASS', risk:null}, {...rowOf(2), review:'PASS', risk:null}, {...rowOf(3), review:'PASS', risk:null}];
    t.state.rows = song.detail.rows.map(row => ({song, row}));
    t.state.showAll = false; t.state.activeSong = song.index; t.render();
    assert.equal(t.state.showAll, true, 're-review opens whole-song view');
    assert.equal(h.elements.get('pos-total').textContent, 3, 'all rows are shown');
    assert.equal(h.elements.get('left-song').textContent, 3, 'all rows count as pending');
    assert.match(tabs(h).find(child => /s0/.test(child.innerHTML)).innerHTML, /剩 3/);
    t.state.done.add('0:1'); t.render();
    assert.equal(h.elements.get('left-song').textContent, 2, 'done marks reduce the pending count');
    console.log('remote502 whole-song re-review state: PASS');
  }
  // 5. rollback: check, confirm, write, the song's done marks, edits and drafts are gone
  {
    const h = await boot(3);
    const t = h.t, song = t.state.songs[1];
    t.state.done.add('1:1'); t.state.edits.set('1:1', {entry: 1, cs: 150, base_cs: 100, source: 'x', nudge_cs: 0});
    h.storage.set('lrc-review-drafts', JSON.stringify({R1: {saved_at: 1, edits: [{entry: 1}]}, R2: {saved_at: 1, edits: [{entry: 1}]}}));
    await t.openRollback({index: 1, song: 's1', report: 'R1'});
    assert.equal(h.elements.get('rollback-box').hidden, false, 'the confirm box opened');
    assert.equal(h.elements.get('rollback-go').disabled, false);
    assert.match(h.elements.get('rollback-info').textContent, /pre-rollback/, 'it says the old LRC is backed up');
    assert.deepEqual(h.server.calls.map(call => call.body.check === true), [true], 'only the check so far');
    await t.doRollback(); await settle();
    assert.equal(h.server.calls.length, 2); assert.equal(h.server.calls[1].body.song_id, 'R1'); assert.equal(h.server.calls[1].body.audio, 's.flac');
    assert.equal(t.state.done.has('1:1'), false, 'done mark cleared'); assert.equal(t.state.edits.has('1:1'), false, 'staged edit cleared');
    const drafts = JSON.parse(h.storage.get('lrc-review-drafts'));
    assert.ok(!('R1' in drafts) && 'R2' in drafts, 'only this song\'s stored draft is dropped');
    assert.equal(h.elements.get('rollback-box').hidden, true);
    assert.equal(t.state.activeSong, 1);
    assert.match(t.state.notice, /已從嵌入歌詞還原/);
    console.log('remote502 rollback flow: PASS');
  }
  // 6. a refused rollback keeps the box open with the server's reason and writes nothing more
  {
    const h = await boot(2);
    h.server.rollbackFail = {status: 422, body: {error: '音檔裡沒有內嵌歌詞', code: 'no_embedded_lyrics'}};
    await h.t.openRollback({index: 0, song: 's0', report: 'R0'});
    assert.equal(h.elements.get('rollback-box').hidden, false);
    assert.equal(h.elements.get('rollback-go').disabled, true, 'nothing to confirm');
    assert.match(h.elements.get('rollback-error').textContent, /沒有內嵌歌詞/);
    console.log('remote502 rollback refusal: PASS');
  }
  // 7. the finder: a hidden song has no 開啟 but can be rolled back; a listed one has both
  {
    const h = await boot(2);
    h.server.find = [{index: 1000000, song: 'hidden one', report: 'H0', hidden: true}, {index: 1, song: 's1', report: 'R1', hidden: false}];
    await h.t.runFind(); await settle();
    const rows = h.elements.get('find-list').children;
    assert.equal(rows.length, 2);
    assert.deepEqual(rows[0].children.map(child => child.className), ['find-rollback'], 'hidden: rollback only');
    assert.deepEqual(rows[1].children.map(child => child.className), ['find-go', 'find-rollback'], 'listed: open and rollback');
    rows[0].children[0].listeners.click(); await settle();
    assert.equal(h.server.calls.at(-1).index, 1000000, 'the hidden song number is what the server gets');
    assert.equal(h.server.calls.at(-1).body.song_id, 'H0');
    console.log('remote502 song finder: PASS');
  }
  console.log('review remote502 page tests: PASS');
})().catch(error => { console.error(error); process.exit(1); });
