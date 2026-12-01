'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(id='') { this.id=id; this.value=''; this.checked=false; this.disabled=false; this.innerHTML=''; this.className=''; this.dataset={}; this.listeners=new Map(); this.hidden=false; this.textContent=''; const el=this; this.classList={add(name){ if (!el.className.split(' ').includes(name)) el.className=(el.className+' '+name).trim(); }, contains(name){ return el.className.split(' ').includes(name); }}; }
  addEventListener(type, fn) { if (!this.listeners.has(type)) this.listeners.set(type, []); this.listeners.get(type).push(fn); }
  dispatch(type, event={}) { for (const fn of this.listeners.get(type) || []) fn(Object.assign({type,target:this,currentTarget:this,preventDefault(){},stopPropagation(){}}, event)); }
  appendChild(child) { (this.children ||= []).push(child); }
  setAttribute(name, value) { this[name] = value; }
  getBoundingClientRect() { return {width:600}; }
  setPointerCapture() {}
  releasePointerCapture() {}
  getContext() { return {clearRect(){}, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}}; }
  querySelectorAll() { return []; }
  querySelector() { return null; }
  closest() { return null; }
  blur() {}
  removeAttribute(name) { if (name === 'src') this.src=''; }
}

class AudioMock {
  static instances=[];
  static rejectNext=false;
  constructor(url='') { this.src=url; this.readyState=1; this.currentTime=0; this.paused=true; this.listeners=new Map(); this.playCalls=[]; AudioMock.instances.push(this); }
  addEventListener(type, fn) { if (!this.listeners.has(type)) this.listeners.set(type, []); this.listeners.get(type).push(fn); }
  removeEventListener(type, fn) { this.listeners.set(type, (this.listeners.get(type)||[]).filter(item => item !== fn)); }
  dispatch(type, event={}) { for (const fn of [...(this.listeners.get(type)||[])]) fn(Object.assign({type,target:this}, event)); }
  load() {}
  pause() { this.paused=true; }
  play() { this.playCalls.push(this.currentTime); if (AudioMock.rejectNext) { AudioMock.rejectNext=false; return Promise.reject(new Error('blocked')); } this.paused=false; return Promise.resolve(); }
}

const timers = new Map();
let timerId=0;
function fakeSetTimeout(fn, ms) { const id=++timerId; timers.set(id,{fn,ms}); return id; }
function fakeClearTimeout(id) { timers.delete(id); }
const intervals = new Map();
function fakeSetInterval(fn, ms) { const id=++timerId; intervals.set(id,{fn,ms}); return id; }
function fakeClearInterval(id) { intervals.delete(id); }
function fireTimer(ms) { const hit=[...timers.entries()].find(([,t]) => t.ms===ms); assert.ok(hit, 'expected a timer at '+ms+' ms'); timers.delete(hit[0]); hit[1].fn(); }
function runNextTimer() { const next=[...timers.entries()].filter(([,t]) => ![750,1500,3000,60000].includes(t.ms)).sort((a,b)=>a[1].ms-b[1].ms)[0]; assert.ok(next, 'expected a scheduled playback timer'); timers.delete(next[0]); next[1].fn(); }
async function flush() { for (let i=0;i<8;i++) await Promise.resolve(); await new Promise(resolve => setImmediate(resolve)); }

const ids = new Map(['queue','status','save','server-mode','untrusted','mode'].map(id => [id,new Element(id)]));
const documentMock = {
  getElementById(id) { if (!ids.has(id)) ids.set(id,new Element(id)); return ids.get(id); },
  createElement() { return new Element(); },
  addEventListener(type, fn) { (this.listeners ||= new Map()).set(type, fn); },
};
const row = {
  entry:1, current_cs:100, auto_cs:100, review:'REVIEW', severity_score:1, severity_rank:1,
  lyrics:['line'], candidates:[{cs:200, sources:['ctc-current'], diagnostic_only:false, rejected:false}],
};
const song={index:0,song:'demo',has_flac:true,has_stem:true,read_only:false,detail:{has_flac:true,has_stem:true,base_sha256:'base',rows:[row]}};
let peakCalls = 0;
const jobsState = {import_enabled:true, jobs:[]};
let exportGate = null, exportMode = 'ok';
const jobsPosts = [], inspectPosts = [], decisionPosts = [], exportPosts = [], resolvePosts = [], resetPosts = [];
let pairingInfo = {enabled:true, base_url:'https://pc.test.ts.net:8446', url:'https://pc.test.ts.net:8446/#t=OLDTOKEN', app_link:'chtholly://pair?url=https%3A%2F%2Fpc.test.ts.net%3A8446&t=OLDTOKEN', qr_url_svg:'<svg>url</svg>', qr_app_svg:'<svg>app</svg>'};
const audioFetches = []; let peakMode = 'ok';
let loadCalls = 0, songListCalls = 0, detailCalls = 0;
let listMode = 'ok', detailGate = null;
let shutdownPosts = 0, shutdownBusy = false;
const skew = {ms: 0};
class FakeDate extends Date { static now() { return Date.now.call(Date) + skew.ms; } }
async function fetchMock(url, options={}) {
  if (url === '/api/song/0/export' && exportMode === 'throw' && !JSON.parse(options.body).check) throw new TypeError('Failed to fetch');
  if (url === '/api/song/0/export' && exportMode === 'http500' && !JSON.parse(options.body).check) return {ok:false,status:500,statusText:'Server Error',json:async()=>({error:'驗證失敗，已還原（rolled back）'})};
  if (url === '/api/song/0/export' && exportGate && !JSON.parse(options.body).check) await exportGate;
  // the server answers 415 to any POST that is not declared as JSON
  if (options.method === 'POST' && (options.headers || {})['Content-Type'] !== 'application/json') return {ok:false,status:415,statusText:'Unsupported Media Type',json:async()=>{throw new Error('not json');}};
  if (url === '/api/songs' && listMode === 'down') throw new TypeError('Failed to fetch');
  if (url === '/api/songs') { loadCalls++; songListCalls++; return {ok:true,json:async()=>[song]}; }
  if (url.split('?')[0] === '/api/version') return {ok:true,json:async()=>({generation:0})};
  if (url === '/api/jobs' && !options.method) return {ok:true,json:async()=>jobsState};
  if (url === '/api/jobs') { jobsPosts.push(JSON.parse(options.body)); return {ok:true,json:async()=>({job:'j1',items:1,rejected:[]})}; }
  if (url === '/api/import/inspect') { inspectPosts.push(JSON.parse(options.body)); return {ok:true,json:async()=>({items:[{audio:'D:\\m\\new.flac',name:'new',lyrics:'D:\\m\\new.lyrics.txt',existing_lrc:false},{audio:'D:\\m\\bare.flac',name:'bare',lyrics:null,existing_lrc:true}],skipped:[]})}; }
  if (url === '/api/remote/pairing') return {ok:true,json:async()=>pairingInfo};
  if (url === '/api/remote/reset-token') { resetPosts.push(1); pairingInfo = Object.assign({}, pairingInfo, {url:'https://pc.test.ts.net:8446/#t=NEWTOKEN', qr_url_svg:'<svg>new</svg>'}); return {ok:true,json:async()=>pairingInfo}; }
  if (url === '/api/song/0/flag-resolve') { const sent = JSON.parse(options.body); resolvePosts.push(sent); if (row.phone_flag_ids) row.phone_flag_ids = row.phone_flag_ids.filter(id => id !== sent.flag_id); if (row.phone_flag && !(row.phone_flag_ids || []).length) { delete row.phone_flag; delete row.phone_flag_ids; delete row.phone_flag_count; } if (song.detail.flags) song.detail.flags.unmatched = song.detail.flags.unmatched.filter(flag => flag.flag_id !== sent.flag_id); return {ok:true,json:async()=>({flag_id:sent.flag_id, duplicate:false, generation:0})}; }
  if (url === '/api/song/0/decision') { decisionPosts.push(JSON.parse(options.body)); return {ok:true,json:async()=>({recorded:'x'})}; }
  if (url === '/api/song/0' && detailGate) await detailGate;
  if (url === '/api/song/0') { detailCalls++; return {ok:true,json:async()=>song.detail}; }
  if (url.startsWith('/audio/')) audioFetches.push(url);
  if (url.startsWith('/api/song/0/peaks') && peakMode === 'fail') { peakCalls++; return {ok:false,status:415,statusText:'Unsupported Media Type',json:async()=>({error:'audio cannot be decoded for peaks'})}; }
  if (url.startsWith('/api/song/0/peaks')) { peakCalls++; return {ok:true,json:async()=>({from_cs:0,to_cs:600,bins:120,sample_rate:16000,peaks:Array.from({length:120},()=>[0,0])})}; }
  if (url === '/api/song/0/export') { const body = JSON.parse(options.body); exportPosts.push(body); return body.check ? {ok:true,json:async()=>({targets:[{name:'demo.flac',tag:'LYRICS',has_lyrics:true,lines:7},{name:'demo.m4a',tag:'©lyr',has_lyrics:false,lines:0}],lrc_lines:9})} : {ok:true,json:async()=>({name:body.audio,tag:'LYRICS',lines:9,seconds:1.2,archive:body.audio==='demo.flac'?{mode:'move',to:'D:/checked/demo.lrc'}:{mode:'off'}})}; }
  if (url === '/api/song/0/save') return {ok:true,json:async()=>song.detail};
  if (url === '/api/admin/shutdown') { shutdownPosts++; return shutdownBusy ? {ok:false,status:409,statusText:'Conflict',json:async()=>({error:'目前不能關閉：正在匯出，請等匯出完成'})} : {ok:true,json:async()=>({state:'stopping'})}; }
  throw new Error('unexpected fetch '+url);
}

let source = fs.readFileSync('scripts/review_page/index.html','utf8');
const match = source.match(/<script>\r?\n([\s\S]*?)\r?\n<\/script>/);
assert.ok(match, 'page script missing');
const script = match[1].replace(/  load\(\)\.then\(\(\) => \{ refreshJobs\(\); watchFiles\(\); \}\);\r?\n\}\)\(\);/, '  globalThis.__reviewTest = {state, render, playAround, playAB, stopPlayer, select, stage, save, rowElement, attachPeaks, accept, keep, openImport, inspectImports, clearFlags, openSong, startImport, refreshJobs, renderImport, volume, volumeGain, sliderToDb, dbToSlider, setVolumeDb, toggleMute, setShowAll, load, busy, parseTimeInput, applyTypedTime, nudge, optionsOf};\n  load().then(() => { refreshJobs(); watchFiles(); });\n})();');
const storage = new Map();
const localStorageMock = {getItem(key) { return storage.has(key) ? storage.get(key) : null; }, setItem(key, value) { storage.set(key, String(value)); }, removeItem(key) { storage.delete(key); }};
const context = {Date: FakeDate, AbortController: class { constructor() { this.signal = {}; } abort() {} }, console, document:documentMock, localStorage:localStorageMock, addEventListener(){}, URLSearchParams: class { constructor(){ } get(){return 'token';} }, location:{search:'',hash:'',hostname:'127.0.0.1'}, fetch:fetchMock, Audio:AudioMock, setTimeout:fakeSetTimeout, clearTimeout:fakeClearTimeout, setInterval:fakeSetInterval, clearInterval:fakeClearInterval, alert(){}, Promise, encodeURIComponent, Map, Set, Number, String, Math, JSON, Object, Error, RegExp};
context.globalThis=context;
vm.runInNewContext(script, context, {filename:'review_page/index.html'});

(async () => {
  await flush();
  const test=context.__reviewTest;
  assert.ok(test, 'test hooks did not initialize');
  assert.equal(test.state.autoplay, true, 'autoplay on row change is on by default');
  assert.equal(test.state.batchSkip, true, 'the batch-keep button is on by default');
  test.state.autoplay = false; test.state.batchSkip = false;  // the earlier sections count plays and buttons without them
  const item=test.state.rows[0];
  assert.equal(test.state.player.audio instanceof Map, true, 'player audio cache is a Map');

  test.playAround(item, 100, 'flac'); await flush();
  const flac=AudioMock.instances[0];
  test.playAround(item, 200, 'flac'); await flush();
  assert.equal(AudioMock.instances.length, 1, 'same song/kind reuses one Audio');
  assert.equal(flac.paused, false, 'latest playback remains active');
  test.playAround(item, 300, 'stem'); await flush();
  assert.equal(AudioMock.instances.length, 2, 'flac and stem use separate Audio elements');
  flac.currentTime=99; flac.dispatch('timeupdate');
  assert.equal(test.state.error, '', 'late stale timeupdate has no effect');

  const seqBeforeReject=test.state.player.seq;
  AudioMock.rejectNext=true; test.playAround(item, 400, 'flac'); await flush(); await flush();
  assert.ok(test.state.player.seq > seqBeforeReject, 'play rejection invalidates sequence');
  assert.match(test.state.error, /blocked/, 'play rejection is surfaced');
  test.state.error=''; test.playAround(item, 500, 'stem'); await flush();
  const stem = AudioMock.instances.find(audio => audio.src.includes('/stem'));
  const seqBeforeError = test.state.player.seq; stem.dispatch('error'); await flush();
  assert.ok(test.state.player.seq > seqBeforeError, 'audio error invalidates sequence');
  assert.match(test.state.error, /could not be loaded/, 'audio error is surfaced');

  test.state.error=''; const abStart = (AudioMock.instances.find(audio => audio.src.includes('/flac')) || {playCalls:[]}).playCalls.length; test.playAB(item, {cs:200, diagnostic_only:false}); await flush();
  const abAudio=AudioMock.instances.find(audio => audio.src.includes('/flac'));
  assert.deepEqual(abAudio.playCalls.at(-1), 1, 'A starts at current timestamp');
  runNextTimer(); await flush();
  assert.deepEqual(abAudio.playCalls.at(-1), 2, 'B starts at selected candidate timestamp');
  for (let i=0;i<7;i++) { runNextTimer(); await flush(); }
  assert.equal(test.state.player.ab, null, 'A/B stops after eight segments');
  assert.equal(abAudio.playCalls.length - abStart, 8, 'A/B has eight segments maximum');

  test.playAround(item,100,'flac'); await flush(); const beforeRender=test.state.player.seq; test.render(); assert.ok(test.state.player.seq>beforeRender,'render invalidates playback');
  test.playAround(item,100,'flac'); await flush(); const beforeSelect=test.state.player.seq; test.select(item); assert.ok(test.state.player.seq>beforeSelect,'select invalidates playback');
  const second=Object.assign({}, item, {row:Object.assign({}, item.row, {entry:2, current_cs:300, candidates:[]})}); test.state.rows.push(second); test.render();
  test.playAround(item,100,'flac'); await flush(); const beforeOtherRow=test.state.player.seq; test.select(second); assert.ok(test.state.player.seq>beforeOtherRow,'switching rows invalidates playback');
  test.playAround(item,100,'flac'); await flush(); const beforeMode=test.state.player.seq; ids.get('mode').dispatch('click'); assert.ok(test.state.player.seq>beforeMode,'version switching invalidates playback');
  test.playAround(item,100,'flac'); await flush(); const beforeStage=test.state.player.seq; test.stage(item,120,'manual',0); assert.ok(test.state.player.seq>beforeStage,'stage invalidates playback');
  test.playAround(item,100,'flac'); await flush(); const beforeSave=test.state.player.seq; await test.save(); assert.ok(test.state.player.seq>beforeSave,'save invalidates playback');

  const initialRendered=test.rowElement(item).innerHTML;
  assert.match(initialRendered, /class="ab-play"/, 'row renders A/B control');
  assert.match(initialRendered, /class="ab-play"[^>]*disabled/, 'A/B is disabled without a selected candidate');
  test.state.edits.clear(); test.state.dirty=false;
  test.state.peaks.clear();
  const peaksBefore = peakCalls;
  const canvas = new Element(); test.attachPeaks(item, canvas); await flush();
  assert.equal(peakCalls, peaksBefore + 1, 'first peaks attach fetches the window');
  test.attachPeaks(item, new Element()); await flush();
  assert.equal(peakCalls, peaksBefore + 1, 'same peaks window uses page cache');
  // PEAKS1: a FLAC-only song gets its waveform from the server window endpoint; the page never fetches or decodes audio for it
  test.state.peaks.clear();
  const flacOnly = Object.assign({}, item, {song:Object.assign({}, item.song, {has_stem:false, has_flac:true})});
  const flacPeaksBefore = peakCalls;
  test.attachPeaks(flacOnly, new Element()); await flush();
  assert.equal(peakCalls, flacPeaksBefore + 1, 'a FLAC-only song asks the server for peaks');
  const stemOnly = Object.assign({}, item, {song:Object.assign({}, item.song, {has_stem:true, has_flac:false})});
  test.state.peaks.clear(); test.attachPeaks(stemOnly, new Element()); await flush();
  assert.equal(peakCalls, flacPeaksBefore + 2, 'a stem-only song asks the server for peaks');
  peakMode = 'fail'; test.state.peaks.clear();
  const failCanvas = new Element(); test.attachPeaks(flacOnly, failCanvas); await flush();
  assert.equal(peakCalls, flacPeaksBefore + 3, 'a failed peaks request is not retried through the browser');
  // PEAKS-FIX2: two attaches of the same window while the first is in flight make one request; a failure is not kept, the next attach asks again
  peakMode = 'ok'; test.state.peaks.clear();
  const dedupeBefore = peakCalls;
  test.attachPeaks(flacOnly, new Element()); test.attachPeaks(flacOnly, new Element()); test.attachPeaks(flacOnly, new Element()); await flush();
  assert.equal(peakCalls, dedupeBefore + 1, 'concurrent attaches of one window share one /peaks request');
  assert.equal(test.state.peaksPending.size, 0, 'the pending map is cleared when the request settles');
  peakMode = 'fail'; test.state.peaks.clear();
  test.attachPeaks(flacOnly, new Element()); test.attachPeaks(flacOnly, new Element()); await flush();
  assert.equal(peakCalls, dedupeBefore + 2, 'a failing window is also requested once for concurrent attaches');
  assert.equal(test.state.peaksPending.size, 0, 'a failure leaves nothing pending');
  peakMode = 'ok';
  test.attachPeaks(flacOnly, new Element()); await flush();
  assert.equal(peakCalls, dedupeBefore + 3, 'after a failure the next attach asks the server again');
  peakMode = 'ok'; test.state.peaks.clear();
  const noAudio = Object.assign({}, item, {song:Object.assign({}, item.song, {has_stem:false, has_flac:false})});
  const noAudioBefore = peakCalls; test.attachPeaks(noAudio, new Element()); await flush();
  assert.equal(peakCalls, noAudioBefore, 'a song without audio does not call the server');
  assert.deepEqual(audioFetches, [], 'the waveform never fetches /audio/ (no whole-file download, local or remote)');
  assert.equal(test.state.decoded, undefined, 'no browser-side decode cache exists any more');
  assert.doesNotMatch(source, /decodeAudioData/, 'the page has no whole-file decode path');
  failCanvas.dispatch('pointerdown',{button:0,clientX:100,pointerId:1}); failCanvas.dispatch('pointerup',{clientX:100,pointerId:1});  // controls still work after a failure
  test.state.edits.clear();
  canvas.dispatch('pointerdown',{button:0,clientX:100,pointerId:1});
  canvas.dispatch('pointermove',{clientX:400,pointerId:1});
  assert.equal(test.state.edits.size, 0, 'drag preview does not stage before pointerup');
  canvas.dispatch('pointerup',{clientX:200,pointerId:1});
  const dragEdit = [...test.state.edits.values()][0];
  assert.equal(dragEdit.cs, 200, 'drag maps pixels to centiseconds');
  assert.equal(dragEdit.source, 'drag', 'drag commits through stage');
  assert.ok(test.state.player.active, 'pointerup auto-previews the dropped timestamp');

  const rendered=test.rowElement(item).innerHTML;
  assert.match(rendered, /class="ab-play"/, 'row renders A/B control after drag');
  const romajiHtml = row => test.rowElement({...item, row:{...item.row, ...row}}).innerHTML;
  const withRomaji = romajiHtml({lyrics:['original','translation'], lyric:'original translation', romaji:'o ri ji na ru', reason_text:'note text'});
  assert.ok(withRomaji.indexOf('original') < withRomaji.indexOf('translation') && withRomaji.indexOf('translation') < withRomaji.indexOf('class="romaji-text">o ri ji na ru</span> <span class="romaji-auto"') && withRomaji.indexOf('class="romaji"') < withRomaji.indexOf('note text'), 'order is original, translation, romaji, note');
  assert.match(withRomaji, /data-source="auto"[^>]*>自動</, 'BJ: an analyzer romaji is labelled 自動');
  assert.match(romajiHtml({romaji:'shibuku', romaji_source:'dict'}), /data-source="dict"[^>]*>字典</, 'BJ: a dictionary romaji is labelled 字典');
  assert.match(romajiHtml({romaji:'toki', romaji_source:'furigana'}), /data-source="furigana"[^>]*>歌詞</, 'BO: a romaji read from the source furigana is labelled 歌詞');
  assert.match(romajiHtml({romaji:'toki', romaji_source:'furigana', romaji_asr:{heard:'ジカン', suggest:'jikan'}}), /class="romaji-asr"[^>]*>讀音可能不同</, 'BO: an ASR-flagged reading shows the badge');
  assert.doesNotMatch(romajiHtml({romaji:'toki', romaji_source:'manual', romaji_asr:{heard:'ジカン', suggest:'jikan'}}), /romaji-asr/, 'BO: a hand-typed romaji shows no badge');
  assert.match(romajiHtml({romaji:'shibuku', romaji_source:'manual'}), /data-source="manual"[^>]*>手動</, 'BJ: a hand-typed romaji is labelled 手動');
  test.state.romajiEdit = {song:item.song.index, entry:item.row.entry, text:'abc', surface:'', reading:'', message:''};
  const editing = romajiHtml({romaji:'abc'});
  assert.ok(/class="romaji-input" value="abc"/.test(editing) && /儲存此句/.test(editing) && /套用到所有歌/.test(editing), 'BJ: the romaji line becomes an input with save and apply-to-all');
  test.state.romajiEdit = null;
  assert.ok(!/class="romaji"/.test(romajiHtml({romaji:undefined})), 'no romaji element when the row has none');
  assert.ok(!/class="romaji"/.test(romajiHtml({romaji:''})), 'an empty romaji leaves no gap');
  assert.match(withRomaji, /class="romaji-auto"[^>]*>自動</, 'machine-generated hint is shown');
  assert.match(romajiHtml({romaji:'<b>x</b>'}), /class="romaji-text">&lt;b&gt;x&lt;\/b&gt;<\/span> <span class="romaji-auto"/, 'romaji is escaped');
  test.accept(item); await flush();
  assert.deepEqual(decisionPosts.at(-1), {song_id:'demo', entry:item.row.entry, decision:'change', cs:200, source:'drag'}, 'accepting a staged edit logs a change');
  test.keep(item); await flush();
  assert.deepEqual(decisionPosts.at(-1), {song_id:'demo', entry:item.row.entry, decision:'keep', cs:item.row.current_cs, source:'keep'}, 'keep logs a keep');
  test.state.edits.set(String(item.song.index) + ':' + item.row.entry, dragEdit); test.state.selected = 0;
  assert.ok(!/class="ab-play"[^>]*disabled/.test(rendered), 'A/B enables after selecting a candidate');

  // TQ1: candidate buttons are always shown in key order 1, 2, 3 (keep last) whatever the times are.
  {
    const keyOrder = html => [...html.matchAll(/<span class="k">(\d)<\/span>/g)].map(m => m[1]).join('');
    const mkRow = (cands) => ({...item.row, current_cs:300, candidates:cands.map(cs => ({cs, sources:['ctc-current'], diagnostic_only:false, rejected:false, score:1}))});
    const both = mkRow([100, 500]);
    assert.equal(JSON.stringify(test.optionsOf(both).map(o => o.kind + ':' + o.label)), JSON.stringify(['earlier:A', 'later:B', 'keep:維持']), 'TQ1: earlier, later, then keep');
    assert.equal(keyOrder(test.rowElement({...item, row:both}).innerHTML), '123', 'TQ1: rendered key order is 1 2 3');
    assert.equal(keyOrder(test.rowElement({...item, row:mkRow([500])}).innerHTML), '13', 'TQ1: one alternative shows 1 then 3');
    assert.equal(keyOrder(test.rowElement({...item, row:mkRow([100, 200])}).innerHTML), '123', 'TQ1: two earlier candidates still 1 2 3');
    assert.equal(JSON.stringify(test.optionsOf(mkRow([100, 200])).map(o => o.cs)), '[100,200,300]', 'TQ1: A/B stay in time order, keep last');
    // server-built row.options arrive sorted by time (keep in the middle); the page still shows 1 2 3
    const serverRow = {...both, options:[{cs:100, kind:'earlier', label:'A', delta_s:-2, support:1, sources:['x']}, {cs:300, kind:'keep', label:'維持', delta_s:0, support:0, sources:['current']}, {cs:500, kind:'later', label:'B', delta_s:2, support:1, sources:['x']}]};
    assert.equal(keyOrder(test.rowElement({...item, row:serverRow}).innerHTML), '123', 'TQ1: server-sorted options render 1 2 3');
    assert.equal(JSON.stringify(test.optionsOf(serverRow).map(o => o.label)), JSON.stringify(['A', 'B', '維持']), 'TQ1: server options reordered, keep last');
    // key mapping: 1 -> A, 2 -> B, 3 -> keep (unchanged)
    const opts = test.optionsOf(both);
    const byKey = k => k === '3' ? opts.find(o => o.kind === 'keep') : opts.filter(o => o.kind !== 'keep')[Number(k) - 1];
    assert.equal(byKey('1').label, 'A'); assert.equal(byKey('2').label, 'B'); assert.equal(byKey('3').kind, 'keep');
  }

  // ---- BP: typed timestamps ----
  {
    const P = test.parseTimeInput, same = (x, y, m) => assert.equal(JSON.stringify(x), JSON.stringify(y), m);
    same(P('01:23.45'), {abs:8345}); same(P('1:23.4'), {abs:8340}); same(P('83.45'), {abs:8345}); same(P(' 5 '), {abs:500});
    same(P('+0.1'), {rel:10}); same(P('-0.05'), {rel:-5}); same(P('+ 2'), {rel:200});
    for (const bad of ['', 'abc', '1:99', '1:2:3', '+', '--1', '1.2.3', '1:', ':30', '9999999']) assert.equal(P(bad), null, 'BP: rejects ' + JSON.stringify(bad));
    test.state.edits.clear(); test.state.dirty = false; test.setShowAll(true); test.state.done.clear(); const item = test.state.rows[0]; test.select(item);
    const other = Object.assign({}, item, {row:Object.assign({}, item.row, {entry:7, current_cs:100})}); test.state.rows.push(other);
    const keyOf = it => String(it.song.index) + ':' + it.row.entry;
    // the typed result equals the nudge result
    test.nudge(other, 10); const nudged = test.state.edits.get(keyOf(other)); test.state.edits.clear();
    same(test.applyTypedTime(other, '+0.1'), {ok:true});
    same(test.state.edits.get(keyOf(other)), nudged, 'BP: +0.1 stages exactly what a nudge stages');
    test.state.edits.clear();
    same(test.applyTypedTime(other, '00:01.10'), {ok:true});
    same(test.state.edits.get(keyOf(other)), nudged, 'BP: absolute 1.10 from 1.00 stages exactly what a nudge stages (line_key included)');
    assert.equal(test.state.dirty, true, 'BP: a typed time marks the draft dirty');
    assert.ok(test.state.player.active, 'BP: playback jumps to the typed time like after a nudge');
    test.applyTypedTime(other, '-0.05'); assert.equal(test.state.edits.get(keyOf(other)).cs, 105); assert.equal(test.state.edits.get(keyOf(other)).nudge_cs, 5);
    // invalid input stages nothing
    const before = JSON.stringify([...test.state.edits]);
    const bad = test.applyTypedTime(other, '12:99'); assert.equal(bad.ok, false); assert.match(bad.hint, /時間格式/);
    assert.equal(JSON.stringify([...test.state.edits]), before, 'BP: invalid input stages nothing');
    // the floor is the same as a nudge's
    test.state.edits.clear(); test.applyTypedTime(other, '-5'); assert.equal(test.state.edits.get(keyOf(other)).cs, 0, 'BP: never below the floor');
    test.state.edits.clear();
    // the selected row renders an input, the others the plain time; shortcuts stay silent while typing
    const selectedHtml = test.rowElement(item).innerHTML, otherHtml = test.rowElement(other).innerHTML;
    assert.match(selectedHtml, /<input type="text" class="time-input[^"]*"[^>]*value="00:01\.00"/, 'BP: the selected row shows the time in an input, mm:ss.xx');
    assert.ok(!/class="time-input/.test(otherHtml), 'BP: an unselected row keeps the plain time');
    const keydown = documentMock.listeners.get('keydown');
    for (const key of ['ArrowRight', ']', 'k', 'u', 'Enter', ' ']) keydown({key, code:key === ' ' ? 'Space' : key, target:{type:'text', closest: sel => /input/.test(sel) ? {} : null}, preventDefault(){}});
    assert.equal(test.state.edits.size, 0, 'BP: global shortcuts do not fire while the time field is focused');
    keydown({key:'ArrowRight', target:{closest: () => null}, preventDefault(){}});
    assert.equal(test.state.edits.size, 1, 'BP: the same key nudges when not typing');
    // the field's own handlers: Enter applies, Esc cancels, blur applies, invalid is marked and stages nothing
    test.state.edits.clear();
    {
      const fake = {value:'', closest: () => box, listeners:{}, addEventListener(t, fn) { this.listeners[t] = fn; }, blurred:0, blur() { this.blurred++; }};
      const box = {className:'nudge'}, note = {textContent:''};
      const realCreate = documentMock.createElement;
      documentMock.createElement = () => { const el = new Element(); el.querySelector = sel => sel === '.time-input' ? fake : sel === '.time-hint' ? note : null; return el; };
      const fire = (type, ev = {}) => fake.listeners[type](Object.assign({type, preventDefault(){}, stopPropagation(){}}, ev));
      const run = (text, type, ev) => { fake.listeners = {}; fake.blurred = 0; test.rowElement(item); fake.value = text; fire(type, ev); };
      run('zzz', 'keydown', {key:'Enter'});
      assert.equal(box.className, 'nudge bad', 'BP: invalid input is outlined'); assert.match(note.textContent, /時間格式/); assert.equal(test.state.edits.size, 0);
      fire('input'); assert.equal(box.className, 'nudge', 'BP: typing clears the red outline');
      run('+0.2', 'keydown', {key:'Enter'}); assert.equal(test.state.edits.get(keyOf(item)).cs, 120, 'BP: Enter applies'); assert.equal(fake.blurred, 1);
      test.state.edits.clear();
      run('+0.2', 'keydown', {key:'Escape'}); assert.equal(test.state.edits.size, 0, 'BP: Esc cancels'); assert.equal(fake.value, '00:01.00'); fire('blur'); assert.equal(test.state.edits.size, 0, 'BP: blur after Esc stays cancelled');
      run('00:01.50', 'blur'); assert.equal(test.state.edits.get(keyOf(item)).cs, 150, 'BP: blur applies a valid time');
      test.state.edits.clear();
      run('00:01.00', 'blur'); assert.equal(test.state.edits.size, 0, 'BP: an unchanged value stages nothing');
      let stopped = false; run('1', 'keydown', {key:'x', stopPropagation() { stopped = true; }}); assert.ok(stopped, 'BP: keys typed in the field do not reach the page');
      documentMock.createElement = realCreate; test.state.edits.clear();
    }
    test.state.edits.clear(); test.state.dirty = false; test.state.rows.pop(); test.render();
  }

  // ---- import panel ----
  const rail = documentMock.getElementById('rail');
  test.state.importEnabled = false; rail.children = []; test.render();
  assert.ok(!(documentMock.getElementById('rail').children || []).some(child => child.className === 'add-song'), 'rail hides 新增歌曲 before /api/jobs answers');
  rail.children = []; documentMock.getElementById('import').hidden = true;
  await test.refreshJobs(); await flush();
  assert.equal(test.state.importEnabled, true, 'import enabled from /api/jobs');
  assert.ok((documentMock.getElementById('rail').children || []).some(child => child.className === 'add-song'), 'rail shows 新增歌曲');
  test.openImport();
  assert.equal(documentMock.getElementById('import').hidden, false, 'panel opens');
  documentMock.getElementById('import-paths').value = 'D:\\m\\new.flac\nD:\\m\\bare.flac';
  await test.inspectImports(); await flush();
  assert.equal(inspectPosts[0].paths.length, 2, 'inspect posts both paths');
  assert.equal(test.state.imports.length, 2, 'two inspected items');
  const rows = documentMock.getElementById('import-list').children || [];
  assert.match(rows[0].className, /ok/, 'song with lyrics is ready');
  assert.match(rows[1].className, /bad/, 'song without lyrics is flagged');
  assert.match(rows[1].innerHTML, /缺歌詞/, 'missing lyrics is spelled out');
  assert.equal(documentMock.getElementById('import-start').disabled, false, 'start enabled when one song is ready');
  await test.startImport(); await flush();
  assert.deepEqual(jobsPosts[0], {items:[{audio:'D:\\m\\new.flac', overwrite:false}]}, 'only ready songs are queued');
  assert.equal(test.state.imports.length, 1, 'queued song leaves the inspect list');
  jobsState.jobs = [{id:'j1', items:[{audio:'D:\\m\\new.flac', name:'new', status:'running', stage:'LRC tools: generating same-folder .lrc'}]}];
  await test.refreshJobs(); await flush();
  let queueRows = documentMock.getElementById('import-queue').children || [];
  assert.ok(queueRows.some(row => /對齊中/.test(row.innerHTML) && /LRC tools/.test(row.innerHTML)), 'running item shows its stage');
  const loadsBefore = loadCalls;
  jobsState.jobs[0].items[0].status = 'done'; jobsState.jobs[0].items[0].stage = '完成';
  await test.refreshJobs(); await flush();
  assert.equal(loadCalls, loadsBefore + 1, 'a finished song reloads the song list');
  queueRows = documentMock.getElementById('import-queue').children || [];
  assert.ok(queueRows.some(row => /完成 1 首/.test(row.innerHTML)), 'summary appears when the job is finished');
  await test.refreshJobs(); await flush();
  assert.equal(loadCalls, loadsBefore + 1, 'an already-seen finished song does not reload again');
  jobsState.jobs = [{id:'old', items:[{audio:'D:\\m\\old.flac', name:'old', status:'done'}]}, ...jobsState.jobs];
  documentMock.getElementById('import-queue').children = [];
  await test.refreshJobs(); await flush();
  queueRows = documentMock.getElementById('import-queue').children || [];
  assert.ok(!queueRows.some(row => /old/.test(row.innerHTML || '')), 'older finished jobs are not listed');
  assert.equal(queueRows.filter(row => row.className === 'summary').length, 1, 'one 開始審核 for the newest job');
  documentMock.listeners.get('keydown')({key:'Escape', target:{}, preventDefault(){}});
  assert.equal(documentMock.getElementById('import').hidden, true, 'Escape closes the panel');
  console.log('review page import tests: PASS');
  console.log('review page playback tests: PASS');

  // ---- volume slider in dB (0 to -100 dB, like foobar2000) ----
  const volText = () => documentMock.getElementById('vol-text').textContent;
  assert.equal(test.volume.db, 0, 'volume starts at 0 dB');
  assert.equal(test.volumeGain(), 1, '0 dB is full gain');
  const volNum = () => documentMock.getElementById('vol-num').value;
  assert.equal(volNum(), '0.0', 'the number box shows 0.0'); assert.equal(volText(), 'dB', 'the unit label follows it');
  assert.equal(documentMock.getElementById('vol').value, '1000', 'slider starts at the top');
  assert.equal(test.sliderToDb(0), -100, 'slider bottom is -100 dB');
  assert.equal(test.sliderToDb(500), -25, 'the curve gives the quiet end less travel');
  for (const pos of [0, 137, 500, 862, 1000]) assert.equal(test.dbToSlider(test.sliderToDb(pos)), pos, 'slider position round-trips through dB: ' + pos);
  test.setVolumeDb(-20);
  assert.ok(Math.abs(test.volumeGain() - 0.1) < 1e-9, '-20 dB is gain 0.1');
  assert.equal(volNum(), '-20.0', 'the number box shows the signed dB value');
  assert.ok(AudioMock.instances.length > 0 && AudioMock.instances.every(audio => Math.abs(audio.volume - 0.1) < 1e-9), 'every cached Audio element takes the new gain');
  const before = AudioMock.instances.length;
  test.playAround(item, 100, 'flac'); await flush();
  test.state.player.audio.clear(); test.playAround(item, 100, 'stem'); await flush();
  assert.ok(AudioMock.instances.length > before, 'a fresh Audio element was created');
  assert.ok(Math.abs(AudioMock.instances.at(-1).volume - 0.1) < 1e-9, 'a fresh Audio element starts at the chosen gain');
  assert.deepEqual(JSON.parse(storage.get('lrc-review-volume')), {db:-20, muted:false}, 'the level is remembered in the browser');
  test.setVolumeDb(-123.46);
  assert.equal(test.volume.db, -100, 'dB is clamped at -100');
  assert.equal(volText(), '−∞ dB', '-100 dB reads as silence');
  assert.equal(test.volumeGain(), 0, '-100 dB is gain 0');
  assert.equal(documentMock.getElementById('vol-mute').textContent, '🔇', 'the mute button shows silence at -100 dB');
  test.setVolumeDb(7);
  assert.equal(test.volume.db, 0, 'dB is clamped at 0');
  test.setVolumeDb(-12.34);
  assert.equal(test.volume.db, -12.3, 'dB is kept to one decimal');
  documentMock.getElementById('vol').value = '500'; ids.get('vol').dispatch('input');
  assert.equal(test.volume.db, -25, 'dragging the slider sets dB through the curve');
  ids.get('vol-box').dispatch('wheel', {deltaY:-1});
  assert.equal(test.volume.db, -24, 'wheel up steps 1 dB louder');
  ids.get('vol-box').dispatch('wheel', {deltaY:1}); ids.get('vol-box').dispatch('wheel', {deltaY:1});
  assert.equal(test.volume.db, -26, 'wheel down steps 1 dB quieter');
  documentMock.listeners.get('keydown')({key:'m', target:{}, preventDefault(){}});
  assert.equal(test.volume.muted, true, 'M mutes');
  assert.equal(test.volumeGain(), 0, 'mute is gain 0');
  assert.equal(volText(), '靜音', 'readout says muted');
  assert.equal(documentMock.getElementById('vol-mute').title, '取消靜音', 'mute button offers to unmute');
  assert.equal(AudioMock.instances.at(-1).volume, 0, 'muting silences the cached Audio elements');
  assert.deepEqual(JSON.parse(storage.get('lrc-review-volume')), {db:-26, muted:true}, 'mute is remembered with the level');
  ids.get('vol-mute').dispatch('click');
  assert.equal(test.volume.muted, false, 'the button unmutes');
  assert.equal(test.volume.db, -26, 'unmuting restores the previous level');
  assert.equal(documentMock.getElementById('vol-mute').textContent, '🔊', 'the button shows sound again');
  test.toggleMute(); test.setVolumeDb(-10);
  assert.equal(test.volume.muted, false, 'setting a level unmutes');
  // the number box next to the slider: two-way, clamped, committed on change / Enter (never per keystroke), invalid reverts
  {
    const box = ids.get('vol-num'), slider = ids.get('vol');
    test.setVolumeDb(-10); assert.equal(box.value, '-10.0', 'the slider/wheel/mute path updates the box');
    slider.value = '500'; slider.dispatch('input'); assert.equal(box.value, '-25.0', 'dragging the slider updates the box');
    box.value = '-3'; box.dispatch('input');
    assert.equal(test.volume.db, -25, 'typing alone changes nothing (no per-keystroke commit)');
    box.dispatch('change'); assert.equal(test.volume.db, -3, 'blur / change commits'); assert.equal(box.value, '-3.0'); assert.equal(slider.value, String(test.dbToSlider(-3)), 'the slider follows the box');
    assert.ok(Math.abs(test.volumeGain() - Math.pow(10, -3 / 20)) < 1e-9); assert.deepEqual(JSON.parse(storage.get('lrc-review-volume')), {db:-3, muted:false});
    box.value = '−12,34 dB'; box.dispatch('keydown', {key:'Enter'}); assert.equal(test.volume.db, -12.3, 'Enter commits; unicode minus, comma decimal and a dB suffix are read; one decimal kept'); assert.equal(box.value, '-12.3');
    box.value = '8'; box.dispatch('change'); assert.equal(test.volume.db, -8, 'an unsigned number is an attenuation (the decimal keypad has no minus)');
    box.value = '+5'; box.dispatch('change'); assert.equal(test.volume.db, 0, 'a gain clamps at 0 dB'); assert.equal(box.value, '0.0');
    box.value = '-250'; box.dispatch('change'); assert.equal(test.volume.db, -100, 'clamped at -100 dB'); assert.equal(box.value, '-100.0'); assert.equal(volText(), '−∞ dB');
    test.setVolumeDb(-7.5);
    for (const bad of ['', 'abc', '-', '--5', '1e3', '12 34', '-4x', '∞']) { box.value = bad; box.dispatch('change'); assert.equal(test.volume.db, -7.5, 'invalid input keeps the level: ' + JSON.stringify(bad)); assert.equal(box.value, '-7.5', 'and puts the number back: ' + JSON.stringify(bad)); }
    box.value = '-1'; box.dispatch('keydown', {key:'Escape'}); assert.equal(test.volume.db, -7.5, 'Escape abandons the edit'); assert.equal(box.value, '-7.5');
    test.toggleMute(); assert.equal(box.value, '-7.5', 'muting keeps the number'); assert.equal(volText(), '靜音'); box.value = '-9'; box.dispatch('change'); assert.equal(test.volume.muted, false, 'a typed level unmutes, like the slider');
    const html = fs.readFileSync('scripts/review_page/index.html', 'utf8');
    assert.match(html, /@media \(max-width:760px\)\{\.layout[^\n]*\.vol\{flex-wrap:wrap\}\.vol button,\.vol \.vol-num\{min-height:44px\}\.vol button\{min-width:44px\}/, 'phone layout: the box and mute button are at least 44px tall and the mute button 44px wide');
    assert.match(html, /\.vol \.vol-num\{width:76px;font-size:16px\}/, '16px keeps iOS from zooming; the box is narrow enough for 390px');
    assert.match(html, /<input id="vol-num"[^>]*inputmode="decimal"/);
  }
  console.log('review page volume tests: PASS');

  // ---- song rail: pending songs first, confirmed songs folded ----
  const keyForTest = it => String(it.song.index) + ':' + String(it.row.entry);
  const railChildren = () => documentMock.getElementById('rail').children || [];
  const tabs = () => railChildren().filter(child => /^song-tab( active)?( todo| done)( skip-only)?$/.test(child.className));
  const finished = {index:1, song:'finished', has_flac:true, has_stem:true, read_only:false, detail:{has_flac:true, has_stem:true, base_sha256:'b', rows:[]}};
  test.state.songs.push(finished);
  test.state.done.clear(); test.state.edits.clear(); test.state.dirty = false;
  documentMock.getElementById('rail').children = []; test.render();
  assert.deepEqual(railChildren().filter(c => c.className === 'rail-sec').map(c => c.textContent), ['待確認 1'], 'the pending heading counts songs with lines left');
  const confirmedToggle = () => railChildren().find(c => c.className === 'song-tab group rail-sec');
  assert.match(confirmedToggle().innerHTML, /▾ 已確認 1/, 'finished songs sit under an open 已確認 group');
  assert.deepEqual(tabs().map(c => c.className.replace(' active', '')), ['song-tab todo', 'song-tab done'], 'pending song is listed before the finished one');
  assert.match(tabs()[1].innerHTML, /✓/, 'a finished song shows a check instead of a count');
  confirmedToggle().dispatch('click');
  documentMock.getElementById('rail').children = []; test.render();
  assert.equal(test.state.showDone, false, 'clicking the group folds it');
  assert.match(confirmedToggle().innerHTML, /▸ 已確認 1/, 'the folded group shows its count');
  assert.deepEqual(tabs().map(c => c.className.replace(' active', '')), ['song-tab todo'], 'folded finished songs are not listed');
  test.state.activeSong = 1; documentMock.getElementById('rail').children = []; test.render();
  assert.ok(tabs().some(c => c.className === 'song-tab active done'), 'the active song stays visible even when its group is folded');
  // A song whose only open REVIEW lines are skippable is marked 免審 and queued after the songs that need a listen.
  const skipSong = {index:2, song:'skipsong', has_flac:true, has_stem:true, read_only:false, detail:{has_flac:true, has_stem:true, base_sha256:'c', rows:[]}};
  const skipRow = Object.assign({}, item, {song:skipSong, row:Object.assign({}, item.row, {entry:9, review:'REVIEW', risk:'low', candidates:[]})});
  test.state.songs.push(skipSong); test.state.rows.push(skipRow); test.state.showDone = true;
  documentMock.getElementById('rail').children = []; test.render();
  assert.deepEqual(tabs().map(c => c.className), ['song-tab todo', 'song-tab todo skip-only', 'song-tab active done'], '免審 song follows the songs with lines left and precedes the confirmed ones');
  assert.match(tabs()[1].innerHTML, /免審/, 'the skip-only song says 免審');
  assert.deepEqual(railChildren().filter(c => c.className === 'rail-sec').map(c => c.textContent), ['待確認 2'], '免審 songs sit inside 待確認');
  assert.equal(documentMock.getElementById('left-all').textContent, 1, 'a skip-only song adds nothing to the remaining count');
  test.state.done.add(keyForTest(skipRow));
  documentMock.getElementById('rail').children = []; test.render();
  assert.deepEqual(tabs().map(c => c.className.replace(' active', '')), ['song-tab todo', 'song-tab done', 'song-tab done'], 'once its skippable lines are confirmed the song moves to 已確認');
  test.state.done.clear(); test.state.rows.pop(); test.state.songs.pop();
  test.state.activeSong = 0; test.state.showDone = true; test.state.songs.pop();
  console.log('review page song rail tests: PASS');

  // ---- A5: narrow screens get a song picker that does what a rail entry does ----
  {
    const picker = documentMock.getElementById('song-picker');
    const both = {index:1, song:'finished', has_flac:true, has_stem:true, read_only:false, detail:{has_flac:true, has_stem:true, base_sha256:'b', rows:[]}};
    test.state.songs.push(both); test.state.activeSong = 0; test.state.showDone = false;  // a folded rail group must not hide a song from the picker
    picker.children = []; test.render();
    assert.deepEqual(picker.children.map(option => option.value), ['0', '1'], 'every reachable song is an option, pending first');
    assert.match(picker.children[0].textContent, /^demo.*剩 1$/, 'the pending song shows how many lines are left');
    assert.match(picker.children[1].textContent, /^finished.*✓$/, 'a finished song shows a check');
    assert.equal(picker.value, '0', 'the open song is selected');
    test.state.selected = 3; test.state.notice = 'x';
    picker.dispatch('change', {target:{value:'1'}});
    assert.equal(test.state.activeSong, 1, 'choosing an option opens that song');
    assert.equal(test.state.selected, 0, 'and starts at its first line');
    assert.equal(test.state.notice, '', 'and clears the notice, like a rail click');
    assert.equal(picker.value, '1');
    picker.dispatch('change', {target:{value:'99'}});
    assert.equal(test.state.activeSong, 1, 'an unknown value changes nothing');
    test.state.activeSong = 0; test.state.showDone = true; test.state.songs.pop(); picker.children = []; test.render();
    const html = fs.readFileSync('scripts/review_page/index.html', 'utf8');
    assert.match(html, /\.song-picker\{display:none\}/, 'the picker is hidden on wide screens');
    assert.match(html, /@media \(max-width:760px\)\{\.layout\{[^}]*\}\.rail\{display:none\}\.song-picker\{display:block/, 'and shown exactly where the rail is hidden');
    console.log('review page song picker tests: PASS');
  }

  // ---- B3: phone flags: chip, queue order, clear, and flags whose line is gone ----
  {
    Object.assign(row, {review:'REVIEW', risk:'high', phone_flag:{flag_id:'f1', position_s:12.3, note:'音遲了', stale:false}, phone_flag_ids:['f1', 'f2'], phone_flag_count:2});
    test.state.songs[0].detail.flags = {active:2, unmatched:[]};
    const plain = Object.assign({}, row, {entry:7, review:'REVIEW', risk:'high', phone_flag:undefined, phone_flag_ids:undefined, phone_flag_count:undefined});
    delete plain.phone_flag; delete plain.phone_flag_ids; delete plain.phone_flag_count;
    const plainItem = {song:test.state.songs[0], row:plain};
    test.state.rows.push(plainItem); test.state.showAll = false; test.state.done.clear();
    documentMock.getElementById('queue').children = []; documentMock.getElementById('rail').children = []; test.render();
    const flagged = test.state.rows[0];
    assert.equal(test.rowElement(flagged).innerHTML.includes('class="pf-chip"'), true, 'a flagged row shows the 手機標記 chip');
    assert.match(test.rowElement(flagged).innerHTML, /手機標記 [^<]*12[^<]*音遲了[^<]* ×2/, 'with the time, the note and how many flags');
    assert.match(test.rowElement(flagged).innerHTML, /class="pf-clear"/, 'and a 清除標記 button');
    assert.equal(test.rowElement(plainItem).innerHTML.includes('pf-chip'), false, 'an unflagged row has no chip');
    const list = documentMock.getElementById('queue').children.find(child => child.className === 'queue-list glass').children[0];
    const heads = list.children.filter(child => child.className === 'q-sec').map(child => child.textContent);
    assert.equal(heads[0], '手機標記：先處理這些', 'flagged lines form their own first group');
    assert.equal(documentMock.getElementById('left-song').textContent, 2, 'a flagged line counts as left even if the aligner did not mark it');
    // the line with the flag is listed before an equally risky one even when it comes later in lyric order
    test.state.rows.reverse();
    documentMock.getElementById('queue').children = []; test.render();
    const first = documentMock.getElementById('queue').children.find(child => child.className === 'queue-list glass').children[0].children.filter(child => /^q( cur)?( done)?$/.test(child.className))[0];
    assert.match(first.innerHTML, /pf-chip/, 'the flagged line is first in the queue list');
    test.state.rows.reverse();
    // clearing resolves every flag of the line, then re-reads the song
    const songsBefore = songListCalls;
    await test.clearFlags(test.state.songs[0], row.phone_flag_ids.slice()); await flush();
    assert.deepEqual(resolvePosts.map(post => post.flag_id), ['f1', 'f2'], 'one resolve per flag, by id (nothing is deleted)');
    assert.ok(songListCalls > songsBefore, 'the song is re-read afterwards');
    assert.equal(test.state.rows.find(item => item.row.entry === 1).row.phone_flag, undefined, 'the chip is gone after the re-read');
    // a flag whose line no longer exists is shown with the song, not dropped
    test.state.songs[0].detail.flags = {active:1, unmatched:[{flag_id:'f9', position_s:5, note:'消失', line_key:'3:abc', entry:3}]};
    song.detail.flags = test.state.songs[0].detail.flags;
    documentMock.getElementById('queue').children = []; test.render();
    const orphan = documentMock.getElementById('queue').children.find(child => /pf-orphans/.test(child.className));
    assert.ok(orphan, 'the unmatched flag is listed at the top of the song');
    assert.match(orphan.innerHTML, /找不到對應的句子[^<]*消失/);
    resolvePosts.length = 0;
    orphan.children[0].dispatch('click'); await flush();
    assert.deepEqual(resolvePosts, [{song_id:'demo', flag_id:'f9'}], 'its button clears it with a resolve record that names the song');
    test.state.rows.pop(); test.state.songs[0].detail.flags = {active:0, unmatched:[]};
    delete song.detail.flags;
    Object.assign(row, {review:'REVIEW', risk:'normal'});
    test.state.showAll = true; test.state.selected = 0; documentMock.getElementById('queue').children = []; documentMock.getElementById('rail').children = [];
    console.log('review page phone flag tests: PASS');
  }

  // ---- A4: pairing panel (only on the PC's own address) ----
  {
    const open = documentMock.getElementById('remote-open'), box = documentMock.getElementById('remote-box');
    assert.equal(open.hidden, false, 'the button is offered on 127.0.0.1');
    open.dispatch('click'); await flush();
    assert.equal(box.hidden, false, 'the panel opens');
    assert.equal(documentMock.getElementById('remote-url').value, 'https://pc.test.ts.net:8446/#t=OLDTOKEN');
    assert.equal(documentMock.getElementById('remote-qr-url').innerHTML, '<svg>url</svg>', 'the QR code of the URL is the server-made SVG');
    assert.equal(documentMock.getElementById('remote-qr-app').innerHTML, '<svg>app</svg>');
    assert.match(documentMock.getElementById('remote-app-link').textContent, /^chtholly:\/\/pair\?url=/);
    assert.equal(documentMock.getElementById('remote-on').hidden, false);
    documentMock.getElementById('remote-reset').dispatch('click');
    assert.equal(resetPosts.length, 0, 'the first press only asks');
    assert.match(documentMock.getElementById('remote-note').textContent, /再按一次確認/);
    documentMock.getElementById('remote-reset').dispatch('click'); await flush();
    assert.equal(resetPosts.length, 1, 'the second press rotates the token');
    assert.equal(documentMock.getElementById('remote-url').value, 'https://pc.test.ts.net:8446/#t=NEWTOKEN');
    documentMock.getElementById('remote-close').dispatch('click');
    assert.equal(box.hidden, true);
    assert.equal(documentMock.getElementById('remote-url').value, '', 'closing wipes the token from the field');
    pairingInfo = {enabled:false, start_hint:'set LRC_REVIEW_REMOTE_HOSTS'};
    open.dispatch('click'); await flush();
    assert.equal(documentMock.getElementById('remote-on').hidden, true);
    assert.match(documentMock.getElementById('remote-off').textContent, /沒有開啟.*LRC_REVIEW_REMOTE_HOSTS/);
    documentMock.getElementById('remote-close').dispatch('click');
    console.log('review page pairing tests: PASS');
  }

  // ---- review lines grouped by risk: high first, low-risk lines folded and not counted ----
  const queueEl = documentMock.getElementById('queue');
  const listWrap = () => { const list = (queueEl.children || []).find(c => c.className === 'queue-list glass'); return (list && list.children && list.children[0] && list.children[0].children) || []; };
  const headings = () => listWrap().filter(c => c.className === 'q-sec').map(c => c.textContent);
  const lines = () => listWrap().filter(c => /^q( cur)?( done)?$/.test(c.className)).map(c => Number(c.innerHTML.match(/<span class="num">(\d+)<\/span>/)[1]));
  const foldButton = () => listWrap().find(c => c.className === 'q-fold');
  const mkRow = (entry, risk) => Object.assign({}, item, {row:Object.assign({}, item.row, {entry, current_cs:entry * 100, risk, candidates:[]})});
  test.state.rows = [Object.assign({}, item, {row:Object.assign({}, item.row, {risk:'normal'})}), mkRow(2, 'low'), mkRow(3, 'high'), mkRow(4, 'low')];
  test.state.done.clear(); test.state.edits.clear(); test.state.selected = 0; test.state.showLow = false;
  assert.equal(test.state.showAll, true, 'the whole-song view is the default');
  queueEl.children = []; test.render();
  const allLines = () => listWrap().filter(c => /^q( cur)?( done)?( other)?$/.test(c.className)).map(c => Number(c.innerHTML.match(/<span class="num">(\d+)<\/span>/)[1]));
  assert.deepEqual(allLines(), [1, 2, 3, 4], 'the whole-song view lists every line in lyric order');
  assert.deepEqual(headings(), [], 'the whole-song view has no risk headings');
  assert.equal(foldButton(), undefined, 'the whole-song view does not fold low-risk lines');
  test.state.rows[3] = Object.assign({}, test.state.rows[3], {row:Object.assign({}, test.state.rows[3].row, {review:'TRUSTED', risk:null})});
  queueEl.children = []; test.render();
  assert.deepEqual(allLines(), [1, 2, 3, 4], 'lines not marked for review are listed too');
  assert.match(listWrap().find(c => / other$/.test(c.className)).innerHTML, /未標記/, 'an unmarked line says so');
  assert.equal(documentMock.getElementById('left-song').textContent, 2, 'unmarked lines are not counted as left');
  test.state.rows[3] = mkRow(4, 'low');
  test.setShowAll(false);
  assert.equal(JSON.parse(storage.get('lrc-review-settings') || '{}').showAll, false, 'the view choice is remembered');
  queueEl.children = []; test.render();
  assert.deepEqual(lines(), [3, 1], 'the high-risk line is listed first; low-risk lines are folded');
  assert.deepEqual(headings(), ['高風險：先聽這些', '一般'], 'risk headings separate the groups');
  assert.equal(foldButton(), undefined, 'skippable lines take no queue slot by default: no fold button either');
  assert.equal(test.state.showLow, false, 'skippable lines are off by default');
  assert.match(documentMock.getElementById('show-low-text').textContent, /顯示可略過的句子（2）/, 'the setting names how many skippable lines there are');
  assert.equal(documentMock.getElementById('left-song').textContent, 2, 'low-risk lines are not counted as left');
  assert.equal(documentMock.getElementById('left-all').textContent, 2, 'overall count skips low-risk lines too');
  documentMock.getElementById('show-low').checked = true; ids.get('show-low').dispatch('change'); queueEl.children = []; test.render();
  assert.equal(test.state.showLow, true, 'the setting shows the skippable lines');
  assert.equal(JSON.parse(storage.get('lrc-review-settings')).showLow, true, 'the switch is remembered in the browser');
  assert.deepEqual(lines(), [3, 1, 2, 4], 'opened low-risk lines follow the others in lyric order');
  assert.deepEqual(headings(), ['高風險：先聽這些', '一般', '可略過：多個偵測結果一致、候選一致未發現問題，或前後銜接合理'], 'the low-risk group gets its heading');
  assert.equal(documentMock.getElementById('left-song').textContent, 2, 'opening the fold does not change the count');
  test.keep(test.state.rows[2]); await flush();
  assert.equal(decisionPosts.at(-1).entry, 3, 'keeping the high-risk line logs that line');
  queueEl.children = []; test.render();
  assert.equal(documentMock.getElementById('left-song').textContent, 1, 'confirming the high-risk line reduces the count');
  // ---- sanity flag: a non-REVIEW line with a short gap to the next line joins 一般, counted and tagged ----
  const qLines = () => listWrap().filter(c => /^q( cur)?( done)?( other)?$/.test(c.className));
  const mkSane = entry => Object.assign({}, item, {row:Object.assign({}, item.row, {entry, current_cs:entry * 100, review:'TRUSTED', risk:null, sanity:'short-gap', short_gap_seconds:0.3, candidates:[]})});
  test.state.rows = [mkRow(1, 'high'), mkSane(2), mkRow(3, 'low'), Object.assign({}, mkSane(4), {row:Object.assign({}, mkSane(4).row, {sanity:null})})];
  test.state.done.clear(); test.state.edits.clear(); test.state.selected = 0; test.state.showLow = false; test.state.showAll = false;
  queueEl.children = []; test.render();
  assert.deepEqual(lines(), [1, 2], 'the flagged line is queued; the unflagged unmarked and the folded low-risk lines are not');
  assert.deepEqual(headings(), ['高風險：先聽這些', '一般'], 'the flagged line sits in the 一般 group');
  assert.match(qLines()[1].innerHTML, /間隔過短/, 'the flagged line carries the small tag');
  assert.match(qLines()[1].innerHTML, /到下一句只有 0\.3 秒，可能時間偏了/, 'the tooltip names the gap');
  assert.equal(documentMock.getElementById('left-song').textContent, 2, 'the flagged line counts toward 剩幾句');
  test.keep(test.state.rows[1]); await flush();
  assert.equal(decisionPosts.at(-1).entry, 2, 'keeping a flagged line logs it like any other');
  queueEl.children = []; test.render();
  assert.equal(documentMock.getElementById('left-song').textContent, 1, 'confirming it reduces the count');
  test.state.showAll = true; queueEl.children = []; test.render();
  assert.match(qLines()[1].innerHTML, /間隔過短/, 'the whole-song view shows the same tag');
  assert.ok(!/ other/.test(qLines()[1].className), 'a flagged line is not dimmed as unmarked');
  assert.ok(!/間隔過短/.test(qLines()[3].innerHTML), 'an unflagged line has no tag');
  // a song whose only open lines are skippable is not 免審 while a flagged line is open
  test.state.showAll = false; test.state.done.clear(); test.state.edits.clear();
  test.state.rows = [mkRow(3, 'low'), mkSane(2)];
  documentMock.getElementById('rail').children = []; test.render();
  assert.ok(tabs().length && tabs().every(c => !/免審/.test(c.innerHTML)) && tabs().some(c => /剩 1/.test(c.innerHTML)), 'a flagged line keeps the song out of 免審');
  test.state.showAll = false;
  test.state.rows = [Object.assign({}, item, {row:Object.assign({}, item.row, {risk:'normal'})}), mkRow(2, 'low'), mkRow(3, 'high'), mkRow(4, 'low')];
  test.state.done.clear(); test.state.edits.clear(); test.state.selected = 0; test.state.showLow = false;
  queueEl.children = []; test.render();
  console.log('review page risk grouping tests: PASS');

  // ---- reviewer settings: autoplay on row change, batch keep, one-key option accept ----
  const flacAudio = () => AudioMock.instances.filter(audio => audio.src.includes('/0/flac')).at(-1);  // newest element: the cache was cleared earlier
  const flacPlays = () => AudioMock.instances.filter(audio => audio.src.includes('/0/flac')).reduce((n, audio) => n + audio.playCalls.length, 0);
  test.state.rows = [item, second]; test.state.done.clear(); test.state.edits.clear(); test.state.dirty = false; test.state.selected = 0; test.state.showLow = true; test.state.autoplay = false; test.state.batchSkip = false; test.state.mode = 'flac';
  queueEl.children = []; test.render();
  let plays = flacPlays();
  test.keep(item); await flush();
  assert.equal(flacPlays(), plays, 'without autoplay, moving to the next row plays nothing');
  documentMock.getElementById('autoplay').checked = true; ids.get('autoplay').dispatch('change');
  assert.equal(test.state.autoplay, true, 'the autoplay checkbox turns the setting on');
  assert.deepEqual(JSON.parse(storage.get('lrc-review-settings')), {autoplay:true, batchSkip:false, showAll:false, showLow:true}, 'settings are remembered in the browser');
  test.state.done.clear(); test.state.selected = 0; queueEl.children = []; test.render();
  plays = flacPlays();
  test.keep(item); await flush();
  assert.equal(test.state.selected, 1, 'keep moves to the next row');
  assert.equal(flacPlays(), plays + 1, 'with autoplay, the next row starts playing by itself');
  assert.equal(flacAudio().playCalls.at(-1), 3, 'playback starts at the next row\'s working time');
  test.state.selected = 0; plays = flacPlays();
  documentMock.listeners.get('keydown')({key:'ArrowDown', target:{}, preventDefault(){}}); await flush();
  assert.equal(flacPlays(), plays + 1, 'arrow navigation autoplays too');
  documentMock.getElementById('autoplay').checked = false; ids.get('autoplay').dispatch('change');

  test.state.done.clear(); test.state.edits.clear(); test.state.selected = 0; queueEl.children = []; test.render();
  const postsBefore = decisionPosts.length;
  documentMock.listeners.get('keydown')({key:'A', shiftKey:true, target:{}, preventDefault(){}}); await flush();
  assert.equal(decisionPosts.length, postsBefore + 1, 'Shift+A records one decision');
  assert.deepEqual(decisionPosts.at(-1), {entry:1, song_id:'demo', decision:'change', cs:200, source:'option:ctc-current'}, 'Shift+A takes option A and logs the change');
  assert.ok(test.state.done.has('0:1'), 'Shift+A marks the row done');
  assert.equal(test.state.selected, 1, 'Shift+A moves on to the next row');
  documentMock.listeners.get('keydown')({key:'B', shiftKey:true, target:{}, preventDefault(){}}); await flush();
  assert.equal(decisionPosts.length, postsBefore + 1, 'Shift+B with no option B does nothing');

  test.state.rows = [mkRow(2, 'low'), mkRow(4, 'low'), Object.assign({}, item, {row:Object.assign({}, item.row, {risk:'normal'})})];
  test.state.done.clear(); test.state.edits.clear(); test.state.selected = 0; test.state.batchSkip = false; queueEl.children = []; test.render();
  const batchButton = () => listWrap().find(c => c.className === 'q-fold' && /^全部維持/.test(c.textContent || ''));
  assert.equal(batchButton(), undefined, 'no batch button unless the setting is on');
  documentMock.getElementById('batch-skip').checked = true; ids.get('batch-skip').dispatch('change');
  assert.deepEqual(JSON.parse(storage.get('lrc-review-settings')), {autoplay:false, batchSkip:true, showAll:false, showLow:true}, 'the batch setting is remembered');
  queueEl.children = []; test.render();
  assert.match(batchButton().textContent, /全部維持可略過的 2 句/, 'the batch button counts the unreviewed skip-tier lines');
  const batchBefore = decisionPosts.length;
  batchButton().dispatch('click'); await flush();
  assert.equal(decisionPosts.length, batchBefore + 2, 'one click records a keep for each skip-tier line');
  assert.deepEqual(decisionPosts.slice(-2).map(p => [p.entry, p.decision, p.source]), [[2, 'keep', 'batch-keep'], [4, 'keep', 'batch-keep']], 'batch keeps are logged with their own source');
  assert.ok(test.state.done.has('0:2') && test.state.done.has('0:4') && !test.state.done.has('0:1'), 'only skip-tier lines are marked done');
  assert.match(test.state.notice, /已維持 2 句/, 'the page says what it did');
  queueEl.children = []; test.render();
  assert.equal(batchButton(), undefined, 'nothing left to batch-keep');
  documentMock.getElementById('batch-skip').checked = false; ids.get('batch-skip').dispatch('change');
  // export to the audio tag: Ctrl+Shift+S opens a confirm dialog, Ctrl+S is unchanged
  const exportKey = (extra) => documentMock.listeners.get('keydown')(Object.assign({key:'S', ctrlKey:true, shiftKey:true, target:{}, preventDefault(){}}, extra));
  exportKey(); await flush();
  assert.equal(documentMock.getElementById('export-box').hidden, false, 'Ctrl+Shift+S opens the export dialog');
  assert.deepEqual(exportPosts.at(-1), {song_id:'demo', audio:'', check:true}, 'opening only asks what the targets are');
  assert.equal(documentMock.getElementById('export-target').children.length, 2, 'one option per matching audio file');
  assert.match(documentMock.getElementById('export-info').textContent, /已有內嵌歌詞（7 行）/, 'the dialog says the first target already has lyrics');
  documentMock.getElementById('export-target').value = '1'; ids.get('export-target').dispatch('change');
  assert.match(documentMock.getElementById('export-info').textContent, /沒有內嵌歌詞/, 'switching target updates the note');
  assert.equal(documentMock.getElementById('export-go').disabled, false, 'export is enabled once a target is chosen');
  ids.get('export-cancel').dispatch('click');
  assert.equal(documentMock.getElementById('export-box').hidden, true, 'cancel closes the dialog');
  assert.equal(exportPosts.filter(post => !post.check).length, 0, 'cancel writes nothing');
  exportKey(); await flush();
  documentMock.getElementById('export-target').value = '0'; ids.get('export-target').dispatch('change');
  let openGate; exportGate = new Promise(resolve => { openGate = resolve; });
  ids.get('export-go').dispatch('click'); await flush();
  const badge = documentMock.getElementById('export-badge');
  assert.equal(badge.hidden, false, 'the badge shows at once');
  assert.match(badge.className, /\brun\b/, 'yellow while exporting');
  assert.match(documentMock.getElementById('export-badge-text').textContent, /匯出中：demo\.flac（\d+ 秒）/, 'yellow badge names the target with a seconds counter');
  assert.equal(intervals.size >= 1, true, 'the seconds counter ticks live');
  assert.equal(documentMock.getElementById('export-badge-close').hidden, true, 'no close button while running');
  assert.equal(test.state.exporting, true, 'export is flagged as running');
  assert.equal(documentMock.getElementById('export').disabled, true, 'the export button is disabled while running');
  const postsWhileRunning = exportPosts.length;
  exportKey(); await flush();
  assert.equal(exportPosts.length, postsWhileRunning, 'Ctrl+Shift+S does nothing while an export runs');
  assert.equal(documentMock.getElementById('export-box').hidden, true, 'no second dialog opens while an export runs');
  openGate(); exportGate = null; await flush(); await flush();
  assert.deepEqual(exportPosts.at(-1), {song_id:'demo', audio:'demo.flac'}, 'confirming exports the chosen file');
  assert.match(badge.className, /\bok\b/, 'green once written and verified');
  assert.match(documentMock.getElementById('export-badge-text').textContent, /已寫入並驗證 demo\.flac（9 行，\d+\.\d 秒）；LRC 已移到 D:\/checked\/demo\.lrc$/, 'green badge: line count, seconds, where the LRC went');
  assert.equal(intervals.size, 0, 'the counter stops when the export ends');
  assert.equal(badge.hidden, false, 'green stays visible for a moment');
  fireTimer(3500); assert.match(badge.className, /\bfade\b/, 'green starts fading after ~3.5 s');
  fireTimer(4000); assert.equal(badge.hidden, true, 'green is gone after ~4 s');
  assert.equal(test.state.exporting, false, 'the running flag clears');
  assert.equal(documentMock.getElementById('export').disabled, false, 'the export button is enabled again');
  assert.equal(documentMock.getElementById('export-box').hidden, true, 'the dialog closes after export');
  documentMock.listeners.get('keydown')({key:'s', ctrlKey:true, target:{}, preventDefault(){}}); await flush();
  assert.equal(documentMock.getElementById('export-box').hidden, true, 'plain Ctrl+S does not open the export dialog');
  // archive off -> "LRC 留在原處"
  exportKey(); await flush(); documentMock.getElementById('export-target').value = '1'; ids.get('export-target').dispatch('change');
  ids.get('export-go').dispatch('click'); await flush(); await flush();
  assert.match(documentMock.getElementById('export-badge-text').textContent, /demo\.m4a.*；LRC 留在原處$/, 'archive off says the LRC stayed');
  // red: server refuses / rolls back; stays until dismissed; button unlocked
  exportMode = 'http500';
  exportKey(); await flush(); documentMock.getElementById('export-target').value = '0'; ids.get('export-target').dispatch('change');
  ids.get('export-go').dispatch('click'); await flush(); await flush();
  assert.match(badge.className, /\bbad\b/, 'red on failure');
  assert.match(documentMock.getElementById('export-badge-text').textContent, /匯出失敗：驗證失敗，已還原/, 'red shows the reason');
  assert.equal(documentMock.getElementById('export-badge-close').hidden, false, 'red has a close button');
  assert.equal([...timers.values()].some(t => t.ms === 3500 || t.ms === 4000), false, 'red never auto-fades');
  assert.equal(test.state.exporting, false, 'failure unlocks');
  assert.equal(documentMock.getElementById('export').disabled, false, 'the button is unlocked after a failure');
  ids.get('export-badge-close').dispatch('click');
  assert.equal(badge.hidden, true, 'the close button dismisses red');
  // red again; starting another export clears it (yellow replaces red)
  exportKey(); await flush(); documentMock.getElementById('export-target').value = '0'; ids.get('export-target').dispatch('change');
  ids.get('export-go').dispatch('click'); await flush(); await flush();
  assert.match(badge.className, /\bbad\b/, 'red again');
  exportMode = 'ok'; exportKey(); await flush();
  ids.get('export-go').dispatch('click'); await flush();
  assert.doesNotMatch(badge.className, /\bbad\b/, 'starting another export replaces red');
  await flush(); assert.match(badge.className, /\bok\b/, 'and the retry ends green');
  fireTimer(4000);
  // a thrown network error always ends red and unlocks
  exportMode = 'throw';
  exportKey(); await flush(); documentMock.getElementById('export-target').value = '0'; ids.get('export-target').dispatch('change');
  ids.get('export-go').dispatch('click'); await flush(); await flush();
  assert.match(badge.className, /\bbad\b/, 'a thrown fetch ends red');
  assert.match(documentMock.getElementById('export-badge-text').textContent, /Failed to fetch/, 'the thrown message is shown');
  assert.equal(test.state.exporting, false, 'the lock is released after a throw');
  assert.equal(documentMock.getElementById('export').disabled, false, 'the button is not left locked after a throw');
  assert.equal(intervals.size, 0, 'no counter left running after a throw');
  exportMode = 'ok';
  // AY: a save re-reads only the saved song; a full load() fetches every song's detail (about 14 s on 220 reports) and the export click waited for it
  {
    test.stage(test.state.rows[0], 125, 'manual', 0);
    const lists = songListCalls, details = detailCalls;
    await test.save();
    assert.equal(detailCalls - details, 1, 'a save fetches the detail of the saved song once, not of every song');
    assert.equal(songListCalls - lists, 2, 'refreshSong looks the song up twice (load() would list once and fetch every detail)');
  }
  // BC: a status bar shows loading, progress, elapsed seconds, failure with retry, and goes away on success
  {
    const bar = ids.get('busybar'), text = ids.get('busybar-text');
    await flush(); assert.equal(bar.hidden, true, 'the bar is gone once the page has loaded');
    let release; detailGate = new Promise(resolve => { release = resolve; });
    const pending = test.load(); await flush();
    assert.equal(bar.hidden, false, 'the bar is shown while loading');
    assert.match(text.textContent, /^載入中… 0\/1 首/, 'it shows the progress count');
    skew.ms = 5000; [...intervals.values()].forEach(timer => timer.fn());
    assert.match(text.textContent, /^載入中… 0\/1 首 5 秒$/, 'after 2 s it shows the elapsed seconds');
    release(); detailGate = null; await pending; await flush();
    assert.match(bar.className, /\bok\b/, 'a finished load turns green'); assert.equal(text.textContent, '載入完成');
    fireTimer(1500); assert.equal(bar.hidden, true, 'and disappears');
    assert.equal(intervals.size, 0, 'no elapsed counter is left running');
    // the server does not answer: red message and an automatic retry
    listMode = 'down'; skew.ms = 0;
    await test.load(); await flush();
    assert.equal(bar.hidden, false); assert.match(bar.className, /\bbad\b/, 'a failed load is red');
    assert.match(text.textContent, /載入失敗：伺服器沒有回應/, 'it says why');
    assert.ok([...timers.values()].some(timer => timer.ms === 3000), 'a retry is scheduled');
    listMode = 'ok'; [...timers.entries()].filter(([,timer]) => timer.ms === 3000).forEach(([id, timer]) => { timers.delete(id); timer.fn(); }); await flush(); await flush();
    assert.match(bar.className, /\bok\b/, 'the automatic retry loads the page again'); fireTimer(1500);
    assert.equal(bar.hidden, true, 'the bar is hidden after the retry succeeded');
  }
  // BL: 關閉伺服器 asks first (an in-page dialog, never a browser alert), shows a refusal, and ends with 伺服器已關閉 and no more polling
  {
    const box = documentMock.getElementById('shutdown-box'), done = documentMock.getElementById('shutdown-done');
    box.hidden = true; done.hidden = true;
    ids.get('shutdown').dispatch('click');
    assert.equal(box.hidden, false, 'the button opens the confirm dialog');
    assert.equal(shutdownPosts, 0, 'nothing is sent before the user confirms');
    ids.get('shutdown-cancel').dispatch('click');
    assert.equal(box.hidden, true, 'cancel closes it without a request');
    assert.equal(shutdownPosts, 0);
    ids.get('shutdown').dispatch('click');
    shutdownBusy = true; ids.get('shutdown-go').dispatch('click'); await flush();
    assert.equal(shutdownPosts, 1);
    assert.equal(documentMock.getElementById('shutdown-error').hidden, false, 'a refused shutdown shows why');
    assert.match(documentMock.getElementById('shutdown-error').textContent, /正在匯出/);
    assert.equal(done.hidden, true, 'a refused shutdown does not claim the server is closed');
    shutdownBusy = false; ids.get('shutdown-go').dispatch('click'); await flush();
    assert.equal(shutdownPosts, 2);
    assert.equal(done.hidden, false, 'the page says 伺服器已關閉');
    assert.equal(box.hidden, true);
    assert.equal(test.state.closed, true);
  }
  // a page served on a remote host never offers the panel or the shutdown button (runs last: a second page instance shares the mock storage)
  {
    const open = documentMock.getElementById('remote-open');
    const remoteContext = Object.assign({}, context, {location:{search:'', hash:'', hostname:'pc.test.ts.net'}});
    remoteContext.globalThis = remoteContext;
    open.hidden = false; documentMock.getElementById('shutdown').hidden = false;
    vm.runInNewContext(script, remoteContext, {filename:'review_page/index.html'});
    assert.equal(open.hidden, true, 'no pairing button on a remote page');
    assert.equal(documentMock.getElementById('shutdown').hidden, true, 'no shutdown button on a remote page');
    open.hidden = false; documentMock.getElementById('shutdown').hidden = false;
  }
  assert.match(fs.readFileSync('scripts/review_page/index.html','utf8'), /<body>\s*<div id="busybar"[^>]*>\s*<span id="busybar-text">載入中…<\/span>/, 'the first paint already carries the loading bar');
  console.log('review page settings tests: PASS');
})().catch(error => { console.error(error.stack || error); process.exitCode=1; });
