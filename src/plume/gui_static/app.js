/* Home, Settings, the Guide, the live view, the Record and the shelf. Everything shown comes from the bridge,
   already filtered and already in sentences. Words go in with textContent only.

   Nothing here starts anything by itself: every POST that opens a device follows a click on
   Start or on a choice it led to, and nothing here gives those buttons focus, so a stray key
   cannot press them. */
import { clearStones, cssVar, queueStone, rng, stonesIdle, tok } from '/static/stone.js';
import { audioTime, axisSpans, axisTime, axisX, hitBoxes, lineSpans, nextIndex, takeTime } from '/static/layout.js';
import { closedWords, lostWords, pinnedRoute, quitStep, reopenWords, routeOf } from '/static/session.js';
import { pageTitle, parseGuide, renderGuide } from '/static/guide.js';
import { isWorking, placeWords, videoView } from '/static/video.js';
import { AGENT_ASKS, AGENT_MESSAGE, BAND_MID_LINE, CHANNELS_LINE, MUTE_LINE, dawDuring, dawGaps, dawGear, dawOf, dawState } from '/static/connectors.js';
import { BAND_IN_INPUT_LINE, BAND_IN_MIC_LINE, DIRECT_LINE, FADING_LINE, NO_ENDING, ROOM_END_LINE, PHONES_OUTPUT_LINE, ROOM_OUTPUT_LINE, SEND_LINE, WIRELESS_LINE, askingLine, bandInInput, bandInMic, countWords, delayLine, endLine, endedNote, isFading, isRunning, keyLine, landing, meterShare, movedOutput, routeLine, sendDelayLine, settledLine, setupTrouble, setupView, signView, stageWords, styleName, watchEnding, youView } from '/static/live.js';

const $ = function (id) { return document.getElementById(id); };
const S = { csrf: '', take: null, selected: null, roastOn: true, screen: 'loading', nav: 0,
  shelfKey: null, shelfDone: false, shelfTakes: [], lastTake: null, shelfScroll: 0, cameByLink: false,
  nameFor: null, nameSent: '', keepTurn: {}, nameTurn: {}, moving: false, failed: null, newNames: {},
  live: { state: 'idle' }, liveTurn: 0, following: false, starting: false, stopSent: false, stopPending: false,
  trackButtons: {}, track: null, audioOn: false, seekTo: null, axis: null, frame: 0, scrub: null,
  home: null, homeTurn: 0, homeNote: '', settingsNote: '', form: { device: null, channel: null },
  setup: null, setupTurn: 0, listening: false, listenSlow: false, answering: false, ending: NO_ENDING,
  guide: null, videos: {}, videoTurns: {}, videoTimers: {}, videoSending: null, dropping: false,
  app: false, closed: false, quitArmed: false, quitting: false, daw: null };

function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function save(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private window */ } }

/* The page key. The redirect hands it over in the fragment, which no server receives.
   It lives in this tab only, because the cookie alone reaches every server on 127.0.0.1. */
function takePageKey() {
  const found = /^#k=([0-9a-f]{64})$/.exec(location.hash);
  if (found) {
    history.replaceState(null, '', location.pathname);
    S.cameByLink = true;
    try { sessionStorage.setItem('plume-key', found[1]); } catch (e) { /* kept in memory */ }
    return found[1];
  }
  try { return sessionStorage.getItem('plume-key') || ''; } catch (e) { return ''; }
}

async function api(path) {
  const r = await fetch(path, { credentials: 'same-origin', headers: { 'X-Plume-Token': S.csrf } });
  if (!r.ok) { const e = new Error('http ' + r.status); e.status = r.status; throw e; }
  return r.json();
}
/* The answer as well as the status: a refused Start says why, and what is running instead. */
async function send(op, body, more) {
  const r = await fetch('/api/' + op, {
    ...more, method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', 'X-Plume-Token': S.csrf },
    body: JSON.stringify(body)
  });
  let doc = null;
  try { doc = await r.json(); } catch (e) { /* the status still says what happened */ }
  return { ok: r.ok, status: r.status, doc: doc };
}
async function post(op, body) {
  const answer = await send(op, body);
  if (!answer.ok) { const e = new Error('http ' + answer.status); e.status = answer.status; throw e; }
  return answer.doc;
}

function fmtTime(s) { const m = Math.floor(s / 60), r = Math.floor(s % 60); return m + ':' + (r < 10 ? '0' : '') + r; }
function fmtSize(n) { return n >= 1048576 ? Math.round(n / 1048576) + ' MB' : n >= 1024 ? Math.round(n / 1024) + ' KB' : n + ' B'; }
function fmtDate(epoch) {
  if (!epoch) return '';
  const d = new Date(epoch * 1000), p = function (v) { return (v < 10 ? '0' : '') + v; };
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate());
}
function metaOf(t) {
  const bits = [];
  if (t.key || t.style) bits.push(settledLine(t));
  if (t.bars && t.bpm !== null) bits.push(t.bpm + ' bpm');
  bits.push(fmtTime(t.seconds));
  return bits;
}

function setScreen(name) {
  /* Once Plume has closed, nothing it could show is true any more. */
  if (S.closed && name !== 'problem') return;
  if (S.screen === 'setup' && name !== 'setup') leaveSetup();
  if (S.screen === 'settings' && name !== 'settings') S.settingsNote = '';
  S.screen = name;
  document.body.setAttribute('data-screen', name);
  ['home', 'settings', 'guide', 'setup', 'live', 'record', 'shelf', 'problem'].forEach(function (s) { $(s).hidden = s !== name; });
  if (name !== 'record') stopAudio();
  window.scrollTo(0, 0);
  reflectNav();
}
/* A moment's wait says so. Anything quicker says nothing, so it does not flicker. */
let busyTimer = 0;
function busy(on) {
  clearTimeout(busyTimer);
  if (on) busyTimer = setTimeout(function () { $('busy').hidden = false; }, 150);
  else $('busy').hidden = true;
}
function problem(err) {
  if (S.closed) return;
  busy(false);
  setScreen('problem');
  const lost = err && err.status === 401 ? lostWords(!!S.csrf) : null;
  $('problem-title').textContent = lost ? lost.title : 'That did not load.';
  $('problem-text').textContent = lost
    ? lost.text
    : 'The take may have moved. If Plume has closed, open it again. Your takes stay on this computer either way.';
  $('problem-reopen').hidden = !(lost && lost.reopen);
  $('problem-reopen').disabled = false;
  $('problem-note').hidden = true;
}

/* A tab with no key asks Plume for a fresh tab. The new link goes to the browser, not to this tab. */
async function reopen() {
  $('problem-reopen').disabled = true;
  let answer = null;
  try {
    const r = await fetch('/api/reopen', { method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' }, body: '{}' });
    answer = { ok: r.ok, status: r.status };
  } catch (e) { answer = null; }
  const opened = !!(answer && answer.ok);
  // 404: this Plume has no browser to open a tab in, so the button could never work.
  const canOpen = !(answer && answer.status === 404);
  $('problem-note').textContent = reopenWords(opened, canOpen);
  $('problem-note').hidden = false;
  $('problem-reopen').hidden = opened || !canOpen;
  $('problem-reopen').disabled = false;
}

/* ------------------------------------------------------------------ quit */

function quitNote(text) {
  $('quit-note').textContent = text;
  $('quit-note').hidden = !text;
}
let quitTimer = 0;
function disarmQuit() {
  clearTimeout(quitTimer);
  S.quitArmed = false;
  if (!S.quitting) { $('quit').textContent = 'Quit Plume'; quitNote(''); }
}
async function quitPlume() {
  if (S.quitting || S.closed) return;
  const step = quitStep(isRunning(S.live), S.quitArmed);
  if (!step.send) {
    S.quitArmed = true;
    $('quit').textContent = step.label;
    quitNote(step.note);
    clearTimeout(quitTimer);
    quitTimer = setTimeout(disarmQuit, 8000);
    return;
  }
  clearTimeout(quitTimer);
  S.quitting = true;
  $('quit').disabled = true;
  $('quit').textContent = step.label;
  quitNote(isRunning(S.live) ? 'Stopping the take, then closing Plume.' : '');
  busy(true);
  let answer = null;
  try { answer = await send('quit', {}); } catch (e) { answer = null; }
  busy(false);
  S.quitting = false;
  $('quit').disabled = false;
  if (answer && answer.status === 401) { disarmQuit(); problem(answer); return; }
  if (!answer || !answer.ok) {
    disarmQuit();
    quitNote('Plume did not quit. Try again.');
    return;
  }
  closed(answer.doc ? answer.doc.stopped : null);
}
function closed(stopped) {
  stopAudio();
  setScreen('problem');
  S.closed = true;
  const words = closedWords(stopped);
  $('problem-title').textContent = words.title;
  $('problem-text').textContent = words.text;
  $('problem-reopen').hidden = true;
  $('problem-note').hidden = true;
  $('quit').hidden = true;
  quitNote('');
}

/* ------------------------------------------------------------------ the record */

function paintLine(take, cssW, cssH) {
  const cv = $('terrain'), dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr);
  const ctx = cv.getContext('2d'), points = take.band, n = points.length;
  const cs = getComputedStyle(document.body), x0 = parseFloat(cs.paddingLeft) + 6, x1 = cssW - parseFloat(cs.paddingRight) - 6;
  const axis = { x0: x0, x1: x1, t0: n ? points[0].t_s : 0, t1: n ? points[n - 1].t_s : 0 };
  const xAt = function (t) { return axisX(axis, t); };
  const ground = cssH - 8, scale = Math.min(cssH * 0.34, 130);
  const yOf = function (point) { return ground - point.level * scale; };
  if (!ctx || !n) return { xAt: xAt, yAt: function () { return ground - 40; }, peak: ground - 40, x0: x0, axis: axis };
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const trace = function () {
    ctx.beginPath();
    ctx.moveTo(0, yOf(points[0]));
    points.forEach(function (point, i) {
      const x = xAt(point.t_s), y = yOf(point);
      if (i === 0) { ctx.lineTo(x, y); return; }
      const px = xAt(points[i - 1].t_s), py = yOf(points[i - 1]);
      ctx.quadraticCurveTo((x + px) / 2, py, (x * 0.75 + px * 0.25), (py + y) / 2);
      ctx.lineTo(x, y);
    });
    ctx.lineTo(cssW, yOf(points[n - 1]));
  };
  trace(); ctx.lineTo(cssW, cssH); ctx.lineTo(0, cssH); ctx.closePath();
  ctx.fillStyle = cssVar('--land'); ctx.fill();
  trace(); ctx.strokeStyle = cssVar('--ridge'); ctx.lineWidth = 1; ctx.stroke();
  let peak = cssH;
  points.forEach(function (point) { peak = Math.min(peak, yOf(point)); });
  const yAt = function (t) {
    let best = points[0];
    points.forEach(function (point) { if (point.t_s <= t) best = point; });
    return yOf(best);
  };
  return { xAt: xAt, yAt: yAt, peak: peak, x0: x0, axis: axis };
}

function drawSheet() {
  const take = S.take, r = $('sheet').getBoundingClientRect(), g = paintLine(take, r.width, r.height);
  const wrap = $('events'), list = $('ev-list');
  const had = document.activeElement && document.activeElement.id;
  wrap.textContent = ''; list.textContent = '';
  const phone = window.innerWidth < 600, empty = !take.bars;
  S.axis = !empty && axisSpans(g.axis) ? g.axis : null;
  placePlayhead();
  $('sheet-empty').hidden = !empty;
  $('sheet-empty').textContent = take.unread ? 'This log is too big to draw here.'
    : take.live ? 'Nothing has played yet.' : 'Nothing played in this take.';
  /* On a phone the list is the only control, so it is always open. */
  if (phone) $('ev-more').open = true;
  const hearY = g.peak - 18, top = { plan: hearY - 16, cue: hearY - 40, end: hearY - 64 };
  const evs = take.events.map(function (e) { return Object.assign({ x: g.xAt(e.t_s) }, e); });
  /* A label never moves a line off its true bar. Crowded labels give way, by rank. */
  const rank = { end: 0, cue: 1, plan: 2 }, placed = [], showLabel = {};
  evs.slice().sort(function (a, b) { return rank[a.tier] - rank[b.tier] || a.bar - b.bar; }).forEach(function (e) {
    showLabel[e.id] = placed.every(function (x) { return Math.abs(x - e.x) >= 15; });
    if (showLabel[e.id]) placed.push(e.x);
  });
  /* The hearing line: drawn up to the bar the band came in, and no further. */
  const hl = $('hear-line'), tick = $('hear-tick'), yes = $('hear-yes'), no = $('hear-no');
  const tap = !empty && take.tap_start;
  [hl, tick, yes, no].forEach(function (el) { el.hidden = !tap; });
  if (tap) {
    /* Only a room mic loses the player to the band. On direct input or MIDI the line runs on,
       and on a mic when the band was only in her headphones. */
    const hearsOn = take.route === 'direct' || take.route === 'midi' || take.route === 'headphones';
    const end = take.band_t_s !== null && !hearsOn ? take.band_t_s : take.end_t_s, xEnd = g.xAt(end), xStart = g.xAt(take.start_t_s);
    hl.style.left = xStart + 'px'; hl.style.top = hearY + 'px'; hl.style.width = Math.max(0, xEnd - xStart) + 'px';
    tick.style.left = xEnd + 'px'; tick.style.top = (hearY - 4) + 'px';
    yes.textContent = 'plume can hear';
    no.textContent = "can't hear you from here on";
    yes.style.left = (xStart - 3) + 'px'; yes.style.top = (hearY + 2) + 'px';
    no.style.left = (xEnd + 5) + 'px'; no.style.top = (hearY + 2) + 'px';
    yes.hidden = (xEnd - xStart) < 120;
    no.hidden = take.band_t_s === null || hearsOn;
    /* Never let the label run off a narrow screen. */
    if (!no.hidden && xEnd + 5 + no.offsetWidth > r.width - 4) no.style.left = Math.max(0, r.width - 4 - no.offsetWidth) + 'px';
  }
  /* A hairline stops short of a label's words instead of being drawn through them. */
  const labels = [yes, no].filter(function (el) { return !el.hidden; }).map(function (el) {
    const box = el.getBoundingClientRect();
    return { left: box.left - r.left, right: box.right - r.left, top: box.top - r.top, bottom: box.bottom - r.top };
  });
  const boxes = hitBoxes(evs.map(function (e) { return e.x; }));
  if (!empty) evs.forEach(function (e, i) {
    const box = boxes[i], lineAt = (e.x - box.left) + 'px';
    const base = g.yAt(e.t_s), t = Math.max(2, top[e.tier]);
    const b = document.createElement('button');
    b.type = 'button'; b.id = e.id; b.className = 'hl' + (e.dashed ? ' dash' : '') + (phone ? ' static' : '');
    /* One tab stop for the whole strip. Arrow keys move along it. */
    b.tabIndex = !phone && e.id === S.selected ? 0 : -1;
    if (phone) b.setAttribute('aria-hidden', 'true');
    b.setAttribute('aria-pressed', e.id === S.selected ? 'true' : 'false');
    b.setAttribute('aria-label', e.sentence);
    const height = Math.max(6, base - t);
    lineSpans(t, t + height, e.x, labels).forEach(function (span) {
      const ln = document.createElement('span'); ln.className = 'ln'; ln.style.left = lineAt;
      ln.style.top = (span[0] - t) + 'px'; ln.style.height = (span[1] - span[0]) + 'px';
      b.appendChild(ln);
    });
    if (showLabel[e.id]) {
      const lab = document.createElement('span'); lab.className = 'lab'; lab.style.left = lineAt;
      const num = document.createElement('b'); num.textContent = e.bar;
      lab.appendChild(num); lab.appendChild(document.createTextNode(e.label));
      b.appendChild(lab);
    }
    b.style.left = box.left + 'px'; b.style.width = Math.max(1, box.width) + 'px';
    b.style.top = t + 'px'; b.style.height = height + 'px';
    b.addEventListener('click', function () { selectEvent(e.id); });
    wrap.appendChild(b);
  });
  evs.forEach(function (e) {
    const li = document.createElement('li'), b = document.createElement('button');
    b.type = 'button'; b.id = 'evl-' + e.id; b.setAttribute('aria-pressed', e.id === S.selected ? 'true' : 'false');
    const num = document.createElement('b'); num.textContent = 'bar ' + e.bar;
    b.appendChild(num); b.appendChild(document.createTextNode(e.label));
    b.addEventListener('click', function () {
      selectEvent(e.id);
      $('ev-sentence').scrollIntoView({ block: 'nearest' });
    });
    li.appendChild(b); list.appendChild(li);
  });
  /* A resize rebuilds the marks. Nobody's place on them should be lost for that. */
  if (had && $(had)) $(had).focus({ preventScroll: true });
}
function showRow(row) {
  $('raw-row').textContent = row
    ? JSON.stringify(row, null, 1) + '\n\nOnly fields about what plume did. The full log is decisions.ndjson in the take folder.'
    : S.take && S.take.unread ? 'No row. The log is too big to read here.'
    : S.take && S.take.live ? 'No row yet.' : 'No row. Nothing played.';
}
function selectEvent(id) {
  S.selected = id;
  const e = S.take.events.find(function (x) { return x.id === id; });
  if (!e) return;
  const phone = window.innerWidth < 600;
  document.querySelectorAll('.hl, #ev-list button').forEach(function (b) {
    b.setAttribute('aria-pressed', (b.id === id || b.id === 'evl-' + id) ? 'true' : 'false');
    if (b.classList.contains('hl')) b.tabIndex = !phone && b.id === id ? 0 : -1;
  });
  $('ev-sentence').textContent = e.sentence;
  $('ev-note').textContent = e.note || '';
  showRow(e.row);
}
function drawRoast() {
  const ul = $('roast'); ul.textContent = '';
  $('roast-toggle').textContent = S.roastOn ? 'Turn roast off' : 'Turn roast on';
  const say = function (text) { const li = document.createElement('li'); li.textContent = text; ul.appendChild(li); };
  if (!S.roastOn) { say('Roast off. The log is still there.'); return; }
  if (!S.take.roast.length) { say(S.take.roast_empty); return; }
  S.take.roast.forEach(function (line, i) {
    const li = document.createElement('li');
    li.appendChild(document.createTextNode(line.text));
    const b = document.createElement('button');
    b.type = 'button'; b.id = 'roast-' + i; b.textContent = 'bar ' + line.bar;
    b.addEventListener('click', function () {
      if (line.event) selectEvent(line.event);
      else { $('ev-sentence').textContent = 'Bar ' + line.bar + '. Nothing changed here, but this is the row.'; $('ev-note').textContent = ''; }
      showRow(line.row);
      $('raw').open = true;
    });
    li.appendChild(b); ul.appendChild(li);
  });
}
function titleOf(t) { return t.name || t.folder; }
function refreshHead() {
  const t = S.take;
  $('rec-title').textContent = titleOf(t);
  const bits = metaOf(t);
  if (t.name) bits.unshift(t.folder);
  if (t.bytes) bits.push(fmtSize(t.bytes));
  $('rec-meta').textContent = bits.join('   ');
  const k = $('keep');
  k.classList.toggle('undo', t.kept);
  k.textContent = t.kept ? 'Undo' : 'Keep';
  $('kept-status').hidden = !t.kept;
  drawReplay();
  const ended = endedNote(S.live, t.id);
  $('rec-note').hidden = !ended;
  $('rec-note').textContent = ended;
  drawFilesNote();
  $('keep-panel').hidden = !t.kept;
  if (t.kept) {
    const box = $('take-name');
    if (S.nameFor !== t.id || document.activeElement !== box) {
      box.value = t.name || ''; S.nameFor = t.id; S.nameSent = box.value;
    }
    $('keep-path').textContent = t.where;
  } else { S.nameFor = null; nameSaved(false); }
}
/* The next thing anyone wants after a take. Only on the one that just ended, so reading an old
   one is not an offer to start. */
function drawReplay() {
  $('rec-again').hidden = !(S.screen === 'record' && S.take && S.live.state === 'done' && S.live.take === S.take.id);
}
/* Where the sound is, on the recording's own clock. The player's currentTime is the one place
   this is kept. Until the recording's length is known it cannot be told where to go, so the
   place asked for waits in S.seekTo and is handed over as soon as it can be. */
function soundAt() {
  return S.seekTo !== null ? S.seekTo : $('player').currentTime || 0;
}
/* A take that cannot say how far ahead the band was recorded draws both on one clock. */
function bandAhead() { return S.take && S.take.band_ahead_s || 0; }
/* The line on the chart. It only ever follows soundAt. */
function placePlayhead() {
  const line = $('playhead'), on = !!(S.axis && S.track && S.take);
  line.hidden = !on;
  if (on) line.style.transform = 'translateX(' + axisX(S.axis, takeTime(soundAt(), S.track, bandAhead())) + 'px)';
}
/* The player's own timeupdate comes a few times a second, which stutters. While it plays the
   line is placed on every frame instead, and when it stops so does this. */
function followSound() {
  S.frame = 0;
  placePlayhead();
  if (S.audioOn) S.frame = requestAnimationFrame(followSound);
}
/* A press or a drag on the chart, at x from the chart's left edge. */
function seekToX(x) {
  if (!S.axis || !S.track) return;
  const p = $('player'), known = isFinite(p.duration) && p.duration > 0;
  /* Left of the first bar is everything before it, so that is the start of the recording. */
  const at = x < S.axis.x0 ? 0 : audioTime(axisTime(S.axis, x), S.track, bandAhead(), known ? p.duration : null);
  if (known) { S.seekTo = null; p.currentTime = at; } else S.seekTo = at;
  drawPlayer();
}
function scrubTo(ev) {
  seekToX(ev.clientX - $('sheet').getBoundingClientRect().left);
}
/* One pointer holds the line at a time: S.scrub is that pointer, and no other moves the sound
   or lets go for it. A mouse press is a press at once. A finger may be on its way down the
   page instead, so it holds nothing until it has gone along the chart or lifted where it landed. */
const DRAG_SLOP = 8;
function beginScrub(ev) {
  if (S.scrub || ev.button > 0 || ev.isPrimary === false || !S.axis || !S.track) return;
  S.scrub = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, held: ev.pointerType !== 'touch' };
  if (S.scrub.held) holdLine(ev);
}
function holdLine(ev) {
  S.scrub.held = true;
  $('sheet').classList.toggle('scrub', true);
  scrubTo(ev);
}
function moveScrub(ev) {
  if (!S.scrub || ev.pointerId !== S.scrub.id) return;
  /* No button down means the release happened somewhere it could not be heard. */
  if (ev.buttons === 0) { endScrub(); return; }
  if (S.scrub.held) { scrubTo(ev); return; }
  const dx = Math.abs(ev.clientX - S.scrub.x), dy = Math.abs(ev.clientY - S.scrub.y);
  if (dy >= DRAG_SLOP && dy >= dx) endScrub();
  else if (dx >= DRAG_SLOP) holdLine(ev);
}
function liftScrub(ev) {
  if (!S.scrub || ev.pointerId !== S.scrub.id) return;
  if (!S.scrub.held) scrubTo(ev);
  endScrub();
}
function cancelScrub(ev) {
  if (S.scrub && ev.pointerId === S.scrub.id) endScrub();
}
function endScrub() {
  S.scrub = null;
  $('sheet').classList.toggle('scrub', false);
}
function stopAudio() {
  const p = $('player');
  p.pause();
  p.removeAttribute('src');
  p.load();
  S.audioOn = false; S.seekTo = null;
  stopVideoPreview();
  endScrub();
  $('listen-seek').value = '0';
  $('listen-time').textContent = '';
  $('listen-play').textContent = 'Play';
}
/* Sound starts only from this click. Nothing else in the page sets a source. */
function trackUrl(track) {
  /* An audio element cannot set a header, so the page key goes in the query. */
  return '/api/take/' + encodeURIComponent(S.take.id) + '/audio/' + track + '?k=' + S.csrf;
}
function fmtClock(s) {
  const n = Math.max(0, Math.floor(s || 0));
  return Math.floor(n / 60) + ':' + String(n % 60).padStart(2, '0');
}
function drawPlayer() {
  const p = $('player'), known = isFinite(p.duration) && p.duration > 0;
  $('listen-play').textContent = S.audioOn ? 'Pause' : 'Play';
  if (known) $('listen-seek').value = String(Math.round(1000 * p.currentTime / p.duration));
  $('listen-time').textContent = known ? fmtClock(p.currentTime) + ' / ' + fmtClock(p.duration) : '';
  Object.keys(S.trackButtons).forEach(function (track) {
    S.trackButtons[track].setAttribute('aria-pressed', track === S.track ? 'true' : 'false');
  });
  /* The same caution Show files gives a saved mix, while Together is the one chosen. */
  $('listen-twice').hidden = !(S.track === 'together' && S.take && S.take.band_twice === true);
  placePlayhead();
  if (S.audioOn && !S.frame) S.frame = requestAnimationFrame(followSound);
}
/* Changing what you hear keeps your place, so the three can be compared at one moment. */
function playTrack(track) {
  /* The start is the start of every recording, whichever clock it keeps. */
  const p = $('player'), now = soundAt(), at = now > 0 ? audioTime(takeTime(now, S.track, bandAhead()), track, bandAhead(), null) : 0;
  S.track = track;
  S.seekTo = at || null;
  p.src = trackUrl(track);
  S.audioOn = true;
  p.play().catch(function () { S.audioOn = false; drawPlayer(); });
  drawPlayer();
}
function drawListen() {
  const t = S.take, wrap = $('listen-buttons');
  stopAudio();
  wrap.textContent = '';
  const tracks = (t.together ? ['together'] : []).concat(t.audio);
  $('listen').hidden = !tracks.length;
  const names = { together: 'Together', human: t.recorded_from === 'input' ? 'Your input' : 'Your mic', machine: 'The band' };
  S.track = tracks[0] || null;
  S.trackButtons = {};
  $('listen-twice').textContent = BAND_TWICE;
  tracks.forEach(function (track) {
    const b = document.createElement('button');
    b.type = 'button'; b.id = 'listen-' + track; b.textContent = names[track];
    S.trackButtons[track] = b;
    b.addEventListener('click', function () { playTrack(track); });
    wrap.appendChild(b);
  });
  drawPlayer();
}
function paintPortrait() {
  /* Clearing the queue leaves any unfinished shelf stones blank, so remember that. */
  if (!stonesIdle()) S.shelfDone = false;
  clearStones(); queueStone($('portrait'), S.take.portrait);
}

/* Screens live in the address, so Back and reload work. Only the last request to start counts. */
function showRoute() {
  const route = routeOf(location.hash);
  if (route.name === 'take') openRecord(route.id);
  else if (route.name === 'takes') openShelf();
  else if (route.name === 'live') openLive();
  else if (route.name === 'settings') openSettings(route.section);
  else if (route.name === 'guide') openGuide(route.page);
  else openHome();
}
function goTake(id) {
  S.lastTake = id; S.shelfScroll = window.scrollY;
  history.pushState(null, '', '#/take/' + id);
  openRecord(id);
}
function goShelf() {
  S.homeNote = '';
  if (location.hash !== '#/takes') history.pushState(null, '', '#/takes');
  openShelf();
}
function goHome() {
  if (routeOf(location.hash).name !== 'home') history.pushState(null, '', '#/');
  openHome();
}
function goSettings() {
  S.settingsNote = '';
  if (location.hash !== '#/settings') history.pushState(null, '', '#/settings');
  openSettings();
}
function goConnectors() {
  S.settingsNote = '';
  if (location.hash !== '#/settings/connectors') history.pushState(null, '', '#/settings/connectors');
  openSettings('connectors');
}
function goGuide(page) {
  const where = page ? '#/guide/' + page : '#/guide';
  if (location.hash !== where) history.pushState(null, '', where);
  openGuide(page);
}
function goLive() {
  if (location.hash !== '#/live') history.pushState(null, '', '#/live');
  openLive();
}
/* A screen with nothing to fetch. Leaving a Record still saves what was typed there. */
function arriveAt(name) {
  S.nav += 1;
  busy(false);
  S.moving = true;
  saveName();
  leaveName();
  setScreen(name);
  arrived(null);
  $(name).focus({ preventScroll: true });
}

async function openRecord(id) {
  const turn = ++S.nav;
  busy(true);
  S.moving = true;
  saveName();
  let take;
  try { take = await api('/api/take/' + encodeURIComponent(id)); } catch (err) { if (turn === S.nav) { S.moving = false; problem(err); } return; }
  if (turn !== S.nav) return;
  busy(false);
  leaveName();
  S.take = take;
  setScreen('record');
  arrived(id);
  refreshHead();
  const first = take.events.find(function (e) { return e.tier === 'cue'; })
    || take.events.find(function (e) { return e.label === 'bass and chords'; }) || take.events[0];
  S.selected = first.id;
  drawSheet(); selectEvent(S.selected); drawRoast(); drawListen(); paintPortrait();
  $('record').focus({ preventScroll: true });
  loadVideo(id);
}

/* A response belongs to the take it was sent for, and only the newest of its kind for
   that take counts. By the time one comes back, the page may be showing another take. */
function ticket(turns, id) { turns[id] = (turns[id] || 0) + 1; return turns[id]; }
/* A failed save outlives the screen it failed on, or it could vanish unread: it stays
   through one change of screen, in the words that fit where it now shows. */
function showing(id) { return !S.moving && S.screen === 'record' && S.take && S.take.id === id; }
function keepProblem(id, title, here, away) {
  S.failed = { id: id, here: here, away: away + title + '.', moves: 0 };
  $('keep-error').hidden = false;
  $('keep-error').textContent = showing(id) ? here : S.failed.away;
}
function clearProblem() {
  S.failed = null;
  $('keep-error').hidden = true;
}
function arrived(id) {
  S.moving = false;
  if (!S.failed || S.failed.moves > 0) { clearProblem(); return; }
  S.failed.moves += 1;
  $('keep-error').textContent = S.failed.id === id ? S.failed.here : S.failed.away;
}
async function setKept(kept) {
  const id = S.take.id, title = titleOf(S.take), turn = ticket(S.keepTurn, id), names = S.nameTurn[id];
  clearProblem();
  try {
    const doc = await post('keep', { take: id, kept: kept });
    if (turn !== S.keepTurn[id] || !S.take || S.take.id !== id) return;
    S.take.kept = doc.kept;
    /* A rename sent since then knows the name better than this answer does. */
    if (names === S.nameTurn[id]) S.take.name = doc.name;
    refreshHead();
    if (kept) $('take-name').focus();
  } catch (err) {
    if (turn !== S.keepTurn[id]) return;
    keepProblem(id, title, err.status === 401 ? lostWords(!!S.csrf).text : 'That was not saved. Can plume write in this take\'s folder?', 'Keep was not saved for ');
  }
}
const BAND_TWICE = 'Your mic may have heard the band too, so the band could be in it twice.';
/* The take's folder, in the system's file manager. The bridge is told which take and nothing
   else: it opens that take's own folder, with you and the band saved there as one file. */
function filesWords(doc) {
  if (doc && doc.why === 'theirs') return 'This folder already has a mix.wav that plume can\'t replace. Move or rename it to get a new one.';
  if (doc && doc.why === 'stale') return 'The mix.wav in this folder is an older one, and a new one could not be saved.';
  if (doc && doc.why === 'in_use') return 'mix.wav is open in another program, so it could not be updated. Close it there and try again.';
  if (!doc || doc.mix !== true) return 'No mix was saved for this take. Your recordings are in the folder.';
  if (doc.band_twice === true) return 'Saved as mix.wav. ' + BAND_TWICE;
  return '';
}
/* What Show files had to say, on the take it said it about and nowhere else. */
function drawFilesNote() {
  const words = S.filesNote && S.take && S.filesNote.id === S.take.id ? S.filesNote.text : '';
  $('files-note').hidden = !words;
  $('files-note').textContent = words;
}
async function showFiles() {
  const b = $('show-files'), id = S.take.id, title = titleOf(S.take), where = S.take.where;
  clearProblem();
  S.filesNote = null;
  drawFilesNote();
  b.disabled = true;
  let answer = null;
  try { answer = await send('reveal', { take: id }); } catch (err) { /* said below */ }
  b.disabled = false;
  if (answer && answer.ok) {
    S.filesNote = { id: id, text: filesWords(answer.doc) };
    drawFilesNote();
    return;
  }
  keepProblem(id, title, answer && answer.status === 401 ? lostWords(!!S.csrf).text : 'The folder did not open. It is ' + where, 'The folder did not open for ');
}
/* A video of the take, with the band laid in. The page hands the file to the bridge as it is,
   never its name, and never reads it: the browser streams it from the disk. What happens next
   the bridge says, and video.js puts into words. One video per take is ever under way. */
/* What the bridge last said of each take's video, by take: one take's news never wipes another's. */
function videoFor(id) { return S.videos[id] || null; }
function stopVideoPreview() {
  const p = $('video-player');
  if (!p) return;
  p.pause();
  p.removeAttribute('src');
}
function drawVideo() {
  const here = S.screen === 'record' && S.take, doc = here ? videoFor(S.take.id) : null;
  const twice = !!doc && S.videoTwice && S.take && S.videoTwice.id === S.take.id ? S.videoTwice.where : false;
  const view = videoView(doc, S.dropping, twice);
  $('video').hidden = !view.shown;
  $('video').classList.toggle('dropping', S.dropping);
  $('video-add').disabled = !view.add;
  $('video-add').hidden = view.stop;
  $('video-sound-row').hidden = view.stop && !view.nudge;
  $('video-show').hidden = !view.show;
  $('video-say').hidden = !view.say;
  $('video-say').textContent = view.say;
  $('video-say').classList.toggle('warn', view.warn);
  $('video-bar').hidden = view.bar === null;
  $('video-bar').classList.toggle('busy', view.bar === 'busy');
  $('video-bar-fill').style.transform = typeof view.bar === 'number' ? 'scaleX(' + view.bar + ')' : '';
  $('video-stop').hidden = !view.stop;
  $('video-listen').hidden = !view.listen;
  const was = $('video-nudge').hidden;
  $('video-nudge').hidden = !view.nudge;
  if (view.nudge && was) {
    const slide = $('video-slide');
    slide.min = String(doc.min_s); slide.max = String(doc.max_s); slide.step = String(doc.step_s);
    slide.value = String(doc.start_s);
    $('video-at').textContent = placeWords(doc.start_s);
  }
  if (!view.nudge) stopVideoPreview();
}
function setVideo(id, doc, again) {
  /* Said until the bridge next says where the work has got to. */
  if (again) S.videoTwice = { id: id, where: again };
  else if (S.videoTwice && S.videoTwice.id === id) S.videoTwice = null;
  if (doc) S.videos[id] = doc; else delete S.videos[id];
  if (S.take && S.take.id === id) drawVideo();
  clearTimeout(S.videoTimers[id]);
  if (isWorking(doc)) S.videoTimers[id] = setTimeout(function () { pollVideo(id); }, 700);
}
async function pollVideo(id) {
  if (!showing(id) && S.videoSending !== id) return;
  const turn = ticket(S.videoTurns, id);
  let doc = null;
  try { doc = await api('/api/take/' + encodeURIComponent(id) + '/video'); } catch (err) { /* asked again below */ }
  if (turn !== S.videoTurns[id]) return;
  /* While the file is still on its way, the bridge may not have heard of it yet. */
  if (doc && S.videoSending === id && !isWorking(doc)) doc = null;
  setVideo(id, doc || videoFor(id));
}
async function loadVideo(id) {
  if (S.videoSending === id) { drawVideo(); return; }
  const turn = ticket(S.videoTurns, id);
  drawVideo();
  let doc = null;
  try { doc = await api('/api/take/' + encodeURIComponent(id) + '/video'); } catch (err) { return; }
  if (turn === S.videoTurns[id]) setVideo(id, doc);
}
function videoFailed(id, why) {
  const was = videoFor(id) || {};
  setVideo(id, { state: 'failed', why: why, can: true, ready: was.ready !== false, have: was.have === true, theirs: was.theirs === true, max_bytes: was.max_bytes });
}
async function addVideo(file) {
  if (!file || !S.take) return;
  const id = S.take.id, was = videoFor(id);
  /* One at a time. Doing nothing would leave her wondering whether the second one took. */
  if (was && isWorking(was)) { setVideo(id, was, 'here'); return; }
  if (S.videoSending && was && was.can === true && was.ready === true) { setVideo(id, was, 'elsewhere'); return; }
  if (S.videoSending || !was || was.can !== true || was.ready !== true) return;
  if (was.theirs === true) { videoFailed(id, 'theirs'); return; }
  if (was.max_bytes && file.size > was.max_bytes) { videoFailed(id, 'too_big'); return; }
  const sound = $('video-sound').checked !== false;
  const stop = typeof AbortController === 'function' ? new AbortController() : null;
  S.videoSending = id;
  S.videoAbort = stop;
  ticket(S.videoTurns, id);
  setVideo(id, Object.assign({}, was, { state: 'receiving', progress: 0 }));
  let answer = null, doc = null;
  try {
    /* The file itself is the body. Its name stays here. */
    answer = await fetch('/api/video/' + encodeURIComponent(id) + '?sound=' + (sound ? '1' : '0'), {
      method: 'POST', credentials: 'same-origin', body: file, signal: stop ? stop.signal : undefined,
      headers: { 'Content-Type': 'application/octet-stream', 'X-Plume-Token': S.csrf }
    });
    try { doc = await answer.json(); } catch (e) { /* the status says enough */ }
  } catch (err) { /* stopped, or the bridge went away: said below */ }
  const stopped = stop && stop.signal.aborted;
  S.videoSending = null;
  S.videoAbort = null;
  /* "Still bringing in your other video" is over: on whichever take it was said, it goes. */
  if (S.videoTwice && S.videoTwice.where === 'elsewhere') { S.videoTwice = null; drawVideo(); }
  ticket(S.videoTurns, id);
  if (stopped) { loadVideo(id); return; }
  if (answer && answer.ok && doc) { setVideo(id, doc); return; }
  videoFailed(id, answer && answer.status === 401 ? 'lost' : doc && doc.why || 'failed');
}
async function videoOp(op, body) {
  const id = body.take;
  ticket(S.videoTurns, id);
  let answer = null;
  try { answer = await send(op, body); } catch (err) { /* said below */ }
  ticket(S.videoTurns, id);
  if (answer && answer.ok && answer.doc) { setVideo(id, answer.doc); return; }
  videoFailed(id, answer && answer.status === 401 ? 'lost' : answer && answer.doc && answer.doc.why || 'failed');
}
function stopVideo() {
  const id = S.take.id, was = videoFor(id);
  /* Asked once is enough: the page says it heard, and a second press sends nothing. */
  if (was && was.state === 'stopping') return;
  if (S.videoSending === id && S.videoAbort) S.videoAbort.abort();
  setVideo(id, Object.assign({}, was, { state: 'stopping', progress: null }));
  videoOp('video/cancel', { take: id });
}
function saveVideo() {
  const at = Number($('video-slide').value);
  stopVideoPreview();
  videoOp('video/place', { take: S.take.id, start_s: at, sound: $('video-sound').checked !== false });
}
/* Sound starts only from this click, and it is a few seconds long. */
function listenVideo() {
  const p = $('video-player'), at = Number($('video-slide').value);
  $('player').pause();
  p.src = '/api/take/' + encodeURIComponent(S.take.id) + '/video/preview?at=' + at.toFixed(3) + '&k=' + S.csrf;
  p.play().catch(function () { /* nothing to say: the button is still there */ });
}
async function showVideo() {
  const id = S.take.id, title = titleOf(S.take), where = S.take.where;
  clearProblem();
  let answer = null;
  try { answer = await send('video/show', { take: id }); } catch (err) { /* said below */ }
  if (answer && answer.ok) return;
  if (answer && answer.status === 404) { loadVideo(id); return; }
  keepProblem(id, title, answer && answer.status === 401 ? lostWords(!!S.csrf).text : 'The folder did not open. It is ' + where, 'The folder did not open for ');
}
function hasFiles(ev) {
  const types = ev && ev.dataTransfer && ev.dataTransfer.types;
  return !!types && Array.prototype.indexOf.call(types, 'Files') >= 0;
}
function videoDrag(ev, over) {
  if (S.screen !== 'record' || !hasFiles(ev)) return;
  /* Always, on this screen: a file let go anywhere must never replace the page. */
  ev.preventDefault();
  if (S.dropping !== over) { S.dropping = over; drawVideo(); }
}
function videoDrop(ev) {
  if (S.screen !== 'record' || !hasFiles(ev)) return;
  ev.preventDefault();
  S.dropping = false;
  drawVideo();
  addVideo(ev.dataTransfer.files && ev.dataTransfer.files[0]);
}
/* A quiet word beside the box once the name is on disk. Typing again or leaving the take clears it. */
function nameSaved(on) {
  $('name-saved').textContent = on ? 'Saved' : '';
  $('name-saved').hidden = !on;
}
async function rename(id, name) {
  const title = titleOf(S.take), turn = ticket(S.nameTurn, id);
  clearProblem();
  nameSaved(false);
  try {
    const doc = await post('rename', { take: id, name: name });
    if (turn === S.nameTurn[id]) renamedOnShelf(id, doc.name);
    if (turn !== S.nameTurn[id] || !S.take || S.take.id !== id) return;
    S.take.name = doc.name;
    refreshHead();
    /* Only beside the words that were saved: anything typed since is not on disk yet. The
       bridge trims the name, and an unfocused box has just been redrawn with the trimmed one. */
    const shown = $('take-name').value;
    if (showing(id) && S.nameFor === id && (shown === name || shown === doc.name)) nameSaved(true);
  } catch (err) {
    if (turn !== S.nameTurn[id]) return;
    keepProblem(id, title, 'That name was not saved.', 'The name was not saved for ');
  }
}
/* The name box holds words for one take: S.nameFor. A change event can fire after the
   page has moved on, so nothing here asks which take is showing now. */
function saveName() {
  const box = $('take-name');
  if (!S.nameFor || box.value === S.nameSent) return;
  S.nameSent = box.value;
  rename(S.nameFor, box.value);
}
function leaveName() {
  saveName();
  nameSaved(false);
  S.nameFor = null;
  $('take-name').value = '';
}

/* ------------------------------------------------------------------- the shelf */

function shelfName(t) { return titleOf(t) + (t.kept ? ', kept' : ''); }
function buildShelf(doc) {
  const g = $('shelf-grid');
  g.textContent = '';
  clearStones();
  $('shelf-empty').hidden = doc.takes.length > 0;
  $('shelf-how').hidden = doc.takes.length === 0;
  doc.takes.forEach(function (t) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'shelf-take'; b.id = 'shelf-' + t.id;
    const c = document.createElement('canvas'); c.width = 320; c.height = 360;
    const name = document.createElement('span'); name.className = 't'; name.id = 'shelf-name-' + t.id;
    name.textContent = shelfName(t);
    const m = document.createElement('span'); m.className = 'm';
    /* The key and style have a line of their own, so they do not run into the tempo. */
    const meta = metaOf(t), line = t.key || t.style ? meta.shift() : '';
    m.textContent = [fmtDate(t.started_at), line, meta.concat([t.bytes ? fmtSize(t.bytes) : '']).filter(Boolean).join(' \u00b7 ')]
      .filter(Boolean).join('\n');
    b.appendChild(c); b.appendChild(name); b.appendChild(m);
    b.addEventListener('click', function () { goTake(t.id); });
    g.appendChild(b);
    queueStone(c, t.portrait);
  });
  S.shelfTakes = doc.takes;
  S.shelfDone = true;
}
/* A rename can be answered after the shelf was asked for, so that answer knows better. */
function renamedOnShelf(id, name) {
  S.newNames[id] = name;
  const t = S.shelfTakes.find(function (x) { return x.id === id; });
  const shown = $('shelf-name-' + id);
  if (t) t.name = name;
  if (!t || !shown) return;
  shown.textContent = shelfName(t);
  S.shelfKey = JSON.stringify(S.shelfTakes) + currentTheme();
}
async function openShelf() {
  const turn = ++S.nav;
  busy(true);
  S.moving = true;
  saveName();
  S.newNames = {};
  let doc;
  try { doc = await api('/api/takes'); } catch (err) { if (turn === S.nav) { S.moving = false; problem(err); } return; }
  if (turn !== S.nav) return;
  doc.takes.forEach(function (t) { if (t.id in S.newNames) t.name = S.newNames[t.id]; });
  busy(false);
  leaveName();
  setScreen('shelf');
  arrived(null);
  /* Coming back to the same shelf repaints nothing and returns to where you were. */
  const key = JSON.stringify(doc.takes) + currentTheme();
  if (key !== S.shelfKey || !S.shelfDone) { buildShelf(doc); S.shelfKey = key; }
  const back = S.lastTake && $('shelf-' + S.lastTake);
  if (back) { window.scrollTo(0, S.shelfScroll); back.focus({ preventScroll: true }); }
  else $('shelf').focus({ preventScroll: true });
}
/* A new light changes the paint and nothing else: not the focus, not the scroll. */
function repaintShelf() {
  clearStones();
  S.shelfTakes.forEach(function (t) {
    const b = $('shelf-' + t.id), c = b && b.querySelector('canvas');
    if (c) queueStone(c, t.portrait, true);
  });
  S.shelfDone = true;
  S.shelfKey = JSON.stringify(S.shelfTakes) + currentTheme();
}

/* ---------------------------------------------------------------- home and settings */

function chosenDevice() {
  if (!S.home) return null;
  const id = S.form.device || S.home.device;
  return S.home.devices.find(function (d) { return d.id === id; }) || null;
}
/* What the bridge has saved, as of its last answer. The page keeps no tick of its own: one left
   here would outlast the gear it was true of. */
function hearOn() {
  if (!S.home) return false;
  const device = chosenDevice();
  return !!(device ? device.hear_me : S.home.hear_me && S.home.hear_me.default);
}
function channelNow() {
  if (S.form.channel !== null) return S.form.channel;
  const device = chosenDevice();
  return (device && device.channel) || 1;
}
function drawOptions(select, options, value) {
  select.textContent = '';
  options.forEach(function (o) {
    const el = document.createElement('option');
    el.value = o.value; el.textContent = o.label;
    select.appendChild(el);
  });
  select.value = value;
}
/* Where the chosen input's sound goes, as saved, or null for its own. */
function outputSaved() {
  const device = chosenDevice();
  return (device ? device : S.home || {}).output || null;
}
function outputName() {
  const saved = outputSaved();
  if (!saved) return '';
  const found = S.home.outputs.find(function (o) { return o.id === saved; });
  return found ? found.name : 'an output that has gone';
}
function outputProblem() {
  const device = chosenDevice();
  return (device ? device : S.home || {}).output_problem || '';
}
function drawOutput() {
  const doc = S.home, device = chosenDevice(), saved = outputSaved();
  const direct = !!device && device.mode === 'direct';
  /* Sent to her own outs, this is the same as not choosing, so it is not offered twice. */
  const others = doc.outputs.filter(function (o) { return !(direct && o.id === device.id); });
  const options = [{ value: '', label: direct ? 'Same as input' : 'System output' }]
    .concat(others.map(function (o) { return { value: o.id, label: o.name }; }));
  if (saved && !others.some(function (o) { return o.id === saved; })) options.push({ value: saved, label: 'Not plugged in' });
  drawOptions($('set-output'), options, saved || '');
  $('set-output').hidden = $('output-label').hidden = options.length < 2;
  const problem = outputProblem(), note = $('output-note');
  note.hidden = !problem && !saved;
  note.textContent = problem || WIRELESS_LINE;
  note.classList.toggle('warn', !!problem);
}
function drawSettings() {
  const doc = S.home;
  if (!doc) return;
  /* Which Plume this is, so a problem can be written up with it. */
  $('settings-version').hidden = !doc.version;
  $('settings-version').textContent = doc.version ? 'Plume ' + doc.version : '';
  /* A device that went away falls back to the default rather than to nothing. */
  if (S.form.device && !doc.devices.some(function (d) { return d.id === S.form.device; })) { S.form.device = null; S.form.channel = null; }
  const device = chosenDevice(), most = device ? device.inputs : 1;
  if (S.form.channel > most) S.form.channel = null;
  const devices = doc.devices.map(function (d) {
    return { value: d.id, label: d.name + (d.mode === 'room' ? ' (room mic)' : '') };
  });
  if (!doc.device) devices.unshift({ value: '', label: 'System default (room mic)' });
  drawOptions($('set-device'), devices, device ? device.id : '');
  const channels = [];
  for (let n = 1; n <= most; n++) channels.push({ value: String(n), label: String(n) });
  drawOptions($('set-channel'), channels, String(channelNow()));
  $('set-channel').hidden = $('channel-label').hidden = most < 2;
  drawStyle();
  drawInstrument();
  $('set-folder').textContent = doc.folder;
  drawOutput();
  drawHear();
  drawMidi();
  drawSummary();
}
/* Whether she has said the band is only in her headphones, for the input and output chosen now. */
function bandInPhones() {
  const device = chosenDevice();
  return !!S.home && !!(device ? device.band_in_headphones : S.home.band_in_headphones);
}
function drawHear() {
  /* Any input, once a person says headphones are on: ticking this says so, to the bridge, there
     and then. Plume cannot tell headphones from speakers, and the bridge refuses it without that yes. */
  const device = chosenDevice(), on = hearOn(), elsewhere = !!outputSaved();
  const direct = !!device && device.mode === 'direct', gone = !!outputProblem();
  $('hear-row').hidden = !S.home || elsewhere;
  $('hear-words').hidden = !S.home || !on || elsewhere;
  $('hear-me').checked = on;
  $('hear-direct').hidden = !direct;
  $('hear-direct').textContent = DIRECT_LINE;
  $('hear-delay').textContent = delayLine(device && device.reported_ms);
  drawSound();
  /* On another output a yes about headphones means nothing. An instrument takes its own opt-in. */
  const offer = elsewhere && direct && !gone, sends = offer && device.send_channel === channelNow();
  $('send-row').hidden = !offer;
  $('send-me').checked = sends;
  $('send-words').hidden = !offer;
  $('send-words').textContent = SEND_LINE;
  $('room-output').hidden = !(elsewhere && !direct);
  $('room-output').textContent = bandInPhones() ? PHONES_OUTPUT_LINE : ROOM_OUTPUT_LINE;
}
/* Her sound on Hear me. Kept by this browser, and sent with Start only while Hear me is on. */
function soundNow() { return load('plume-sound') || 'off'; }
function drawSound() {
  const sounds = (S.home && S.home.sounds) || [];
  $('sound-more').hidden = !sounds.length;
  const now = sounds.some(function (o) { return o.id === soundNow(); }) ? soundNow() : 'off';
  drawOptions($('set-sound'), sounds.map(function (o) { return { value: o.id, label: o.label }; }), now);
}
async function sendHear(on) {
  const box = $('hear-me'), note = $('hear-note'), asked = chosenDevice(), body = { step: 'hear_me', answer: on ? 'on' : 'off' };
  if (asked) body.device = asked.id;
  box.disabled = true;
  note.hidden = true;
  /* A look at the bridge asked before this answer knows less than it does. */
  S.homeTurn += 1;
  let answer = null;
  try { answer = await send('setup/answer', body); } catch (err) { /* said below */ }
  box.disabled = false;
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) {
    const device = asked && S.home.devices.find(function (d) { return d.id === asked.id; });
    if (device) device.hear_me = answer.doc.hear_me;
    else if (S.home.hear_me) S.home.hear_me.default = answer.doc.hear_me;
  } else {
    note.hidden = false;
    note.textContent = (answer && answer.doc && answer.doc.error) || 'That did not reach Plume.';
  }
  drawHear();
}
/* The output and the opt-in are saved as they change, so a reload or a new page finds them. */
async function sendOutput(value) {
  const select = $('set-output'), asked = chosenDevice(), body = { step: 'output', answer: value || 'same' };
  if (asked) body.device = asked.id;
  select.disabled = true;
  $('hear-note').hidden = true;
  S.homeTurn += 1;
  let answer = null;
  try { answer = await send('setup/answer', body); } catch (err) { /* said below */ }
  select.disabled = false;
  if (settingsAnswerLeft(answer)) return;
  if (answer && answer.ok) {
    const holder = asked ? S.home.devices.find(function (d) { return d.id === asked.id; }) : S.home;
    if (holder) { holder.output = answer.doc.output || null; holder.output_problem = null; holder.send_channel = null; }
  } else showSettingsNote((answer && answer.doc && answer.doc.error) || 'That did not reach Plume.');
  drawOutput();
  drawHear();
  drawSummary();
}
async function sendSend(on) {
  const box = $('send-me'), asked = chosenDevice(), channel = channelNow();
  const body = { step: 'send', answer: on ? 'on' : 'off', channel: channel };
  if (asked) body.device = asked.id;
  box.disabled = true;
  S.homeTurn += 1;
  let answer = null;
  try { answer = await send('setup/answer', body); } catch (err) { /* said below */ }
  box.disabled = false;
  if (settingsAnswerLeft(answer)) return;
  if (answer && answer.ok) {
    const device = asked && S.home.devices.find(function (d) { return d.id === asked.id; });
    if (device) device.send_channel = on ? channel : null;
  } else showSettingsNote((answer && answer.doc && answer.doc.error) || 'That did not reach Plume.');
  drawHear();
}
/* A lost page key, or a take started since: then there is nothing here to redraw. */
function settingsAnswerLeft(answer) {
  if (answer && answer.status === 401) { problem(answer); return true; }
  if (answer && answer.status === 409 && answer.doc && answer.doc.live) { applyLive(answer.doc.live); return true; }
  return false;
}
function showSettingsNote(words) {
  S.settingsNote = words;
  drawSettingsNote();
}
function drawSettingsNote() {
  let note = S.settingsNote || (S.home && S.home.problem) || '';
  /* The Output choice already says this, right where it can be fixed. */
  if (note === outputProblem()) note = '';
  $('settings-note').hidden = !note;
  $('settings-note').textContent = note;
}
function drawSummary() {
  /* The style is not repeated here: its own control says it, just above. */
  if (!S.home) return;
  const line = routeLine(chosenDevice(), channelNow(), $('set-key').value.trim(), '', outputName(), bandInPhones());
  /* Said at home too, so a band muted for a DAW is never a surprise. */
  const midi = midiOn() ? dawGear(midiDoc().choice, dawChosen()) : '';
  $('home-gear').textContent = line + midi;
}
/* What she plays, if she wants to say: saved as it changes, like the DAW choice, and never sent
   with Start, so it is never a step before playing. Not set is the default and changes nothing. */
function drawInstrument() {
  const doc = S.home;
  if (!doc) return;
  const options = [{ value: '', label: 'Not set' }].concat((doc.instruments || []).map(function (c) {
    return { value: c.id, label: c.label };
  }));
  drawOptions($('set-instrument'), options, doc.instrument || '');
}
async function sendInstrument(value) {
  const select = $('set-instrument');
  select.disabled = true;
  S.settingsNote = '';
  let answer = null;
  try { answer = await send('instrument', { instrument: value }); } catch (err) { /* said below */ }
  select.disabled = false;
  if (settingsAnswerLeft(answer)) return;
  if (answer && answer.ok) { if (S.home) S.home.instrument = answer.doc.instrument || null; }
  else S.settingsNote = (answer && answer.doc && answer.doc.error) || 'That did not reach Plume. If it has closed, open it again.';
  drawInstrument();
  drawSettingsNote();
}
/* The band through a DAW, as MIDI. A saved choice of three words, kept by the bridge like the
   style and never sent with Start, so nothing here can become a port name. Off unless she says. */
const MIDI_LINE = 'Plume makes a MIDI port called plume. Choose it as a MIDI input in your DAW: each part of the band has its own channel.';
function midiDoc() { return (S.home && S.home.midi) || { choice: 'off', problem: null }; }
function midiOn() { const doc = midiDoc(); return !doc.problem && doc.choice !== 'off'; }
function drawMidi() {
  const doc = midiDoc(), on = midiOn();
  $('midi-more').hidden = !S.home;
  $('midi-row').hidden = !!doc.problem;
  $('midi-out').checked = on;
  $('midi-only-row').hidden = !on;
  $('midi-only').checked = on && doc.choice === 'only';
  $('midi-only-words').hidden = !on;
  /* band.mid comes only from a take whose band went out as MIDI. */
  $('daw-band-mid').hidden = !on;
  $('midi-words').textContent = doc.problem || MIDI_LINE;
  /* Once she has said which DAW, its steps say this already, more exactly. */
  $('midi-words').hidden = !doc.problem && !!dawChosen();
  $('daw-state').textContent = dawState(on, doc.problem, dawChosen());
  drawDaw();
}
/* Which DAW she uses, asked first in the DAW connector. Kept in this browser only: it changes
   the words shown here, never what a take does. */
function dawChosen() { const daw = dawOf(S.daw || load('plume-daw')); return daw ? daw.id : null; }
function drawDaw() {
  const daw = dawOf(dawChosen());
  ['ableton', 'logic', 'other'].forEach(function (id) { $('daw-' + id).setAttribute('aria-pressed', String(!!daw && daw.id === id)); });
  $('daw-guide').hidden = !daw;
  const steps = $('daw-steps');
  steps.textContent = '';
  if (!daw) return;
  daw.steps.forEach(function (words) { const li = document.createElement('li'); li.textContent = words; steps.appendChild(li); });
  $('daw-lead').textContent = daw.lead;
  $('daw-untried').textContent = daw.untried;
  $('daw-gaps').textContent = dawGaps(daw.id).join(' ');
}
/* Settings gives way to a running take, so the DAW steps a take needs are on its screen too. */
function drawLiveDaw() {
  const during = midiOn() ? dawDuring(dawChosen()) : null, list = $('live-daw-steps');
  $('live-daw').hidden = !during;
  list.textContent = '';
  if (!during) return;
  $('live-daw-title').textContent = during.title;
  list.setAttribute('start', String(during.start));
  during.steps.forEach(function (words) { const li = document.createElement('li'); li.textContent = words; list.appendChild(li); });
}
function pickDaw(id) {
  S.daw = id;
  save('plume-daw', id);
  drawMidi();
  drawSummary();
}
/* The agent's message, ready to paste. Copying is the only thing this does. */
async function copyAgentMessage() {
  const note = $('agent-copy-note');
  let copied = false;
  try { await navigator.clipboard.writeText(AGENT_MESSAGE); copied = true; } catch (e) { /* said below */ }
  if (!copied) $('agent-show').open = true;
  note.textContent = copied ? 'Copied. Paste it into your agent.' : 'Select the message below and copy it.';
}
function drawConnectorWords() {
  $('daw-channels').textContent = CHANNELS_LINE;
  $('midi-only-words').textContent = MUTE_LINE;
  $('daw-band-mid').textContent = BAND_MID_LINE;
  $('agent-message').textContent = AGENT_MESSAGE;
  const asks = $('agent-asks');
  asks.textContent = '';
  AGENT_ASKS.forEach(function (words) { const li = document.createElement('li'); li.textContent = '\u201C' + words + '\u201D'; asks.appendChild(li); });
}
function midiChoice() { return !$('midi-out').checked ? 'off' : ($('midi-only').checked ? 'only' : 'out'); }
async function sendMidi(choice) {
  const boxes = [$('midi-out'), $('midi-only')], note = $('midi-note');
  boxes.forEach(function (box) { box.disabled = true; });
  note.hidden = true;
  S.homeTurn += 1;
  let answer = null;
  try { answer = await send('midi', { midi: choice }); } catch (err) { /* said below */ }
  boxes.forEach(function (box) { box.disabled = false; });
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) { if (S.home) S.home.midi = { ...midiDoc(), choice: answer.doc.midi }; }
  /* The bridge found it cannot be had here: say why in place of the boxes. */
  else if (answer && answer.status === 409 && answer.doc && answer.doc.error && S.home) S.home.midi = { ...midiDoc(), problem: answer.doc.error };
  else {
    note.hidden = false;
    note.textContent = (answer && answer.doc && answer.doc.error) || 'That did not reach Plume.';
  }
  drawMidi();
  drawSummary();
}
/* The style beside Start: what she chose last, as the bridge remembers it, or Let plume guess. */
function drawStyle() {
  const doc = S.home;
  if (!doc) return;
  const options = [{ value: '', label: 'Let plume guess' }].concat((doc.styles || []).map(function (id) {
    return { value: id, label: styleName(id) };
  }));
  drawOptions($('home-style'), options, doc.style || '');
}
/* Saved as it changes, so the next Start, a reload or another day finds it. */
async function sendStyle(value) {
  const select = $('home-style');
  select.disabled = true;
  S.homeNote = '';
  S.homeTurn += 1;
  let answer = null;
  try { answer = await send('style', { style: value }); } catch (err) { /* said below */ }
  select.disabled = false;
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) { if (S.home) S.home.style = answer.doc.style || null; }
  else S.homeNote = (answer && answer.doc && answer.doc.error) || 'That did not reach Plume. If it has closed, open it again.';
  drawStyle();
  drawHomeState();
}
/* A terminal's take is the only thing that takes Start's place. */
function drawHomeState() {
  const there = S.live.state === 'elsewhere';
  $('start').hidden = there;
  $('home-elsewhere').hidden = !there;
  $('home-gear').hidden = there;
  /* Until home has loaded the page does not know her saved style, so it shows none rather than a wrong one. */
  $('home-style-row').hidden = there || !S.home;
  if (there) {
    $('elsewhere-text').textContent = S.live.message;
    $('elsewhere-stop').disabled = !!S.live.stopping;
    $('elsewhere-stop').textContent = S.live.stopping ? 'Stopping' : 'Stop it';
  }
  const note = there ? '' : S.homeNote || (S.home && S.home.problem) || '';
  $('home-note').hidden = !note;
  $('home-note').textContent = note;
}
async function loadHome() {
  const turn = ++S.homeTurn;
  let doc;
  /* Start does not need this: with nothing chosen the bridge makes the same choice itself. */
  try { doc = await api('/api/home'); } catch (err) { if (turn === S.homeTurn && err.status === 401) problem(err); return; }
  if (turn !== S.homeTurn) return;
  S.home = doc;
  drawSettings();
  drawHomeState();
  drawSettingsNote();
}
/* Plume's own stone. These are the numbers of the first take it was carved from. */
const HOME_STONE = { seed: 12034, height: 0.8137, lean: 0.2, cut: 0.2326, minor: false, nicks: 0 };
function paintHomeStone() {
  if (!stonesIdle()) S.shelfDone = false;
  clearStones(); queueStone($('home-stone'), HOME_STONE, true);
}
function openHome() {
  if (isRunning(S.live)) { history.replaceState(null, '', '#/live'); openLive(); return; }
  /* Setup is only ever reached by a click, never by reload, Back or Forward. */
  if (location.hash === '#/setup') history.replaceState(null, '', '#/');
  arriveAt('home');
  drawSettings();
  drawHomeState();
  loadHome();
  paintHomeStone();
}
/* Only ever by asking: nothing here opens a device, and a take that is running keeps what it was
   started with, so while one runs this is the take's screen instead. */
function openSettings(section) {
  if (isRunning(S.live)) { history.replaceState(null, '', '#/live'); openLive(); return; }
  arriveAt('settings');
  drawSettings();
  drawSettingsNote();
  /* Connectors is a part of Settings with an address of its own, so home can point at it. */
  const toConnectors = section === 'connectors', unsettled = !S.home;
  /* Keyboard focus goes there too, so the next Tab is inside Connectors, not back at the top. */
  if (toConnectors) { $('connectors').scrollIntoView({ block: 'start' }); $('connectors').focus({ preventScroll: true }); }
  /* A device plugged in since the page opened shows up here. Before the first answer the DAW
     row is hidden, so the section moves once it comes: it is scrolled to again then. */
  loadHome().then(function () {
    if (toConnectors && unsettled && S.home && S.screen === 'settings' && location.hash === '#/settings/connectors') $('connectors').scrollIntoView({ block: 'start' });
  });
}
/* ---------------------------------------------------------------------- the guide */

/* The words come from the bridge once, and each page is drawn from them the same way every
   time. A link inside a page only ever goes to one of the page's own screens. */
async function openGuide(page) {
  arriveAt('guide');
  const turn = S.nav;
  if (!S.guide) {
    let doc;
    try { doc = await api('/api/guide'); } catch (err) {
      if (turn !== S.nav) return;
      if (err.status === 401) { problem(err); return; }
      $('guide-pages').textContent = '';
      $('guide-next').textContent = '';
      $('guide-body').textContent = 'The guide did not load. If Plume has closed, open it again.';
      return;
    }
    if (turn !== S.nav) return;
    S.guide = doc.pages.map(function (p) { const blocks = parseGuide(p.text); return { id: p.id, blocks: blocks, title: pageTitle(blocks) }; });
  }
  drawGuide(page);
}
function followGuideLink(href) {
  history.pushState(null, '', href);
  showRoute();
}
function guideLink(page, words) {
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'textlink'; b.textContent = words;
  b.addEventListener('click', function () { goGuide(page.id); });
  return b;
}
function drawGuide(id) {
  const pages = S.guide, at = Math.max(0, pages.findIndex(function (p) { return p.id === id; })), page = pages[at];
  const nav = $('guide-pages');
  nav.textContent = '';
  pages.forEach(function (p) {
    const b = guideLink(p, p.title);
    if (p === page) b.setAttribute('aria-current', 'page');
    nav.appendChild(b);
  });
  renderGuide($('guide-body'), page.blocks, followGuideLink);
  const next = $('guide-next');
  next.textContent = '';
  if (pages[at + 1]) next.appendChild(guideLink(pages[at + 1], 'Next: ' + pages[at + 1].title));
}

/* Only what was decided here, so what setup learned is not overruled by a page that never
   changed it, and the device setup just heard, so the bridge does not choose again. It checks
   every field again, and a device that has gone is refused rather than swapped for another. */
function startBody(heard) {
  const body = {}, key = $('set-key').value.trim(), style = $('home-style').value;
  if (key) body.key = key;
  /* Always said once the choice is shown: "" is Let plume guess. Before that the bridge uses the saved one. */
  if (S.home) body.style = style;
  const shown = S.home ? chosenDevice() : null, changed = S.form.channel !== null;
  const device = S.form.device ? shown && shown.id : heard || (changed && shown ? shown.id : null);
  if (device) body.device = device;
  /* The rows here are from before setup heard her, so only a channel she changed is sent. */
  if (changed && shown && shown.id === device) body.channel = S.form.channel;
  if (hearOn() && soundNow() !== 'off') body.sound = soundNow();
  /* Which DAW, so the bridge can make Live record. Only said while the band goes out as MIDI. */
  const daw = midiOn() ? dawChosen() : null;
  if (daw) body.daw = daw;
  return body;
}
/* inSettings: the message is about something chosen there, so it is said where it can be fixed. */
function backHome(message, inSettings) {
  S.following = false;
  S.homeNote = inSettings ? '' : message || '';
  S.settingsNote = inSettings ? message || '' : '';
  history.replaceState(null, '', inSettings ? '#/settings' : '#/');
  if (inSettings) openSettings();
  else openHome();
}
/* The page goes to the live view straight away. Listing devices can take seconds, and Stop
   has to be there during them. */
async function startTake(heard) {
  if (S.starting || isRunning(S.live)) return;
  S.starting = true;
  S.stopSent = false; S.stopPending = false;
  S.liveTurn += 1;
  S.homeNote = '';
  S.following = true;
  S.live = { state: 'starting' };
  S.ending = NO_ENDING;
  $('cue-note').textContent = '';
  /* Back from a take goes home, not to a step that is over. */
  if (location.hash === '#/setup') history.replaceState(null, '', '#/live');
  goLive();
  let answer = null;
  try { answer = await send('start', startBody(heard)); } catch (err) { /* said below */ }
  S.starting = false;
  S.liveTurn += 1;
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) applyLive(answer.doc);
  else if (answer && answer.status === 409 && answer.doc && answer.doc.live) applyLive(answer.doc.live);
  else {
    /* Nothing started, as far as this page knows. The next look at the bridge corrects that. */
    S.live = { state: 'idle' };
    if (!answer) backHome('This page could not reach Plume. If it has closed, open it again.');
    else if (answer.status === 400 && answer.doc && answer.doc.field === 'style') { drawStyle(); backHome(answer.doc.error); }
    else if (answer.status === 400 && answer.doc && answer.doc.error) backHome(answer.doc.error, true);
    /* The bridge's own words, such as an update that needs Plume opened again. */
    else if (answer.status === 409 && answer.doc && answer.doc.error) backHome(answer.doc.error);
    else backHome('The take did not start.');
    return;
  }
  if (S.stopPending && isRunning(S.live)) { S.stopPending = false; S.stopSent = false; stopTake(); }
  pollSoon();
}

/* ---------------------------------------------------------------- the first press */

/* A press of Start asks the bridge how far this device has got. With everything known that is
   the count, and the band. The click is the consent for the short listen, and for nothing else:
   a reload or Back never comes here. */
async function pressStart() {
  if (S.starting || isRunning(S.live) || S.screen === 'setup') return;
  const turn = ++S.setupTurn;
  S.homeNote = '';
  S.setup = null;
  S.listening = S.answering = false;
  const seen = chosenDevice();
  S.setupShown = S.home ? { device: seen ? seen.id : null, output: outputSaved(), direct: !!seen && seen.mode === 'direct' } : null;
  if (location.hash !== '#/setup') history.pushState(null, '', '#/setup');
  arriveAt('setup');
  drawSetup();
  let doc;
  try {
    doc = await api('/api/setup' + (S.form.device ? '?device=' + encodeURIComponent(S.form.device) : ''));
  } catch (err) {
    if (turn !== S.setupTurn) return;
    if (err.status === 401) problem(err);
    else startTake();
    return;
  }
  if (turn !== S.setupTurn) return;
  if (!doc.done && doc.step === 'listen') { S.setup = doc; setupListen(); return; }
  followSetup(doc);
}
function followSetup(doc) {
  S.listening = S.answering = false;
  if (askAboutOutput(doc)) return;
  S.setup = doc;
  if (doc.done) startTake(doc.device);
  else drawSetup();
}
/* Nothing plays while this is asked: she is told where the band would go first. */
function askAboutOutput(doc) {
  const moved = movedOutput(S.setupShown, doc, S.home && S.home.outputs);
  if (!moved) return false;
  S.setup = Object.assign(moved, { then: doc });
  drawSetup();
  return true;
}
/* What home said is settled once the answer is saved, for this input, and not before. The next
   press of Start reads what home knows, so it has to hear the answer too, or it would ask again
   after each take. An answer that did not save keeps the question, because Start anyway would
   start on the input she was heard on and leave out what she just said. */
async function answerMoved(answer) {
  const asked = S.setup, then = asked.then, turn = S.setupTurn;
  const wanted = answer === 'yes' ? asked.output : asked.otherwise;
  const settled = { device: then.device, output: wanted, direct: then.mode === 'direct' };
  if (wanted === (then.output || null)) { S.setupShown = settled; loadHome(); followSetup(then); return; }
  S.answering = true;
  Array.from($('setup-choices').children).forEach(setOff);
  let reply = null;
  try { reply = await send('setup/answer', { step: 'output', answer: wanted || 'same', device: then.device }); } catch (err) { /* said below */ }
  if (reply && reply.ok) loadHome();
  if (turn !== S.setupTurn) return;
  S.answering = false;
  if (reply && reply.ok) { S.setupShown = settled; followSetup(then.step === 'listen' ? then : reply.doc); return; }
  if (reply && reply.status === 400 && reply.doc && reply.doc.error) { backHome(reply.doc.error, true); return; }
  if (reply && (reply.status === 401 || (reply.status === 409 && reply.doc && reply.doc.live))) { settleSetup(reply); return; }
  S.setup = Object.assign({}, asked, { note: (reply && reply.doc && reply.doc.error) || 'That did not reach Plume. Try again.' });
  drawSetup();
}
function pickedName() {
  const device = S.form.device && chosenDevice();
  return device ? device.name : '';
}
function drawSetup() {
  const known = S.home && !S.form.device ? S.home.setup : null;
  const view = S.setup || S.listening
    ? setupView(S.setup, S.listening, pickedName(), S.listenSlow)
    : { line: askingLine(known), more: '', note: null, choices: [], others: [], listening: false };
  $('setup-say').textContent = view.line;
  $('setup-more').hidden = !view.more;
  $('setup-more').textContent = view.more;
  $('setup-note').hidden = !view.note;
  $('setup-note').textContent = view.note || '';
  $('setup-listening').hidden = !view.listening;
  /* Time going by, not a level: the child only reports when it has finished. */
  if (view.listening) $('setup-listening-fill').style.animationDuration = ((S.setup && S.setup.seconds) || 4) + 's';
  const choices = $('setup-choices');
  choices.textContent = '';
  view.choices.forEach(function (choice, i) {
    const b = document.createElement('button');
    b.type = 'button'; b.id = 'setup-' + choice.answer; b.className = i === 0 ? 'solid' : 'quiet';
    b.textContent = choice.label;
    b.addEventListener('click', function (ev) { if (!(ev && ev.detail > 1)) chooseSetup(choice.answer); });
    choices.appendChild(b);
  });
  const others = $('setup-others');
  others.textContent = '';
  view.others.forEach(function (device) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'textlink';
    b.textContent = 'Try ' + device.name;
    b.addEventListener('click', function (ev) {
      if (ev && ev.detail > 1) return;
      S.form.device = device.id; S.form.channel = null;
      setupListen();
    });
    others.appendChild(b);
  });
}
function chooseSetup(answer) {
  if (S.answering || S.listening) return;
  if (S.setup.step === 'moved') answerMoved(answer);
  else if (answer === 'again') setupListen();
  else if (answer === 'start') startTake();
  else setupAnswer(S.setup.step, answer);
}
let slowTimer = 0;
async function setupListen() {
  const turn = S.setupTurn;
  S.listening = true;
  S.listenSlow = false;
  drawSetup();
  clearTimeout(slowTimer);
  slowTimer = setTimeout(function () {
    if (turn === S.setupTurn && S.listening) { S.listenSlow = true; drawSetup(); }
  }, (((S.setup && S.setup.seconds) || 4) + 3) * 1000);
  let answer = null;
  try { answer = await send('setup/listen', S.form.device ? { device: S.form.device } : {}); } catch (err) { /* said below */ }
  if (turn !== S.setupTurn) return;
  clearTimeout(slowTimer);
  S.listening = false;
  /* It has just heard her, which knows better than a channel set before she played. */
  if (answer && answer.ok && answer.doc && answer.doc.heard && answer.doc.heard.channel) S.form.channel = null;
  settleSetup(answer);
}
function setOff(b) { b.disabled = true; }
async function setupAnswer(step, value) {
  const turn = S.setupTurn, body = { step: step, answer: value };
  if (S.setup.device) body.device = S.setup.device;
  /* The band question names no output, so the answer says which one it was asked of. */
  if (step === 'band') body.output = S.setup.band_output;
  S.answering = true;
  Array.from($('setup-choices').children).forEach(setOff);
  let answer = null;
  try { answer = await send('setup/answer', body); } catch (err) { /* said below */ }
  if (turn !== S.setupTurn) return;
  S.answering = false;
  settleSetup(answer);
}
function settleSetup(answer) {
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) { followSetup(answer.doc); return; }
  if (answer && answer.status === 409 && answer.doc && answer.doc.live) { applyLive(answer.doc.live); return; }
  /* A device that has gone is no reason to ask for it again. */
  if (answer && answer.status === 400) S.form.device = null;
  followSetup(setupTrouble(answer && answer.doc && answer.doc.error));
}
/* Every way off this screen comes through here. A listen in progress is called off, and an
   answer still on its way lands on nothing. */
function leaveSetup() {
  S.setupTurn += 1;
  clearTimeout(slowTimer);
  if (S.listening) send('setup/cancel', {}).catch(function () { /* it ends by itself in seconds */ });
  S.listening = S.answering = false;
}
async function resetSetup() {
  const note = $('set-again-note');
  note.textContent = '';
  let answer = null;
  try { answer = await send('setup/reset', {}); } catch (err) { /* said below */ }
  if (answer && answer.status === 401) { problem(answer); return; }
  if (!answer || !answer.ok) { note.textContent = 'That did not reach Plume.'; return; }
  S.form.channel = null;
  if (S.home) {
    S.home.devices.forEach(function (d) { d.hear_me = false; d.output = null; d.output_problem = null; d.send_channel = null; });
    S.home.output = null; S.home.output_problem = null;
    if (S.home.hear_me) S.home.hear_me.default = false;
  }
  note.textContent = 'Start will ask again.';
  drawHear();
  loadHome();
}

/* ------------------------------------------------------------------- a live take */

function openLive() {
  if (!isRunning(S.live)) { land(S.live); return; }
  S.following = true;
  arriveAt('live');
  drawLive();
  /* Opened straight onto a take: the DAW steps need to know where the band goes. */
  if (!S.home) loadHome().then(function () { if (S.screen === 'live' && isRunning(S.live)) drawLive(); });
}
function land(doc) {
  const to = landing(doc);
  S.following = false;
  if (to.take) {
    history.replaceState(null, '', '#/take/' + to.take);
    openRecord(to.take);
  } else backHome(to.message, to.settings);
}
function liveWords(doc, row) {
  if (doc.state === 'starting') return 'Opening the device.';
  if (doc.state === 'waiting') return countWords(doc.mode);
  if (doc.state === 'stopping') return 'Stopping.';
  if (isFading(row)) return FADING_LINE;
  return keyLine(row, doc);
}
function drawLive() {
  const doc = S.live, row = doc.row || null, you = youView(row, doc);
  const stopping = doc.state === 'stopping' || S.stopSent;
  $('live-say').textContent = liveWords(doc, row);
  drawLiveDaw();
  $('live-stop').disabled = stopping;
  $('live-stop').textContent = stopping ? 'Stopping' : 'Stop';
  const inInput = bandInInput(row);
  const band = inInput ? BAND_IN_INPUT_LINE : bandInMic(row) ? BAND_IN_MIC_LINE : '';
  /* An overload can stand for a whole take, and a howl through the band reads as one, so
     the band in her input is said over it, and over her tuning, which a band in the input
     muddles anyway. A buzz or a dead input is still said first. */
  const overloading = !!row && row.input_fault === 'overload';
  const tuning = !!row && !row.input_fault && typeof row.tuning_cents === 'number';
  const hint = S.liveLost ? 'Lost touch with plume gui. If it has closed, plume stop still ends the take.' : doc.message || ((overloading || tuning) && band ? band : doc.hint || band);
  $('live-hint').hidden = !hint;
  $('live-hint').textContent = hint;
  /* An overload she has fixed is good news, not a warning. */
  $('live-hint').classList.toggle('warn', !(overloading && row.input_fixed && hint === doc.hint));
  /* Whether Live is recording, in plume ableton's own words. */
  const dawLine = typeof doc.daw === 'string' ? doc.daw : '';
  $('live-daw-line').hidden = !dawLine;
  $('live-daw-line').textContent = dawLine;
  const hasLevel = you.level !== null, sign = signView(you, row, doc);
  $('hearing').hidden = $('meter').hidden = !sign;
  $('hearing-word').textContent = sign ? sign.word : '';
  $('meter-fill').style.width = (sign ? Math.round(meterShare(sign.level) * 100) : 0) + '%';
  $('live-facts').hidden = !row;
  if (row) {
    $('live-bar').textContent = row.bar;
    $('live-tempo').textContent = Math.round(row.bpm) + ' bpm';
    $('live-stage').textContent = stageWords(row.stage);
    $('live-notes-box').hidden = !you.notes;
    $('live-notes').textContent = you.notes && you.notes.length ? you.notes.join(' ') : 'None';
    $('live-level-box').hidden = !hasLevel;
    $('live-level').textContent = hasLevel ? Math.round(you.level) + ' dB' : '';
  }
  $('live-why').hidden = !you.why || inInput;
  $('live-why').textContent = you.why;
  /* Only once a stream has said so, and only when this take is monitoring. */
  const ms = doc.hear_me && doc.stream ? doc.stream.reported_ms : null;
  $('live-delay').hidden = typeof ms !== 'number';
  $('live-delay').textContent = typeof ms !== 'number' ? '' : doc.output ? sendDelayLine(ms) : delayLine(ms);
  /* That button only reaches the interface's own outs, so it says nothing about other speakers. */
  $('live-direct').hidden = !doc.hear_me || doc.mode !== 'direct' || !!doc.output;
  $('live-direct').textContent = DIRECT_LINE;
  $('live-cues').hidden = doc.state !== 'playing';
  /* Told once she has gone quiet, where the engine can tell. A room mic can't, so it is told
     once the band is in, for a few bars. */
  S.ending = watchEnding(S.ending, row);
  const ends = stopping ? '' : endLine(S.ending, row);
  $('live-end').hidden = !ends;
  $('live-end').textContent = ends;
  $('live-how').hidden = !row || row.input !== 'room';
  $('live-how').textContent = ROOM_END_LINE;
  /* Empty Details are not offered. */
  $('live-details').hidden = !row && $('live-delay').hidden && $('live-direct').hidden && $('live-daw').hidden;
}
/* A click sends one request. The bridge signals a take once however often it is asked, and
   a second interrupt would cut the band's ending short. */
async function stopTake(ev) {
  /* Stop opens where an answer was, and a double click there is not a Stop. */
  if (S.stopSent || (ev && ev.detail > 1)) return;
  S.stopSent = true;
  if (S.starting) S.stopPending = true;
  if (S.screen === 'live') drawLive();
  try {
    const doc = await post('stop', {});
    if (!S.starting) applyLive(doc);
  } catch (err) {
    S.stopSent = false;
    if (err.status === 401) { problem(err); return; }
    S.liveLost = true;
    if (S.screen === 'live') drawLive();
    else if (S.screen === 'home') { S.homeNote = 'That did not reach Plume. If it has closed, open it again and press Stop it.'; drawHomeState(); }
  }
}
async function sendCue(cue) {
  const note = $('cue-note');
  note.textContent = '';
  let answer = null;
  try { answer = await send('cue', { cue: cue }); } catch (err) { /* said below */ }
  if (answer && answer.status === 401) { problem(answer); return; }
  if (answer && answer.ok) note.textContent = 'Asked for ' + cue + '.';
  else note.textContent = answer && answer.doc && answer.doc.error ? answer.doc.error : 'The band did not answer that cue.';
}
/* Everything the bridge says about the take comes through here. */
function applyLive(doc) {
  S.live = doc;
  if (isRunning(doc)) S.following = true;
  else {
    S.stopSent = false;
    S.ending = NO_ENDING;
    /* Stopped before the band came in: there is no take to go back to. */
    if (doc.state === 'idle' && S.screen !== 'live') S.following = false;
  }
  reflectNav();
  if (isRunning(doc)) {
    if (S.screen === 'home' || S.screen === 'setup' || S.screen === 'settings') goLive();
    else if (S.screen === 'live') drawLive();
    return;
  }
  if (S.screen === 'live') { land(doc); return; }
  /* A take started from a terminal: Start gives way to it, so setup does too. */
  if (S.screen === 'setup' && doc.state === 'elsewhere') { backHome(''); return; }
  if (S.screen === 'home') drawHomeState();
}
/* A person reading the shelf during a take stays there, with a way back to it. */
function reflectNav() {
  const nav = $('nav-live'), running = isRunning(S.live);
  nav.hidden = S.screen === 'live' || !(running || S.following);
  nav.textContent = running ? 'Playing' : 'Last take';
  $('nav-settings').hidden = running;
  drawReplay();
}
/* Asking is also what tells the bridge a page is still here, so this runs on every screen
   and never overlaps itself. */
let pollTimer = 0;
function pollSoon() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(pollLive, isRunning(S.live) ? 1000 : 3000);
}
async function pollLive() {
  const turn = S.liveTurn;
  try {
    const doc = await api('/api/live');
    /* Asked before a Start, this can describe the take before. */
    if (turn === S.liveTurn && !S.starting) {
      S.liveLost = false;
      applyLive(doc);
    }
  } catch (err) {
    if (err.status === 401 && (S.screen === 'live' || S.screen === 'home' || S.screen === 'settings')) problem(err);
    else if (err.status !== 401) {
      S.liveLost = true;
      if (S.screen === 'live') drawLive();
    }
  }
  pollSoon();
}

/* --------------------------------------------------------------- light and grain */

/* Night is the icon's own surface: white noise laid on the field in linear light, as
   the icon's SVG grain filter does (fractal noise near 0.5, alpha --grain-strength),
   one grain to a device pixel. Day keeps its own multiplied grain. */
function lin(c) { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
function srgb(c) { return 255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055); }
function grainTile(size) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const x = c.getContext('2d');
  if (!x) return null;
  const im = x.createImageData(size, size), ink = tok('--grain-ink'), r = rng(44), st = parseFloat(cssVar('--grain-strength')) || 1;
  if (cssVar('--grain-light') === '1') {
    const f = tok('--field').map(lin), wl = ink.map(lin);
    for (let i = 0; i < im.data.length; i += 4) {
      const a = st * Math.min(1, Math.max(0, 0.5 + 0.246 * (r() + r() + r() - 1.5)));
      for (let k = 0; k < 3; k++) im.data[i + k] = srgb(f[k] + a * (wl[k] - f[k]));
      im.data[i + 3] = 255;
    }
  } else {
    for (let i = 0; i < im.data.length; i += 4) {
      im.data[i] = ink[0]; im.data[i + 1] = ink[1]; im.data[i + 2] = ink[2];
      im.data[i + 3] = (r() * 0.065 * st + (r() < 0.012 ? 0.04 * st : 0)) * 255;
    }
  }
  x.putImageData(im, 0, 0);
  return c;
}
function paintGrain() {
  const fine = cssVar('--grain-light') === '1', dpr = fine ? Math.max(1, window.devicePixelRatio || 1) : 1;
  const c = grainTile(220);
  if (!c) return;
  const g = $('grain'), w = Math.max(1, Math.round(window.innerWidth * dpr)), h = Math.max(1, Math.round(window.innerHeight * dpr));
  g.width = w; g.height = h;
  const gx = g.getContext('2d');
  if (!gx) return;
  gx.clearRect(0, 0, w, h);
  gx.fillStyle = gx.createPattern(c, 'repeat');
  gx.fillRect(0, 0, w, h);
}
function currentTheme() { return document.documentElement.getAttribute('data-theme') || 'day'; }
function reflectTheme() {
  const cur = currentTheme();
  ['day', 'night'].forEach(function (n) { $('theme-' + n).setAttribute('aria-pressed', n === cur ? 'true' : 'false'); });
  paintGrain();
  if (S.screen === 'record' && S.take) { drawSheet(); selectEvent(S.selected); paintPortrait(); }
  if (S.screen === 'shelf') repaintShelf();
  if (S.screen === 'home') paintHomeStone();
}
function setTheme(name) {
  if (name === 'day') document.documentElement.removeAttribute('data-theme');
  else document.documentElement.setAttribute('data-theme', name);
  save('plume-theme', name);
  reflectTheme();
}

/* ---------------------------------------------------------------------- wiring */

async function init() {
  S.roastOn = load('plume-roast') !== 'off';
  $('wordmark').addEventListener('click', goHome);
  $('listen-play').addEventListener('click', function () {
  const p = $('player');
  if (!S.track) return;
  if (S.audioOn) { p.pause(); S.audioOn = false; drawPlayer(); return; }
  if (!p.getAttribute('src')) { playTrack(S.track); return; }
  S.audioOn = true;
  p.play().catch(function () { S.audioOn = false; drawPlayer(); });
  drawPlayer();
});
$('listen-seek').addEventListener('input', function () {
  const p = $('player'), to = Number($('listen-seek').value) / 1000;
  if (isFinite(p.duration) && p.duration > 0) p.currentTime = to * p.duration;
});
$('player').addEventListener('loadedmetadata', function () {
  const p = $('player');
  if (S.seekTo !== null) { p.currentTime = S.seekTo; S.seekTo = null; }
  drawPlayer();
});
$('player').addEventListener('timeupdate', drawPlayer);
$('player').addEventListener('ended', function () {
  const p = $('player');
  S.audioOn = false; p.currentTime = 0; drawPlayer();
});
/* The whole chart moves the sound, so the line can be grabbed anywhere along it. The moves
   and the letting go are heard on the window: a drag may leave the chart, and a moment
   pressed on the way still gets its own click. */
$('sheet').addEventListener('pointerdown', beginScrub);
window.addEventListener('pointermove', moveScrub);
window.addEventListener('pointerup', liftScrub);
/* The browser took the gesture for a scroll, or the release went somewhere else. */
window.addEventListener('pointercancel', cancelScrub);
window.addEventListener('blur', endScrub);
window.addEventListener('contextmenu', endScrub);
/* The sound can stop or start without this page asking: a media key, or a recording that
   will not load. What the player says is what the page shows, and the frames follow it. */
['play', 'pause', 'error'].forEach(function (type) {
  $('player').addEventListener(type, function () {
    S.audioOn = type !== 'error' && !$('player').paused;
    drawPlayer();
  });
});
$('nav-takes').addEventListener('click', goShelf);
  $('nav-settings').addEventListener('click', goSettings);
  $('settings-done').addEventListener('click', goHome);
  $('nav-guide').addEventListener('click', function () { goGuide(null); });
  $('home-connectors').addEventListener('click', goConnectors);
  $('agent-guide').addEventListener('click', function () { goGuide('terminal'); });
  $('agent-copy').addEventListener('click', copyAgentMessage);
  ['ableton', 'logic', 'other'].forEach(function (id) { $('daw-' + id).addEventListener('click', function () { pickDaw(id); }); });
  $('nav-live').addEventListener('click', goLive);
  $('start').addEventListener('click', pressStart);
  $('set-sound').addEventListener('change', function () { save('plume-sound', $('set-sound').value); });
  $('rec-again').addEventListener('click', function (ev) { if (!(ev && ev.detail > 1)) pressStart(); });
  $('setup-leave').addEventListener('click', goHome);
  $('set-again').addEventListener('click', resetSetup);
  $('live-stop').addEventListener('click', stopTake);
  $('elsewhere-stop').addEventListener('click', function () { stopTake(); });
  $('cue-busier').addEventListener('click', function () { sendCue('busier'); });
  $('cue-sparser').addEventListener('click', function () { sendCue('sparser'); });
  $('hear-me').addEventListener('change', function () { sendHear($('hear-me').checked); });
  $('send-me').addEventListener('change', function () { sendSend($('send-me').checked); });
  $('midi-out').addEventListener('change', function () { sendMidi(midiChoice()); });
  $('midi-only').addEventListener('change', function () { sendMidi(midiChoice()); });
  $('set-output').addEventListener('change', function () { S.settingsNote = ''; drawSettingsNote(); sendOutput($('set-output').value); });
  $('set-device').addEventListener('change', function () {
    S.form.device = $('set-device').value || null;
    S.form.channel = null;
    S.settingsNote = '';
    drawSettingsNote();
    drawSettings();
  });
  $('set-channel').addEventListener('change', function () {
    S.form.channel = parseInt($('set-channel').value, 10) || 1;
    S.settingsNote = '';
    drawSettingsNote();
    drawSummary();
    /* The opt-in was for one channel, so another shows unticked until she says so. */
    drawHear();
  });
  /* Typing a fix answers the complaint about what was there. */
  $('set-key').addEventListener('input', function () { S.homeNote = ''; S.settingsNote = ''; drawSummary(); drawHomeState(); drawSettingsNote(); });
  $('home-style').addEventListener('change', function () { sendStyle($('home-style').value); });
  $('set-instrument').addEventListener('change', function () { sendInstrument($('set-instrument').value); });
  window.addEventListener('popstate', showRoute);
  /* A reload or a closed tab leaves no screen behind to come through leaveSetup. keepalive lets
     this outlast the page. If it never arrives the child still ends by itself within seconds. */
  window.addEventListener('pagehide', function () {
    if (S.listening) send('setup/cancel', {}, { keepalive: true }).catch(function () { /* see above */ });
    /* A video waiting for a nudge is a copy plume is holding. Nobody is coming back to this page for it. */
    Object.keys(S.videos).forEach(function (id) {
      if (S.videos[id].state !== 'unsure') return;
      send('video/cancel', { take: id }, { keepalive: true }).catch(function () { /* the bridge clears it when it closes */ });
    });
  });
  $('events').addEventListener('keydown', function (ev) {
    const list = S.take ? S.take.events : [];
    const at = list.findIndex(function (e) { return e.id === S.selected; });
    const to = nextIndex(ev.key, at, list.length);
    if (to < 0) return;
    ev.preventDefault();
    selectEvent(list[to].id);
    if ($(list[to].id)) $(list[to].id).focus();
  });
  ['day', 'night'].forEach(function (n) { $('theme-' + n).addEventListener('click', function () { setTheme(n); }); });
  $('quit').addEventListener('click', quitPlume);
  $('problem-reopen').addEventListener('click', reopen);
  $('keep').addEventListener('click', function () { setKept(!S.take.kept); });
  $('show-files').addEventListener('click', showFiles);
  $('video-sound').checked = load('plume-video-sound') !== 'off';
  $('video-sound').addEventListener('change', function () { save('plume-video-sound', $('video-sound').checked ? 'on' : 'off'); });
  $('video-add').addEventListener('click', function () { $('video-file').click(); });
  $('video-file').addEventListener('change', function () {
    const box = $('video-file'), file = box.files && box.files[0];
    box.value = '';
    addVideo(file);
  });
  $('video-stop').addEventListener('click', stopVideo);
  $('video-show').addEventListener('click', showVideo);
  $('video-listen').addEventListener('click', listenVideo);
  $('video-save').addEventListener('click', saveVideo);
  $('video-slide').addEventListener('input', function () {
    stopVideoPreview();
    $('video-at').textContent = placeWords(Number($('video-slide').value));
  });
  window.addEventListener('dragover', function (ev) { videoDrag(ev, true); });
  window.addEventListener('dragleave', function (ev) { if (!ev.relatedTarget) videoDrag(ev, false); });
  window.addEventListener('drop', videoDrop);
  $('take-name').addEventListener('change', saveName);
  $('take-name').addEventListener('input', function () { nameSaved(false); });
  $('roast-toggle').addEventListener('click', function () {
    S.roastOn = !S.roastOn;
    save('plume-roast', S.roastOn ? 'on' : 'off');
    drawRoast();
  });
  let rt = 0;
  window.addEventListener('resize', function () {
    clearTimeout(rt);
    rt = setTimeout(function () {
      paintGrain();
      if (S.screen === 'record' && S.take) { drawSheet(); selectEvent(S.selected); }
    }, 120);
  });
  /* Labels are measured in the real font, once it is in. */
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () {
    if (S.screen === 'record' && S.take) { drawSheet(); selectEvent(S.selected); }
  });
  S.csrf = takePageKey();
  reflectTheme();
  drawConnectorWords();
  let session;
  try { session = await api('/api/session'); } catch (err) { problem(err); return; }
  /* Only an app's page has Quit: a bridge someone runs themselves is theirs to end. */
  S.app = !!session.app;
  $('quit').hidden = !S.app;
  /* A reload finds the take it left, and never starts a second one. */
  try { S.live = await api('/api/live'); } catch (err) { if (err.status === 401) { problem(err); return; } }
  const pinned = pinnedRoute(S.cameByLink, session.open_take, location.hash);
  if (isRunning(S.live)) history.replaceState(null, '', '#/live');
  else if (pinned) history.replaceState(null, '', pinned);
  showRoute();
  pollSoon();
}
window.plumeStonesIdle = stonesIdle;
init();
