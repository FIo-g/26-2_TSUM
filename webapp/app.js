/* T-SUM novice-driver cut-in training webapp (Track 5). Offline, no dependencies. */
'use strict';

const FRAME_MS = 100; // 10 Hz
const VIEW_BACK_M = 12;
const VIEW_AHEAD_M = 48;
const REACT_GAP_MS = 250; // debounce on top of e.repeat
const TYPE_LABEL = {
  cut_in: '실제 끼어들기',
  hard_negative: '티터치·차선 침범 함정',
  curve: '곡선 정상 주행',
};
const POINTS = { hit: 100, lead: 20, early: -20, late: -30, miss: -50, pass: 50, false: -50 };

// ---------- seeded PRNG ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(items, rand) {
  const out = items.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function buildDeck(scenarios, mode, seed, rounds) {
  const rand = mulberry32(seed);
  const cut = shuffled(scenarios.filter((s) => s.type === 'cut_in'), rand);
  const trap = shuffled(scenarios.filter((s) => s.type !== 'cut_in'), rand);
  const n = Math.min(rounds, scenarios.length);
  let picked;
  if (mode === 'mix') {
    picked = shuffled(scenarios, rand).slice(0, n);
  } else {
    const [major, minor] = mode === 'cutin' ? [cut, trap] : [trap, cut];
    const nMajor = Math.min(major.length, Math.ceil(n * 0.7));
    const nMinor = Math.min(minor.length, n - nMajor);
    picked = major.slice(0, nMajor).concat(minor.slice(0, nMinor));
    if (picked.length < n) picked = picked.concat(major.slice(nMajor, nMajor + n - picked.length));
    picked = shuffled(picked, rand);
  }
  // per-round jitter so the decision moment is not learnable from round length
  return picked.map((sc) => {
    const startFrame = Math.floor(rand() * 11);
    const extraFrames = 5 + Math.floor(rand() * 11);
    return { sc, startFrame: Math.min(startFrame, playEnd({ sc, extraFrames })), extraFrames };
  });
}

// ---------- scoring ----------
function localWindow(sc) {
  if (sc.type !== 'cut_in' || !sc.label_window) return null;
  return [sc.label_window[0] - sc.t0, sc.label_window[1] - sc.t0];
}

function judge(sc, frame) {
  const win = localWindow(sc);
  if (sc.type === 'cut_in') {
    if (frame == null) return { kind: 'miss', points: POINTS.miss };
    if (frame < win[0]) return { kind: 'early', points: POINTS.early, lead: (win[1] - frame) / 10 };
    if (frame > win[1]) return { kind: 'late', points: POINTS.late, delay: (frame - win[1]) / 10 };
    const lead = (win[1] - frame) / 10;
    return { kind: 'hit', points: POINTS.hit + Math.round(lead * POINTS.lead), lead };
  }
  return frame == null ? { kind: 'pass', points: POINTS.pass } : { kind: 'false', points: POINTS.false };
}

function modelThresholds(pred, info) {
  if (!pred?.prob) return null;
  const t = info?.thresholds;
  const hr = Number.isFinite(t?.high_recall) ? t.high_recall : (Number.isFinite(info?.threshold) ? info.threshold : null);
  const bal = Number.isFinite(t?.balanced) ? t.balanced : null;
  return hr === null && bal === null ? null : { high_recall: hr, balanced: bal };
}

function modelThreshold(pred, info) {
  return modelThresholds(pred, info)?.high_recall ?? null;
}

function seriesFromThreshold(prob, threshold) {
  if (!prob || threshold === null) return null;
  return prob.map((p) => (p == null ? null : Number(p >= threshold)));
}

function modelAlarmSeries(pred, info) {
  if (pred?.alarm?.some((p) => p != null)) return pred.alarm;
  return seriesFromThreshold(pred?.prob, modelThreshold(pred, info));
}

function judgeModel(round, pred, info) {
  const series = modelAlarmSeries(pred, info);
  const samples = series ?? pred?.prob;
  const win = localWindow(round.sc);
  const end = playEnd(round);
  let evaluated = false;
  let firstHit = null;
  let falseEpisodes = 0;
  let episodeStart = null;
  for (let i = round.startFrame; i <= end + 1; i++) {
    const sample = i <= end ? samples?.[i] : null;
    evaluated ||= sample != null;
    if (series && sample === 1) {
      if (episodeStart === null) episodeStart = i;
      if (firstHit === null && win && i >= win[0] && i <= win[1]) firstHit = i;
    } else if (episodeStart !== null) {
      if (!win || i - 1 < win[0] || episodeStart > win[1]) falseEpisodes++;
      episodeStart = null;
    }
  }
  const thresholds = modelThresholds(pred, info);
  const balSeries = thresholds?.balanced != null ? seriesFromThreshold(pred?.prob, thresholds.balanced) : null;
  const slice = (s) => (s ? s.slice(round.startFrame, end + 1) : []);
  const warned = series ? slice(series).some((v) => v === 1) : false;
  const confirmed = balSeries && slice(balSeries).some((v) => v != null) ? slice(balSeries).some((v) => v === 1) : null;
  if (!evaluated) return { kind: 'missing', warned: false, confirmed: null };
  if (!series) return { kind: 'curve_only', warned: false, confirmed };
  if (!win) return { kind: falseEpisodes ? 'false' : 'pass', falseEpisodes, warned, confirmed };
  if (firstHit === null) return { kind: 'miss', falseEpisodes, warned, confirmed };
  return { kind: 'hit', lead: (win[1] - firstHit) / 10, falseEpisodes, warned, confirmed };
}

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const el = {
  bev: $('bev'), timeline: $('timeline'), flash: $('flash'), dropzone: $('dropzone'), dropMessage: $('drop-message'), file: $('bundle-file'),
  setup: $('setup'), seed: $('seed'), seedRandom: $('seed-random'), mode: $('mode'), rounds: $('rounds'),
  start: $('start'), poolInfo: $('pool-info'), react: $('react'), result: $('result'),
  resultTitle: $('result-title'), resultDetail: $('result-detail'), resultStages: $('result-stages'), legend: $('timeline-legend'), next: $('next'),
  summary: $('summary'), summaryBody: $('summary-body'), summarySeed: $('summary-seed'),
  hudRound: $('hud-round'), hudScore: $('hud-score'), hudPhase: $('hud-phase'), hudTime: $('hud-time'), hudSpeed: $('hud-speed'),
};

const state = {
  bundle: null,
  deck: [],
  idx: -1,
  score: 0,
  phase: 'idle', // idle | play | reveal | result | done
  playStart: 0,
  frameF: 0,
  pressFrame: null,
  lastReactAt: -Infinity,
  log: [],
  rafId: 0,
  tlAnimStart: 0,
};

function setPhase(phase, label) {
  state.phase = phase;
  el.hudPhase.textContent = label;
  el.hudPhase.classList.toggle('live', phase === 'play');
  el.react.disabled = phase !== 'play';
}

// ---------- bundle loading ----------
function frameArray(values, n) {
  return Array.isArray(values) && values.length === n;
}

function validScenario(sc, version) {
  if (!sc || !Object.hasOwn(TYPE_LABEL, sc.type)) return false;
  const n = sc.n_frames;
  if (!Number.isInteger(n) || n < 1 || !Number.isInteger(sc.t0)) return false;
  if (version === 2 && !Number.isInteger(sc.t_ref)) return false;
  const decision = version === 2 ? sc.t_ref - sc.t0 : sc.decision_frame;
  if (!Number.isInteger(decision) || decision < 0 || decision >= n) return false;
  if (sc.type === 'cut_in') {
    if (!frameArray(sc.label_window, 2) || !sc.label_window.every(Number.isInteger)) return false;
    const [start, end] = localWindow(sc);
    if (start < 0 || end < start || end >= n) return false;
  }
  if (!frameArray(sc.ego?.speed, n) || !frameArray(sc.ego.kappa, n)) return false;
  if (version === 2 || sc.ego.pose != null) {
    if (!frameArray(sc.ego.pose, n) ||
        !sc.ego.pose.every((p) => frameArray(p, 3) && p.every(Number.isFinite))) return false;
  }
  if (!Array.isArray(sc.agents) || !sc.agents.every((ag) =>
    frameArray(ag?.xy, n) && ag.xy.every((p) => p === null || (frameArray(p, 2) && p.every(Number.isFinite))) &&
    (ag.yaw == null || frameArray(ag.yaw, n)))) return false;
  return Object.values(sc.predictions || {}).every((pred) => pred &&
    (pred.alarm == null || frameArray(pred.alarm, n)) &&
    (pred.prob == null || frameArray(pred.prob, n)));
}

function acceptBundle(bundle) {
  if (!bundle?.meta || !Array.isArray(bundle.scenarios)) {
    throw new Error('번들 형식이 올바르지 않습니다 (meta, scenarios 필요).');
  }
  const version = bundle.meta.version ?? 1;
  if (version !== 1 && version !== 2) throw new Error('지원하지 않는 번들 버전입니다.');
  const scenarios = bundle.scenarios.filter((sc) => validScenario(sc, version)).map((sc) => ({
    ...sc,
    decision_frame: version === 2 ? sc.t_ref - sc.t0 : sc.decision_frame,
  }));
  const skipped = bundle.scenarios.length - scenarios.length;
  const models = Array.isArray(bundle.meta.models) ? bundle.meta.models : [];
  const modelsInfo = version === 2 ? bundle.meta.models_info : undefined;
  state.bundle = { meta: { ...bundle.meta, version, models, models_info: modelsInfo }, scenarios };
  const c = { cut_in: 0, hard_negative: 0, curve: 0 };
  scenarios.forEach((s) => { c[s.type]++; });
  el.poolInfo.textContent = `시나리오 ${scenarios.length}개 · 끼어들기 ${c.cut_in} · 함정 ${c.hard_negative} · 곡선 ${c.curve}` +
    (skipped ? ` · 형식 오류로 제외 ${skipped}개` : '') +
    (models.length ? ` · 모델 ${models.join('/')}` : '');
  el.rounds.max = String(Math.max(1, scenarios.length));
  if (scenarios.length && Number(el.rounds.value) > scenarios.length) el.rounds.value = String(scenarios.length);
  el.start.disabled = !scenarios.length;
  el.dropzone.hidden = scenarios.length > 0;
  el.dropMessage.textContent = '번들에 사용할 수 있는 시나리오가 없습니다.';
  setPhase('idle', scenarios.length ? '준비' : '사용할 시나리오 없음');
  drawIdle();
}

function showDropzone() {
  el.dropzone.hidden = false;
  el.dropMessage.textContent = 'bundle.json을 불러오지 못했습니다.';
  setPhase('idle', '번들 필요');
}

async function loadDefaultBundle() {
  const params = new URLSearchParams(location.search);
  const src = params.get('bundle') || 'bundle.json';
  if (params.get('seed')) el.seed.value = params.get('seed');
  if (params.get('mode')) el.mode.value = params.get('mode');
  try {
    const res = await fetch(src, { cache: 'no-store' });
    if (!res.ok) throw new Error(String(res.status));
    acceptBundle(await res.json());
  } catch (err) {
    showDropzone();
  }
}

function readFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try { acceptBundle(JSON.parse(reader.result)); } catch (err) { el.poolInfo.textContent = String(err.message || err); }
  };
  reader.readAsText(file);
}

el.file.addEventListener('change', () => { if (el.file.files[0]) readFile(el.file.files[0]); });
['dragenter', 'dragover'].forEach((t) => el.dropzone.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => el.dropzone.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.remove('over'); }));
el.dropzone.addEventListener('drop', (e) => { if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]); });

// ---------- session flow ----------
function startSession() {
  if (!state.bundle?.scenarios.length) return;
  const seed = Math.max(0, Math.floor(Number(el.seed.value) || 0)) >>> 0;
  el.seed.value = String(seed);
  const rounds = Math.max(1, Math.floor(Number(el.rounds.value) || 1));
  state.deck = buildDeck(state.bundle.scenarios, el.mode.value, seed, rounds);
  state.idx = -1;
  state.score = 0;
  state.log = [];
  el.summary.hidden = true;
  el.result.hidden = true;
  el.setup.hidden = true; // keep the reaction button and result card above the fold
  el.hudScore.textContent = '0';
  nextRound();
}

function nextRound() {
  state.idx += 1;
  if (state.idx >= state.deck.length) return finishSession();
  const round = state.deck[state.idx];
  state.pressFrame = null;
  state.frameF = round.startFrame;
  el.result.hidden = true;
  el.react.classList.remove('pressed');
  el.hudRound.textContent = `${state.idx + 1}/${state.deck.length}`;
  setPhase('play', '주행 중 · 판단하세요');
  state.playStart = performance.now();
  cancelAnimationFrame(state.rafId);
  state.rafId = requestAnimationFrame(tick);
}

function playEnd(round) {
  return Math.min(round.sc.n_frames - 1, round.sc.decision_frame + round.extraFrames);
}

function playbackFrame(round, now) {
  return round.startFrame + Math.max(0, now - state.playStart) / FRAME_MS;
}

function tick(now) {
  const round = state.deck[state.idx];
  if (!round) return;
  const sc = round.sc;
  const f = playbackFrame(round, now);
  const end = state.phase === 'play' ? playEnd(round) : sc.n_frames - 1;
  state.frameF = Math.min(f, end);
  drawBev(sc, state.frameF, state.phase !== 'play');
  el.hudTime.textContent = `${(state.frameF / 10).toFixed(1)} s`;
  const speed = sc.ego.speed[Math.floor(state.frameF)] || 0;
  el.hudSpeed.textContent = `${Math.round(speed * 3.6)} km/h`;
  if (f >= end) {
    if (state.phase === 'play') {
      setPhase('reveal', '정답 공개 · 실제 궤적');
    } else if (state.phase === 'reveal') {
      return showResult();
    }
  }
  state.rafId = requestAnimationFrame(tick);
}

function react() {
  const now = performance.now();
  if (state.phase !== 'play' || state.pressFrame !== null) return;
  if (now - state.lastReactAt < REACT_GAP_MS) return;
  const round = state.deck[state.idx];
  const frame = playbackFrame(round, now);
  if (frame > playEnd(round)) return;
  state.lastReactAt = now;
  state.pressFrame = frame;
  el.react.classList.add('pressed');
  el.flash.classList.remove('on');
  void el.flash.offsetWidth; // restart animation
  el.flash.classList.add('on');
}

function showResult() {
  const round = state.deck[state.idx];
  const sc = round.sc;
  const verdict = judge(sc, state.pressFrame);
  state.score += verdict.points;
  el.hudScore.textContent = String(state.score);
  const { models: names, models_info: info } = state.bundle.meta;
  const models = Object.fromEntries(names.map((name) => [
    name, judgeModel(round, sc.predictions?.[name], info?.[name]),
  ]));
  state.log.push({ sc, verdict, models });

  const titles = {
    hit: `정답 +${verdict.points}`, early: `너무 이른 반응 ${verdict.points}`, late: `지연 반응 ${verdict.points}`,
    miss: `놓침 ${verdict.points}`, pass: `정상 통과 +${verdict.points}`, false: `오반응 ${verdict.points}`,
  };
  el.resultTitle.textContent = titles[verdict.kind];
  el.resultTitle.className = verdict.points > 0 ? 'good' : 'bad';
  const parts = [TYPE_LABEL[sc.type] || sc.type];
  if (verdict.kind === 'hit') parts.push(`리드타임 ${verdict.lead.toFixed(1)} s`);
  if (verdict.kind === 'late') parts.push(`진입 후 ${verdict.delay.toFixed(1)} s 늦음`);
  if (verdict.kind === 'early') parts.push(`진입 ${verdict.lead.toFixed(1)} s 전, 정답 구간 이전`);
  const modelText = Object.entries(models).filter(([, v]) => v.kind !== 'curve_only').map(([name, v]) => {
    const verdictText = v.kind === 'hit' ? `탐지 (리드타임 ${v.lead.toFixed(1)} s)` :
      { miss: '놓침', pass: '무경보', false: '오경보', missing: '예측 없음' }[v.kind];
    const episodes = v.falseEpisodes ? (v.kind === 'false' ? `${v.falseEpisodes}회` : `오경보 ${v.falseEpisodes}회`) : '';
    return [name, verdictText, episodes].filter(Boolean).join(' ');
  }).join(' · ');
  if (modelText) parts.push(modelText);
  parts.push(`${sc.seq_id} / ${sc.track_id}`);
  el.resultDetail.textContent = parts.join(' · ');
  el.resultStages.replaceChildren();
  Object.entries(models).forEach(([name, v]) => {
    if (v.confirmed === null || v.confirmed === undefined) return;
    const badge = document.createElement('span');
    const cls = v.confirmed ? 'confirmed' : v.warned ? 'warn-only' : (sc.type === 'cut_in' ? 'missed' : 'quiet');
    badge.className = `stage-badge ${cls}`;
    badge.textContent = `${name}: 예고 ${v.warned ? 'O' : 'X'} · 확정 ${v.confirmed ? 'O' : 'X'}`;
    el.resultStages.appendChild(badge);
  });
  el.resultStages.hidden = !el.resultStages.childElementCount;
  setPhase('result', '라운드 종료');
  el.result.hidden = false;
  renderTimelineLegend(sc);
  drawBev(sc, state.frameF, true);
  state.tlAnimStart = performance.now();
  requestAnimationFrame(drawTimelineAnimated);
  el.next.focus({ preventScroll: true });
}

function finishSession() {
  setPhase('done', '세션 종료');
  el.result.hidden = true;
  const rows = [['나', state.log.map((l) => l.verdict)], ...state.bundle.meta.models.map((name) => [
    name, state.log.map((l) => l.models[name]).filter((v) => v.kind !== 'missing' && v.kind !== 'curve_only'),
  ])];
  el.summaryBody.textContent = '';
  rows.forEach(([name, verdicts], index) => {
    const hits = verdicts.filter((v) => v.kind === 'hit');
    const missed = verdicts.filter((v) => v.kind === 'miss' || v.kind === 'late').length;
    const wrong = index === 0
      ? verdicts.filter((v) => v.kind === 'false' || v.kind === 'early').length
      : verdicts.reduce((total, v) => total + v.falseEpisodes, 0);
    const lead = hits.length ? (hits.reduce((s, v) => s + v.lead, 0) / hits.length).toFixed(1) + ' s' : '–';
    const stats = verdicts.length ? [hits.length, missed, wrong, lead] : ['–', '–', '–', '–'];
    const tr = document.createElement('tr');
    if (index === 0) tr.className = 'me';
    [name, verdicts.length, ...stats].forEach((v) => {
      const td = document.createElement('td');
      td.textContent = String(v);
      tr.appendChild(td);
    });
    el.summaryBody.appendChild(tr);
  });
  el.summarySeed.textContent = `시드 ${el.seed.value} · ${el.mode.options[el.mode.selectedIndex].text} · ${state.deck.length}라운드 · 총점 ${state.score}. 같은 시드로 같은 문제를 다시 풀 수 있습니다.`;
  el.summary.hidden = false;
  el.setup.hidden = false;
  drawIdle();
}

// ---------- input ----------
el.setup.addEventListener('submit', (e) => { e.preventDefault(); startSession(); });
el.seedRandom.addEventListener('click', () => {
  const buf = new Uint32Array(1);
  crypto.getRandomValues(buf);
  el.seed.value = String(buf[0]);
});
el.react.addEventListener('pointerdown', (e) => { e.preventDefault(); react(); });
el.next.addEventListener('click', () => nextRound());

document.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) || '';
  if (e.code === 'Space' || e.key === ' ') {
    if (tag === 'INPUT' || tag === 'SELECT') return;
    e.preventDefault();
    if (e.repeat) return; // 키 연타·자동 반복 차단
    react();
  } else if (e.key === 'Enter') {
    if (state.phase === 'result') { e.preventDefault(); nextRound(); }
    else if ((state.phase === 'idle' || state.phase === 'done') && state.bundle && tag !== 'BUTTON') { e.preventDefault(); startSession(); }
  }
});

// ---------- drawing ----------
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
const BODY_FONT = getComputedStyle(document.body).fontFamily;
const MONO_FONT = cssVar('--mono');
const COLORS = {};
function loadColors() {
  ['--bg', '--surface', '--surface-2', '--line', '--text', '--muted', '--accent', '--good', '--bad'].forEach((n) => { COLORS[n.slice(2)] = cssVar(n); });
}

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function bevProjector(w, h) {
  const scale = h / (VIEW_BACK_M + VIEW_AHEAD_M);
  return {
    scale,
    x: (latY) => w / 2 - latY * scale,
    y: (lonX) => h - (lonX + VIEW_BACK_M) * scale,
    contains: ([x, y], radius) => x >= -VIEW_BACK_M - radius && x <= VIEW_AHEAD_M + radius &&
      Math.abs(y) <= w / (2 * scale) + radius,
  };
}

const SIZE = {
  vehicle: [4.6, 1.9], bus: [12.0, 2.6], motorcyclist: [2.2, 0.9], cyclist: [1.8, 0.7],
  riderless_bicycle: [1.8, 0.6], pedestrian: [0.7, 0.7],
};

function lerpPoint(xy, f) {
  const i = Math.floor(f);
  const a = xy[i];
  const b = xy[Math.min(i + 1, xy.length - 1)];
  if (!a) return null;
  if (!b) return a;
  const t = f - i;
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

function headingAt(xy, f) {
  const i = Math.floor(f);
  for (let k = 2; k <= 6; k++) {
    const a = xy[Math.max(0, i - k)];
    const b = xy[i];
    if (a && b && Math.hypot(b[0] - a[0], b[1] - a[1]) > 0.3) return Math.atan2(b[1] - a[1], b[0] - a[0]);
  }
  return 0;
}

function drawLanes(ctx, P, kappa) {
  const road = 7.0;
  const curve = (off, x) => off + 0.5 * kappa * x * x;
  ctx.fillStyle = COLORS['surface-2'];
  ctx.beginPath();
  for (let x = -VIEW_BACK_M; x <= VIEW_AHEAD_M; x += 2) ctx.lineTo(P.x(curve(road, x)), P.y(x));
  for (let x = VIEW_AHEAD_M; x >= -VIEW_BACK_M; x -= 2) ctx.lineTo(P.x(curve(-road, x)), P.y(x));
  ctx.closePath();
  ctx.fill();
  const lines = [[1.75, [10, 10], 0.75], [-1.75, [10, 10], 0.75], [5.25, [], 0.35], [-5.25, [], 0.35]];
  lines.forEach(([off, dash, alpha]) => {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = COLORS.text;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let x = -VIEW_BACK_M; x <= VIEW_AHEAD_M; x += 1) ctx.lineTo(P.x(curve(off, x)), P.y(x));
    ctx.stroke();
    ctx.restore();
  });
}

function drawAgent(ctx, P, ag, f, highlight, legacy) {
  const pos = lerpPoint(ag.xy, f);
  if (!pos) return;
  const [len, wid] = SIZE[ag.type] || [1.0, 1.0];
  if (!P.contains(pos, Math.hypot(len, wid) / 2)) return;
  const hd = ag.yaw?.[Math.floor(f)] ?? (legacy ? headingAt(ag.xy, f) : 0);
  ctx.save();
  ctx.translate(P.x(pos[1]), P.y(pos[0]));
  ctx.rotate(-hd);
  const L = len * P.scale;
  const W = wid * P.scale;
  if (ag.type === 'pedestrian') {
    ctx.beginPath();
    ctx.arc(0, 0, W / 2, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.muted;
    ctx.fill();
  } else {
    ctx.fillStyle = highlight ? COLORS.accent : ag.category === 0 ? COLORS.line : COLORS.muted;
    ctx.fillRect(-W / 2, -L / 2, W, L);
    ctx.fillStyle = COLORS.bg;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(-W / 2 + 1, -L / 2 + 1, W - 2, Math.min(L * 0.22, 6)); // windshield = front
    ctx.globalAlpha = 1;
    if (ag.type === 'bus') {
      ctx.rotate(Math.PI / 2);
      ctx.fillStyle = COLORS.bg;
      ctx.font = `600 ${Math.max(9, W * 0.45)}px ${BODY_FONT}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('BUS', 0, 0);
    }
  }
  ctx.restore();
}

function pointInCurrentFrame([x, y], [fromX, fromY, fromYaw], [curX, curY, curYaw]) {
  const fromCos = Math.cos(fromYaw);
  const fromSin = Math.sin(fromYaw);
  const dx = fromX + fromCos * x - fromSin * y - curX;
  const dy = fromY + fromSin * x + fromCos * y - curY;
  const curCos = Math.cos(curYaw);
  const curSin = Math.sin(curYaw);
  return [curCos * dx + curSin * dy, -curSin * dx + curCos * dy];
}

function drawTrail(ctx, P, xy, frame, poses) {
  ctx.save();
  ctx.strokeStyle = COLORS.accent;
  ctx.lineWidth = 2;
  ctx.setLineDash([4, 5]);
  ctx.beginPath();
  let pen = false;
  for (let i = poses ? 0 : frame; i < xy.length; i++) {
    const point = xy[i];
    if (!point) { pen = false; continue; }
    const p = poses ? pointInCurrentFrame(point, poses[i], poses[frame]) : point;
    if (pen) ctx.lineTo(P.x(p[1]), P.y(p[0])); else ctx.moveTo(P.x(p[1]), P.y(p[0]));
    pen = true;
  }
  ctx.stroke();
  ctx.restore();
}

function drawEgo(ctx, P) {
  const L = 4.6 * P.scale;
  const W = 1.9 * P.scale;
  ctx.save();
  ctx.translate(P.x(0), P.y(0));
  ctx.fillStyle = COLORS.text;
  ctx.fillRect(-W / 2, -L / 2, W, L);
  ctx.fillStyle = COLORS.bg;
  ctx.globalAlpha = 0.6;
  ctx.fillRect(-W / 2 + 1, -L / 2 + 1, W - 2, Math.min(L * 0.22, 6));
  ctx.restore();
}

function drawBev(sc, f, reveal) {
  const { ctx, w, h } = fitCanvas(el.bev);
  const P = bevProjector(w, h);
  ctx.fillStyle = COLORS.surface;
  ctx.fillRect(0, 0, w, h);
  const frame = Math.floor(f);
  drawLanes(ctx, P, sc.ego.kappa[frame] || 0);
  // distance ticks
  ctx.fillStyle = COLORS.muted;
  ctx.font = `11px ${MONO_FONT}`;
  for (let x = 10; x <= VIEW_AHEAD_M; x += 10) ctx.fillText(`${x} m`, 10, P.y(x) + 4);
  const target = sc.agents.find((a) => a.is_target);
  if (reveal && target) drawTrail(ctx, P, target.xy, frame, sc.ego.pose);
  sc.agents.forEach((ag) => drawAgent(ctx, P, ag, f, reveal && ag.is_target, state.bundle.meta.version === 1));
  drawEgo(ctx, P);
  const win = localWindow(sc);
  if (reveal && win) {
    const inWin = f >= win[0] && f <= win[1];
    ctx.fillStyle = COLORS.accent;
    ctx.font = `600 13px ${BODY_FONT}`;
    ctx.fillText(f > win[1] ? '진입 완료' : inWin ? '정답 구간' : '', 12, h - 14);
  }
}

function drawIdle() {
  const { ctx, w, h } = fitCanvas(el.bev);
  const P = bevProjector(w, h);
  ctx.fillStyle = COLORS.surface;
  ctx.fillRect(0, 0, w, h);
  drawLanes(ctx, P, 0);
  drawEgo(ctx, P);
  ctx.fillStyle = COLORS.muted;
  ctx.font = `14px ${BODY_FONT}`;
  ctx.textAlign = 'center';
  ctx.fillText(state.phase === 'done' ? '세션이 끝났습니다. 시드를 바꿔 다시 시작하세요.' : '시드와 모드를 고르고 시작을 누르세요.', w / 2, h * 0.32);
  ctx.textAlign = 'left';
}

function drawTimelineAnimated(now) {
  if (state.phase !== 'result') return;
  const progress = Math.min(1, (now - state.tlAnimStart) / 700);
  drawTimeline(progress);
  if (progress < 1) requestAnimationFrame(drawTimelineAnimated);
}

const PROB_COLORS = ['#7fc79a', '#8aaee9', '#d5a0db', '#e8c58b'];
const THRESH_COLORS = { high_recall: '#f59f00', balanced: '#e03131' };
const fmtThresh = (v) => Number(v.toFixed(4)).toString();

function timelineModels(sc) {
  const { models, models_info: info } = state.bundle.meta;
  return models.map((name, index) => {
    const pred = sc.predictions?.[name];
    const alarm = modelAlarmSeries(pred, info?.[name]);
    return {
      name,
      label: info?.[name]?.label || name,
      alarm: alarm?.some((p) => p != null) ? alarm : null,
      prob: pred?.prob?.some((p) => p != null) ? pred.prob : null,
      threshold: modelThreshold(pred, info?.[name]),
      thresholds: modelThresholds(pred, info?.[name]),
      color: PROB_COLORS[index % PROB_COLORS.length],
    };
  });
}

function renderTimelineLegend(sc) {
  const models = timelineModels(sc);
  el.legend.replaceChildren();
  const add = (type, text, title = '', color = '') => {
    const item = document.createElement('li');
    const swatch = document.createElement('i');
    swatch.className = `sw sw-${type}`;
    if (color) swatch.style.backgroundColor = color;
    if (title) item.title = title;
    item.append(swatch, text);
    el.legend.appendChild(item);
  };
  if (localWindow(sc)) add('window', '정답 구간');
  if (state.pressFrame !== null) add('user', '내 반응');
  models.forEach(({ name, label, alarm, prob, thresholds, color }) => {
    if (alarm) add('alarm', `${name} 경보`, label);
    if (prob) {
      add('prob', `${name} 확률`, label, color);
      if (thresholds?.high_recall != null) add('thresh-hr', `${name} 예고 (Op-HighRecall) ${fmtThresh(thresholds.high_recall)}`, label);
      if (thresholds?.balanced != null) add('thresh-bal', `${name} 확정 (Op-Balanced) ${fmtThresh(thresholds.balanced)}`, label);
    }
  });
  const alarmCount = models.filter((model) => model.alarm).length;
  el.timeline.style.height = `${Math.max(190, 80 + alarmCount * 18)}px`;
}

function drawTimeline(progress) {
  const round = state.deck[state.idx];
  if (!round) return;
  const sc = round.sc;
  const { ctx, w, h } = fitCanvas(el.timeline);
  const padL = 34;
  const padR = 8;
  const n = sc.n_frames;
  const X = (i) => padL + ((w - padL - padR) * i) / Math.max(1, n - 1);
  const models = timelineModels(sc);
  const alarmRows = models.filter((model) => model.alarm);
  const rowH = 14;
  const probTop = 8 + alarmRows.length * (rowH + 4) + 6;
  const probBottom = h - 18;
  const Y = (p) => probBottom - (probBottom - probTop) * p;
  ctx.clearRect(0, 0, w, h);
  ctx.font = `11px ${MONO_FONT}`;

  const win = localWindow(sc);
  if (win) {
    ctx.fillStyle = 'rgba(242,179,61,0.16)';
    ctx.fillRect(X(win[0]), 4, X(win[1]) - X(win[0]), probBottom - 4);
  }
  const clipX = padL + (w - padL - padR) * progress;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, clipX, h);
  ctx.clip();

  const cellW = X(1) - X(0);
  alarmRows.forEach(({ alarm }, r) => {
    const y0 = 8 + r * (rowH + 4);
    alarm.forEach((sample, i) => {
      if (sample == null) return;
      ctx.fillStyle = sample === 1 ? '#6d7684' : COLORS.line;
      ctx.fillRect(X(i) - cellW / 2, y0, cellW, rowH);
    });
  });
  const probModels = models.filter((model) => model.prob);
  probModels.forEach(({ prob, thresholds, color }, idx) => {
    const drawRef = (val, refColor, dash) => {
      if (val === null || val === undefined) return;
      ctx.strokeStyle = refColor;
      ctx.globalAlpha = idx === probModels.length - 1 ? 0.85 : 0.45;
      ctx.lineWidth = 1.2;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(padL, Y(val));
      ctx.lineTo(w - padR, Y(val));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    };
    drawRef(thresholds?.high_recall, THRESH_COLORS.high_recall, [4, 4]);
    drawRef(thresholds?.balanced, THRESH_COLORS.balanced, [6, 3]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.fillStyle = color;
    ctx.beginPath();
    let pen = false;
    for (let i = 0; i < prob.length; i++) {
      if (prob[i] == null) { pen = false; continue; }
      if (pen) ctx.lineTo(X(i), Y(prob[i])); else ctx.moveTo(X(i), Y(prob[i]));
      if (!pen && prob[i + 1] == null) ctx.fillRect(X(i) - 1, Y(prob[i]) - 1, 2, 2);
      pen = true;
    }
    ctx.stroke();
  });
  ctx.restore();

  // labels
  ctx.fillStyle = COLORS.muted;
  alarmRows.forEach(({ name }, r) => ctx.fillText(name, 4, 8 + r * (rowH + 4) + 11, padL - 8));
  // Playback boundaries
  ctx.strokeStyle = COLORS.muted;
  ctx.beginPath();
  ctx.moveTo(X(round.startFrame), 4);
  ctx.lineTo(X(round.startFrame), probBottom);
  ctx.moveTo(X(playEnd(round)), 4);
  ctx.lineTo(X(playEnd(round)), probBottom);
  ctx.stroke();
  if (state.pressFrame !== null) {
    ctx.fillStyle = COLORS.accent;
    ctx.fillRect(X(state.pressFrame) - 1.5, 2, 3, probBottom - 2);
    ctx.fillText('나', Math.min(X(state.pressFrame) + 4, w - 16), probBottom - 4);
  }
  // time axis
  ctx.fillStyle = COLORS.muted;
  for (let s = 0; s * 10 < n; s++) {
    const xx = X(s * 10);
    ctx.fillRect(xx, probBottom + 2, 1, 4);
    if (s % 2 === 0) ctx.fillText(`${s}s`, xx - 6, h - 2);
  }
}

window.addEventListener('resize', () => {
  if (!state.bundle) return;
  if (state.phase === 'idle' || state.phase === 'done') drawIdle();
  else if (state.deck[state.idx]) drawBev(state.deck[state.idx].sc, state.frameF, state.phase !== 'play');
  if (state.phase === 'result') drawTimeline(1);
});

loadColors();
drawIdle();
loadDefaultBundle();
