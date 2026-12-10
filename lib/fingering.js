/*
 * Fingering generators.
 *
 *  - Transformer (lumikey/piano-fingering-model): greedy, beam search, hybrid (+ ergonomic cost)
 *  - Ergonomic rule model (Parncutt et al. 1997 style finger-pair span table) decoded with Viterbi
 *
 * Every generator works on the notes of ONE hand: [{note, time(ms), duration(ms), finger?}]
 * and writes .finger (1-5) in place.
 */
(function (root) {
"use strict";

/* ------------------------------------------------------------------ helpers */
const BLACK = new Set([1, 3, 6, 8, 10]); // pitch classes (C=0)
const isBlack = m => BLACK.has(((m % 12) + 12) % 12);
const CHORD_MS = 35; // notes starting within this window form one chord

/** Sort by time; notes of one chord ordered low -> high. Returns {sorted, chords:[[startIdx,endIdx)]} */
function orderNotes(notes) {
  const byTime = [...notes].sort((a, b) => a.time - b.time || a.note - b.note);
  const sorted = [], chords = [];
  for (let i = 0; i < byTime.length;) {
    let j = i + 1;
    while (j < byTime.length && byTime[j].time - byTime[i].time < CHORD_MS) j++;
    const grp = byTime.slice(i, j).sort((a, b) => a.note - b.note);
    chords.push([sorted.length, sorted.length + grp.length]);
    sorted.push(...grp);
    i = j;
  }
  return { sorted, chords };
}

/* ------------------------------------------------------- ergonomic cost model */
// Parncutt et al. (1997) right-hand span table, semitones, finger pair (a<b):
// [MinPrac, MinComf, MinRel, MaxRel, MaxComf, MaxPrac], distance = pitch(b) - pitch(a)
const SPAN = {
  12: [-5, -3, 1, 5, 8, 10], 13: [-4, -2, 3, 7, 10, 12], 14: [-3, -1, 5, 9, 12, 14], 15: [-1, 1, 7, 10, 13, 15],
  23: [1, 1, 1, 2, 3, 5], 24: [1, 1, 3, 4, 5, 7], 25: [2, 2, 5, 6, 8, 10],
  34: [1, 1, 1, 2, 2, 4], 35: [1, 1, 3, 4, 5, 7], 45: [1, 1, 1, 2, 3, 5],
};
const DEFAULT_ERGO = { stretch: 1, sameFinger: 1, weak: 1, thumbBlack: 1, cross: 1 };

/** Cost of two different fingers on two pitches (simultaneous or consecutive). */
function spanCost(p1, f1, p2, f2, isLeft, P) {
  let a = f1, b = f2, pa = p1, pb = p2;
  if (a > b) { [a, b] = [b, a]; [pa, pb] = [pb, pa]; }
  let d = pb - pa;
  if (isLeft) d = -d;
  const [minP, minC, minR, maxR, maxC, maxP] = SPAN[a * 10 + b];
  let c = 0;
  if (d < minC) c += 2 * (minC - d);
  if (d > maxC) c += 2 * (d - maxC);
  if (d < minR) c += (a === 1 ? 2 : 1) * (minR - d) * 0.5;
  if (d > maxR) c += (a === 1 ? 1 : 2) * (d - maxR) * 0.5;
  if (d < minP) c += 10 * (minP - d);
  if (d > maxP) c += 10 * (d - maxP);
  c *= P.stretch;
  // thumb passing under / finger crossing over the thumb
  if (a === 1 && d < 0) {
    const thumbPitch = pa, otherPitch = pb;
    c += P.cross * (isBlack(thumbPitch) && !isBlack(otherPitch) ? 3 : 1);
  }
  if (a === 3 && b === 4) c += 0.5 * P.weak; // 3-4 transitions are awkward
  return c;
}

/** Cost of moving from (p1,f1) to (p2,f2) with `gap` seconds between onsets. */
function transitionCost(p1, f1, p2, f2, gap, isLeft, P) {
  let c;
  if (f1 === f2) c = p1 === p2 ? 0 : P.sameFinger * (4 + 0.5 * Math.abs(p2 - p1));
  else c = spanCost(p1, f1, p2, f2, isLeft, P);
  // after a long gap the hand can reposition freely
  return c / (1 + Math.max(0, gap - 0.25) * 2);
}

function noteCost(p, f, P) {
  let c = 0;
  if (f === 4 || f === 5) c += 0.5 * P.weak;
  if (isBlack(p)) {
    if (f === 1) c += 1.5 * P.thumbBlack;
    else if (f === 5) c += 0.5 * P.thumbBlack;
  }
  return c;
}

/* ------------------------------------------------- transformer token encoding */
// (port of js/src/inference.ts — note the model's own pitch-class convention: A0 = 0)
const MODEL_BLACK = new Set([1, 4, 6, 9, 11]);
const mBlack = m => (m < 0 ? -1 : MODEL_BLACK.has((((m - 21) % 12) + 12) % 12) ? 1 : 0);
const mPitchClass = m => (m < 0 ? -1 : ((((m - 21) % 12) + 12) % 12) / 11);

function writeTokens(t, base, cur, lastMidi, lastTime, look) {
  for (let i = 0; i < 26; i++) t[base + i * 5 + 4] = -1;
  const ref = (cur - 21) / 87;
  for (let f = 0; f < 5; f++) {
    const o = base + f * 5, m = lastMidi[f];
    t[o] = m >= 0 ? (m - 21) / 87 - ref : -1;
    t[o + 1] = lastTime[f] === Infinity ? 1 : Math.max(0, Math.min(lastTime[f], 10)) / 10;
    t[o + 2] = m >= 0 ? mBlack(m) : -1;
    t[o + 3] = 0;
  }
  const c = base + 25;
  t[c] = mPitchClass(cur); t[c + 1] = 0; t[c + 2] = mBlack(cur); t[c + 3] = 0.5;
  for (let j = 0; j < 20; j++) {
    const o = base + (6 + j) * 5;
    if (j < look.length) {
      const ln = look[j];
      t[o] = (ln.midi - 21) / 87 - ref;
      t[o + 1] = ln.timeUntil < 0 ? -1 : Math.min(ln.timeUntil / 1000, 10) / 10;
      t[o + 2] = mBlack(ln.midi);
      t[o + 3] = 1;
      t[o + 4] = ln.finger != null ? ln.finger / 4 : -1;
    } else {
      t[o] = t[o + 1] = t[o + 2] = t[o + 3] = t[o + 4] = -1;
    }
  }
}

/**
 * Transformer decoding. beamWidth=1 + chord=false + ergo=0 is exactly the original greedy decoder.
 * runModel(tokens: Float32Array(B*130), B) -> Promise<Float32Array(B*5)>
 */
async function transformerDecode(notes, { isLeft, runModel, beamWidth = 1, chord = false, ergo = 0, ergoParams = DEFAULT_ERGO, onProgress }) {
  if (!notes.length) return;
  const { sorted } = orderNotes(notes);
  const chordIdx = new Int32Array(sorted.length);
  for (let i = 1; i < sorted.length; i++)
    chordIdx[i] = sorted[i].time - sorted[i - 1 - chordIdx[i - 1]].time < CHORD_MS ? chordIdx[i - 1] + 1 : 0;
  const fixed = n => (n.finger >= 1 && n.finger <= 5 ? n.finger - 1 : -1);

  let beams = [{ lastMidi: [-1, -1, -1, -1, -1], lastTime: [Infinity, Infinity, Infinity, Infinity, Infinity], score: 0, path: null }];
  const buf = new Float32Array(Math.max(1, beamWidth) * 130);

  for (let i = 0; i < sorted.length; i++) {
    const n = sorted[i];
    const look = [];
    for (let k = i + 1; k < Math.min(i + 21, sorted.length); k++) {
      const fn = sorted[k], ff = fixed(fn);
      look.push({ midi: fn.note, timeUntil: fn.time - n.time, finger: ff >= 0 ? ff : null });
    }
    const B = beams.length;
    const data = buf.subarray(0, B * 130);
    beams.forEach((b, bi) => writeTokens(data, bi * 130, n.note, b.lastMidi, b.lastTime, look));
    const logits = await runModel(data, B);

    const fixedF = fixed(n);
    const cands = [];
    const ci = chordIdx[i];
    beams.forEach((b, bi) => {
      let mx = -Infinity;
      for (let f = 0; f < 5; f++) mx = Math.max(mx, logits[bi * 5 + f]);
      let sum = 0;
      for (let f = 0; f < 5; f++) sum += Math.exp(logits[bi * 5 + f] - mx);
      const lse = mx + Math.log(sum);
      // finger of the previous note in this beam
      const prevF = b.path ? b.path.f : -1, prev = i > 0 ? sorted[i - 1] : null;
      const prevChord = [];
      if (chord && ci > 0) {
        let node = b.path;
        for (let k = 1; k <= ci && node; k++, node = node.prev) prevChord.push({ f: node.f, midi: sorted[i - k].note });
      }
      for (let f = 0; f < 5; f++) {
        if (fixedF >= 0 && f !== fixedF) continue;
        let lp = fixedF >= 0 ? 0 : logits[bi * 5 + f] - lse;
        for (const pc of prevChord) {
          // right hand: higher note -> higher finger; left hand: higher note -> lower finger
          const ok = pc.midi === n.note ? f === pc.f : (isLeft ? f < pc.f : f > pc.f);
          if (!ok) { lp -= 12; break; }
        }
        if (ergo > 0) {
          let c = noteCost(n.note, f + 1, ergoParams);
          if (prev && prevF >= 0) {
            c += ci > 0
              ? (prevF === f ? (prev.note === n.note ? 0 : 20) : spanCost(prev.note, prevF + 1, n.note, f + 1, isLeft, ergoParams))
              : transitionCost(prev.note, prevF + 1, n.note, f + 1, (n.time - prev.time) / 1000, isLeft, ergoParams);
          }
          lp -= ergo * c;
        }
        cands.push({ bi, f, score: b.score + lp });
      }
    });
    cands.sort((a, b) => b.score - a.score);
    const keep = cands.slice(0, Math.max(1, beamWidth));

    const dt = i + 1 < sorted.length ? (sorted[i + 1].time - n.time) / 1000 : 0;
    beams = keep.map(c => {
      const parent = beams[c.bi];
      const lastMidi = parent.lastMidi.slice(), lastTime = parent.lastTime.slice();
      lastMidi[c.f] = n.note;
      lastTime[c.f] = -((n.duration ?? 100) / 1000);
      for (let f = 0; f < 5; f++) if (lastTime[f] !== Infinity) lastTime[f] += dt;
      return { lastMidi, lastTime, score: c.score, path: { f: c.f, prev: parent.path } };
    });
    if (onProgress && i % 48 === 0) await onProgress(i, sorted.length);
  }
  let node = beams[0].path;
  for (let i = sorted.length - 1; i >= 0; i--, node = node.prev) sorted[i].finger = node.f + 1;
}

/* ------------------------------------------------ ergonomic Viterbi decoding */
function combos(k) {
  const res = [];
  const rec = (start, acc) => {
    if (acc.length === k) { res.push(acc.slice()); return; }
    for (let f = start; f <= 5; f++) { acc.push(f); rec(f + 1, acc); acc.pop(); }
  };
  rec(1, []);
  return res;
}
const COMBOS = [null, combos(1), combos(2), combos(3), combos(4), combos(5)];

async function ergonomicViterbi(notes, { isLeft, params = DEFAULT_ERGO, onProgress }) {
  if (!notes.length) return;
  const P = { ...DEFAULT_ERGO, ...params };
  const { sorted, chords } = orderNotes(notes);
  // events: chords of at most 5 distinct pitches (larger clusters are split)
  const events = [];
  for (const [a, b] of chords) {
    const idx = [];
    for (let i = a; i < b; i++) if (!idx.length || sorted[idx[idx.length - 1]].note !== sorted[i].note) idx.push(i);
    const dup = [];
    for (let i = a; i < b; i++) if (!idx.includes(i)) dup.push(i);
    for (let s = 0; s < idx.length; s += 5) events.push({ idx: idx.slice(s, s + 5), dup: s === 0 ? dup : [], time: sorted[a].time });
  }
  // fixed fingers act as hard constraints
  const statesFor = ev => {
    const k = ev.idx.length;
    let st = COMBOS[k].map(c => (isLeft ? c.slice().reverse() : c.slice()));
    const fx = ev.idx.map(i => (sorted[i].finger >= 1 && sorted[i].finger <= 5 ? sorted[i].finger : 0));
    if (fx.some(Boolean)) {
      const ok = st.filter(s => s.every((f, j) => !fx[j] || f === fx[j]));
      if (ok.length) st = ok;
    }
    return st;
  };
  const stateCost = (ev, fs) => {
    let c = 0;
    for (let j = 0; j < fs.length; j++) {
      const p = sorted[ev.idx[j]].note;
      c += noteCost(p, fs[j], P);
      if (j > 0) c += spanCost(sorted[ev.idx[j - 1]].note, fs[j - 1], p, fs[j], isLeft, P);
    }
    return c;
  };
  const transCost = (e1, f1, e2, f2) => {
    const gap = (e2.time - e1.time) / 1000;
    const k1 = f1.length, k2 = f2.length;
    const p = j => sorted[e1.idx[j]].note, q = j => sorted[e2.idx[j]].note;
    let c = transitionCost(p(k1 - 1), f1[k1 - 1], q(k2 - 1), f2[k2 - 1], gap, isLeft, P);
    if (k1 > 1 || k2 > 1) {
      c += transitionCost(p(0), f1[0], q(0), f2[0], gap, isLeft, P);
      c /= 2;
      // a finger kept from the previous chord must not jump to another key instantly
      for (let a = 0; a < k1; a++) for (let b = 0; b < k2; b++)
        if (f1[a] === f2[b] && p(a) !== q(b) && !((a === k1 - 1 && b === k2 - 1) || (a === 0 && b === 0)))
          c += P.sameFinger * 2 / (1 + Math.max(0, gap - 0.25) * 2);
    }
    return c;
  };

  let prevStates = statesFor(events[0]);
  let prevCost = prevStates.map(s => stateCost(events[0], s));
  const back = [null];
  for (let e = 1; e < events.length; e++) {
    const st = statesFor(events[e]);
    const cost = new Array(st.length), bp = new Array(st.length);
    for (let j = 0; j < st.length; j++) {
      const sc = stateCost(events[e], st[j]);
      let best = Infinity, arg = 0;
      for (let i = 0; i < prevStates.length; i++) {
        const v = prevCost[i] + transCost(events[e - 1], prevStates[i], events[e], st[j]);
        if (v < best) { best = v; arg = i; }
      }
      cost[j] = best + sc; bp[j] = arg;
    }
    back.push({ states: st, bp });
    prevStates = st; prevCost = cost;
    if (onProgress && e % 200 === 0) await onProgress(events[e].idx[0], sorted.length);
  }
  // backtrack
  let j = prevCost.indexOf(Math.min(...prevCost));
  let states = prevStates;
  for (let e = events.length - 1; e >= 0; e--) {
    const fs = states[j];
    events[e].idx.forEach((i, k) => { sorted[i].finger = fs[k]; });
    for (const i of events[e].dup) {
      const twin = events[e].idx.find(x => sorted[x].note === sorted[i].note);
      sorted[i].finger = sorted[twin].finger;
    }
    if (e > 0) {
      const b = back[e];
      j = b.bp[j];
      states = e - 1 === 0 ? statesFor(events[0]) : back[e - 1].states;
    }
  }
}

/* ------------------------------------------------------------- method list */
const ERGO_OPTIONS = [
  { id: "stretch", label: "Phạt giãn ngón", type: "range", min: 0, max: 3, step: 0.1, value: 1 },
  { id: "sameFinger", label: "Phạt cùng ngón đổi phím", type: "range", min: 0, max: 3, step: 0.1, value: 1 },
  { id: "weak", label: "Phạt ngón yếu (4, 5)", type: "range", min: 0, max: 3, step: 0.1, value: 1 },
  { id: "thumbBlack", label: "Phạt ngón cái/út trên phím đen", type: "range", min: 0, max: 3, step: 0.1, value: 1 },
  { id: "cross", label: "Phạt luồn/vắt ngón", type: "range", min: 0, max: 3, step: 0.1, value: 1 },
];

const METHODS = [
  {
    id: "tf-beam", model: "lumikey-transformer",
    name: "Transformer · Beam search",
    desc: "Model AI của lumikey, giải mã beam search (giữ nhiều phương án song song) và ràng buộc hợp âm (không trùng ngón, đúng thứ tự). Khuyên dùng.",
    options: [
      { id: "beamWidth", label: "Độ rộng beam", type: "range", min: 2, max: 32, step: 1, value: 8 },
      { id: "chord", label: "Ràng buộc hợp âm", type: "checkbox", value: true },
    ],
    run: (notes, ctx, o) => transformerDecode(notes, { ...ctx, beamWidth: o.beamWidth, chord: o.chord }),
  },
  {
    id: "tf-greedy", model: "lumikey-transformer",
    name: "Transformer · Greedy (bản gốc)",
    desc: "Đúng thuật toán của repo lumikey: mỗi nốt chọn ngón có xác suất cao nhất. Nhanh nhất trong các kiểu AI.",
    options: [],
    run: (notes, ctx) => transformerDecode(notes, { ...ctx, beamWidth: 1, chord: false }),
  },
  {
    id: "tf-hybrid", model: "lumikey-transformer",
    name: "Hybrid · Transformer + công thái học",
    desc: "Beam search trên model AI, cộng thêm chi phí công thái học (độ giãn ngón, luồn ngón, phím đen…) để loại các thế tay khó.",
    options: [
      { id: "beamWidth", label: "Độ rộng beam", type: "range", min: 2, max: 32, step: 1, value: 8 },
      { id: "ergo", label: "Trọng số công thái học", type: "range", min: 0, max: 2, step: 0.05, value: 0.3 },
      { id: "chord", label: "Ràng buộc hợp âm", type: "checkbox", value: true },
      ...ERGO_OPTIONS,
    ],
    run: (notes, ctx, o) => transformerDecode(notes, {
      ...ctx, beamWidth: o.beamWidth, chord: o.chord, ergo: o.ergo,
      ergoParams: { stretch: o.stretch, sameFinger: o.sameFinger, weak: o.weak, thumbBlack: o.thumbBlack, cross: o.cross },
    }),
  },
  {
    id: "ergo-viterbi", model: null,
    name: "Công thái học · Viterbi (không dùng AI)",
    desc: "Thuật toán quy tắc kiểu Parncutt (1997): bảng độ giãn thoải mái giữa từng cặp ngón + quy hoạch động Viterbi tìm chuỗi ngón có tổng chi phí nhỏ nhất. Chạy rất nhanh, chỉnh được từng quy tắc.",
    options: ERGO_OPTIONS,
    run: (notes, ctx, o) => ergonomicViterbi(notes, { ...ctx, params: o }),
  },
];

const api = { METHODS, orderNotes, transformerDecode, ergonomicViterbi, spanCost, transitionCost, noteCost, isBlack };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.Fingering = api;
})(typeof self !== "undefined" ? self : this);
