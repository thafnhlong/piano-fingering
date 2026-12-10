/* Notes (with hand + finger) -> two-staff piano MusicXML, plus a step timeline for practice mode. */
(function (root) {
"use strict";

const DIV = 8; // divisions per quarter note (1 = 1/32 note)
const NOTE_VALUES = [ // [duration in DIV units, type, dots]
  [48, "whole", 1], [32, "whole", 0], [24, "half", 1], [16, "half", 0], [12, "quarter", 1],
  [8, "quarter", 0], [6, "eighth", 1], [4, "eighth", 0], [3, "16th", 1], [2, "16th", 0], [1, "32nd", 0],
];
const SHARP_NAMES = [["C",0],["C",1],["D",0],["D",1],["E",0],["F",0],["F",1],["G",0],["G",1],["A",0],["A",1],["B",0]];
const FLAT_NAMES  = [["C",0],["D",-1],["D",0],["E",-1],["E",0],["F",0],["G",-1],["G",0],["A",-1],["A",0],["B",-1],["B",0]];

// strip characters that are illegal in XML (e.g. NUL bytes in MIDI track names), then escape
const esc = s => String(s)
  .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f￾￿]/g, "")
  .replace(/[<>&"]/g, c => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" }[c]));

/** Split a duration starting at measure-offset `pos` into representable note values. */
function decompose(pos, len) {
  const parts = [];
  while (len > 0) {
    let pick = NOTE_VALUES.find(([d, , dots]) => d <= len && (dots ? pos % (d / 3 * 2) === 0 : pos % Math.min(d, 8) === 0));
    if (!pick) pick = NOTE_VALUES.find(([d]) => d <= len);
    parts.push(pick);
    pos += pick[0]; len -= pick[0];
  }
  return parts;
}

/**
 * notes: [{hand:'R'|'L', midi, startTick, endTick, finger, time(sec)}]
 * timeSigs: [{ticks, timeSignature:[n,d]}], keySigs: [{ticks, fifths}]
 * Returns { xml, steps, measures, div } where steps is the onset timeline:
 *   [{ pos (divisions), time (sec), measure (index), R:[{midi,finger}], L:[{midi,finger}] }]
 */
function buildMusicXML({ notes, ppq, timeSigs, keySigs, title, grid }) {
  const q = ticks => Math.round((ticks / ppq) * DIV / grid) * grid;

  const validSig = s => s.timeSignature[0] > 0 && [1, 2, 4, 8, 16, 32].includes(s.timeSignature[1]);
  const sigList = timeSigs.filter(validSig);
  const sigs = (sigList.length ? sigList : [{ ticks: 0, timeSignature: [4, 4] }])
    .map(s => ({ at: q(s.ticks), beats: s.timeSignature[0], beatType: s.timeSignature[1] }))
    .sort((a, b) => a.at - b.at);
  const keys = (keySigs.length ? keySigs : [{ ticks: 0, fifths: 0 }])
    .map(k => ({ at: q(k.ticks), fifths: k.fifths })).sort((a, b) => a.at - b.at);

  // quantize, per staff, group into chords (one voice per staff)
  const staffEvents = { 1: [], 2: [] };
  const stepMap = new Map();
  let lastEnd = 0;
  for (const staff of [1, 2]) {
    const hand = staff === 1 ? "R" : "L";
    const byOnset = new Map();
    for (const n of notes) {
      if (n.hand !== hand) continue;
      const s = q(n.startTick);
      let e = q(n.endTick);
      if (e <= s) e = s + grid;
      if (!byOnset.has(s)) byOnset.set(s, []);
      const list = byOnset.get(s);
      if (!list.some(x => x.midi === n.midi)) list.push({ midi: n.midi, end: e, finger: n.finger, time: n.time });
    }
    const onsets = [...byOnset.keys()].sort((a, b) => a - b);
    onsets.forEach((s, i) => {
      const chord = byOnset.get(s).sort((a, b) => a.midi - b.midi);
      let end = Math.max(...chord.map(c => c.end));
      if (i + 1 < onsets.length) end = Math.min(end, onsets[i + 1]);
      staffEvents[staff].push({ start: s, end, chord });
      lastEnd = Math.max(lastEnd, end);
      if (!stepMap.has(s)) stepMap.set(s, { pos: s, time: Infinity, R: [], L: [] });
      const st = stepMap.get(s);
      st.time = Math.min(st.time, ...chord.map(c => c.time ?? Infinity));
      st[hand] = chord.map(c => ({ midi: c.midi, finger: c.finger }));
    });
  }

  // measures
  const measures = [];
  let pos = 0, si = 0, cur = sigs[0];
  while (pos < Math.max(lastEnd, 1)) {
    while (si + 1 < sigs.length && sigs[si + 1].at <= pos) cur = sigs[++si];
    const len = Math.max(1, Math.round(cur.beats * 32 / cur.beatType) * (DIV / 8));
    measures.push({ start: pos, len, beats: cur.beats, beatType: cur.beatType });
    pos += len;
  }
  const keyAt = p => { let f = keys[0].fifths; for (const k of keys) if (k.at <= p) f = k.fifths; return f; };

  const steps = [...stepMap.values()].sort((a, b) => a.pos - b.pos);
  let mi = 0;
  for (const st of steps) {
    while (mi + 1 < measures.length && measures[mi + 1].start <= st.pos) mi++;
    st.measure = mi;
    if (!isFinite(st.time)) st.time = 0;
  }

  const out = [];
  out.push('<?xml version="1.0" encoding="UTF-8"?>',
    '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
    '<score-partwise version="3.1">',
    `<work><work-title>${esc(title)}</work-title></work>`,
    '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>',
    '<part id="P1">');

  const ptr = { 1: 0, 2: 0 };
  let prevFifths = null, prevSig = null;
  measures.forEach((m, mIdx) => {
    out.push(`<measure number="${mIdx + 1}">`);
    const fifths = keyAt(m.start);
    const sigStr = m.beats + "/" + m.beatType;
    if (mIdx === 0 || fifths !== prevFifths || sigStr !== prevSig) {
      out.push("<attributes>");
      if (mIdx === 0) out.push(`<divisions>${DIV}</divisions>`);
      if (mIdx === 0 || fifths !== prevFifths) out.push(`<key><fifths>${fifths}</fifths></key>`);
      if (mIdx === 0 || sigStr !== prevSig) out.push(`<time><beats>${m.beats}</beats><beat-type>${m.beatType}</beat-type></time>`);
      if (mIdx === 0) out.push('<staves>2</staves>',
        '<clef number="1"><sign>G</sign><line>2</line></clef>',
        '<clef number="2"><sign>F</sign><line>4</line></clef>');
      out.push("</attributes>");
    }
    prevFifths = fifths; prevSig = sigStr;
    const names = fifths < 0 ? FLAT_NAMES : SHARP_NAMES;

    for (const staff of [1, 2]) {
      if (staff === 2) out.push(`<backup><duration>${m.len}</duration></backup>`);
      const voice = staff === 1 ? 1 : 5;
      const mEnd = m.start + m.len;
      const all = staffEvents[staff];
      while (ptr[staff] < all.length && all[ptr[staff]].end <= m.start) ptr[staff]++;
      const evs = [];
      for (let k = ptr[staff]; k < all.length && all[k].start < mEnd; k++) evs.push(all[k]);
      if (!evs.length) {
        out.push(`<note><rest measure="yes"/><duration>${m.len}</duration><voice>${voice}</voice><staff>${staff}</staff></note>`);
        continue;
      }
      let p = m.start;
      const emitRest = (from, to) => {
        for (const [d, type, dots] of decompose(from - m.start, to - from))
          out.push(`<note><rest/><duration>${d}</duration><voice>${voice}</voice><type>${type}</type>${"<dot/>".repeat(dots)}<staff>${staff}</staff></note>`);
      };
      for (const ev of evs) {
        const s = Math.max(ev.start, m.start), e = Math.min(ev.end, mEnd);
        if (s > p) emitRest(p, s);
        const parts = decompose(s - m.start, e - s);
        parts.forEach(([d, type, dots], pi) => {
          const tieStart = pi < parts.length - 1 || ev.end > mEnd;
          const tieStop = pi > 0 || ev.start < m.start;
          const isFirstSegment = pi === 0 && ev.start >= m.start;
          ev.chord.forEach((c, ci) => {
            const [step, alter] = names[c.midi % 12];
            const octave = Math.floor(c.midi / 12) - 1;
            let x = "<note>";
            if (ci > 0) x += "<chord/>";
            x += `<pitch><step>${step}</step>${alter ? `<alter>${alter}</alter>` : ""}<octave>${octave}</octave></pitch>`;
            x += `<duration>${d}</duration>`;
            if (tieStop) x += '<tie type="stop"/>';
            if (tieStart) x += '<tie type="start"/>';
            x += `<voice>${voice}</voice><type>${type}</type>${"<dot/>".repeat(dots)}<staff>${staff}</staff>`;
            const nots = [];
            if (tieStop) nots.push('<tied type="stop"/>');
            if (tieStart) nots.push('<tied type="start"/>');
            if (isFirstSegment && c.finger)
              nots.push(`<technical><fingering placement="${staff === 1 ? "above" : "below"}">${c.finger}</fingering></technical>`);
            if (nots.length) x += `<notations>${nots.join("")}</notations>`;
            out.push(x + "</note>");
          });
        });
        p = e;
      }
      if (p < mEnd) emitRest(p, mEnd);
    }
    out.push("</measure>");
  });
  out.push("</part>", "</score-partwise>");
  return { xml: out.join("\n"), steps, measures, div: DIV };
}

const api = { buildMusicXML, esc };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.ScoreBuilder = api;
})(typeof self !== "undefined" ? self : this);
