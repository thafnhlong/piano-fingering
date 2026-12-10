/* Tolerant Standard MIDI File parser
 * (RIFF/RMID wrappers, wrong chunk lengths, truncated tracks, running status,
 *  junk chunks, SMPTE division, format 0/1/2; tracks are split by channel). */
(function (root) {
"use strict";
const GM_FAMILIES = ["Piano","Chromatic Perc.","Organ","Guitar","Bass","Strings","Ensemble","Brass",
  "Reed","Pipe","Synth Lead","Synth Pad","Synth FX","Ethnic","Percussive","Sound FX"];

function parseMidi(buffer) {
  const d = new Uint8Array(buffer);
  const findTag = (tag, from) => {
    const c = [...tag].map(ch => ch.charCodeAt(0));
    for (let i = from; i <= d.length - 4; i++)
      if (d[i] === c[0] && d[i + 1] === c[1] && d[i + 2] === c[2] && d[i + 3] === c[3]) return i;
    return -1;
  };
  const u32 = p => ((d[p] << 24) | (d[p + 1] << 16) | (d[p + 2] << 8) | d[p + 3]) >>> 0;
  const u16 = p => (d[p] << 8) | d[p + 1];

  const h = findTag("MThd", 0);
  if (h < 0) throw new Error("Không tìm thấy header MThd — đây không phải file MIDI chuẩn.");
  const hlen = Math.max(6, u32(h + 4));
  const format = u16(h + 8);
  let division = u16(h + 12);
  let ppq;
  let smpte = false;
  if (division & 0x8000) { // SMPTE timing
    const fps = 256 - (division >> 8), tpf = division & 0xff;
    ppq = (fps * tpf) / 2; smpte = true; // equivalent PPQ at a fixed 120 bpm
  } else ppq = division || 480;

  // --- collect raw track byte ranges
  const ranges = [];
  let p = h + 8 + hlen;
  while (p < d.length - 8) {
    const id = String.fromCharCode(d[p], d[p + 1], d[p + 2], d[p + 3]);
    if (id === "MTrk") {
      const len = u32(p + 4);
      const start = p + 8;
      let end = Math.min(start + len, d.length);
      // if the declared length is wrong, the next MTrk tells us where this one really ends
      const next = findTag("MTrk", start);
      if (len === 0 || (next > 0 && next < end)) end = next > 0 ? next : d.length;
      ranges.push([start, end]);
      p = end;
    } else if (/^[\x20-\x7e]{4}$/.test(id) && u32(p + 4) < d.length) {
      p += 8 + u32(p + 4); // unknown but valid-looking chunk: skip it
    } else {
      const next = findTag("MTrk", p + 1);
      if (next < 0) break;
      p = next;
    }
  }
  if (!ranges.length) throw new Error("File MIDI không có track nào (MTrk).");

  const tempos = [], timeSigs = [], keySigs = [];
  const groups = new Map(); // key "track:channel" -> group
  const trackNames = [];

  ranges.forEach(([start, end], ti) => {
    let q = start, tick = 0, running = 0;
    const open = new Map(); // (ch<<7|pitch) -> [{tick, vel}]
    const program = new Array(16).fill(0);
    let name = "";
    const vlq = () => {
      let v = 0;
      for (let k = 0; k < 4 && q < end; k++) {
        const b = d[q++];
        v = (v << 7) | (b & 0x7f);
        if (!(b & 0x80)) break;
      }
      return v;
    };
    const group = ch => {
      const key = ti + ":" + ch;
      if (!groups.has(key)) groups.set(key, { track: ti, channel: ch, notes: [], program: program[ch] });
      return groups.get(key);
    };
    const close = (ch, pitch, atTick) => {
      const k = (ch << 7) | pitch;
      const st = open.get(k);
      if (!st || !st.length) return;
      const on = st.shift();
      group(ch).notes.push({ midi: pitch, ticks: on.tick, durationTicks: Math.max(1, atTick - on.tick), velocity: on.vel });
    };
    while (q < end) {
      tick += vlq();
      if (q >= end) break;
      let status = d[q];
      if (status & 0x80) { q++; } else if (running) { status = running; } else { q++; continue; }
      if (status === 0xff) {
        const type = d[q++];
        const len = vlq();
        const s = q;
        q = Math.min(q + len, end);
        if (type === 0x2f) break;
        if (type === 0x51 && len >= 3) tempos.push({ ticks: tick, uspq: (d[s] << 16) | (d[s + 1] << 8) | d[s + 2] });
        else if (type === 0x58 && len >= 2) timeSigs.push({ ticks: tick, timeSignature: [d[s] || 4, Math.pow(2, d[s + 1])] });
        else if (type === 0x59 && len >= 2) keySigs.push({ ticks: tick, fifths: Math.max(-7, Math.min(7, (d[s] << 24) >> 24)) });
        else if (type === 0x03 && !name) name = new TextDecoder("latin1").decode(d.subarray(s, q)).replace(/[\x00-\x1f\x7f]/g, "").trim();
      } else if (status === 0xf0 || status === 0xf7) {
        const len = vlq(); q = Math.min(q + len, end);
      } else if (status >= 0xf8) {
        // realtime byte: no data
      } else if (status >= 0xf1) {
        q += status === 0xf2 ? 2 : (status === 0xf1 || status === 0xf3) ? 1 : 0;
      } else {
        running = status;
        const kind = status & 0xf0, ch = status & 0x0f;
        if (kind === 0xc0 || kind === 0xd0) {
          const a = d[q++] & 0x7f;
          if (kind === 0xc0) program[ch] = a;
        } else {
          const a = d[q++] & 0x7f, b = d[q++] & 0x7f;
          if (kind === 0x90 && b > 0) {
            const k = (ch << 7) | a;
            if (!open.has(k)) open.set(k, []);
            if (open.get(k).length) close(ch, a, tick); // re-strike: end previous note
            open.get(k).push({ tick, vel: b });
            group(ch).program = program[ch];
          } else if (kind === 0x80 || kind === 0x90) {
            close(ch, a, tick);
          }
        }
      }
    }
    for (const [k, st] of open) while (st.length) close(k >> 7, k & 0x7f, Math.max(tick, st[0].tick + ppq));
    trackNames[ti] = name;
  });

  // --- tempo map: ticks -> seconds
  if (smpte) tempos.length = 0;
  tempos.sort((a, b) => a.ticks - b.ticks);
  if (!tempos.length || tempos[0].ticks > 0) tempos.unshift({ ticks: 0, uspq: 500000 });
  let acc = 0;
  tempos.forEach((t, i) => {
    if (i) acc += ((t.ticks - tempos[i - 1].ticks) / ppq) * tempos[i - 1].uspq / 1e6;
    t.sec = acc;
  });
  const toSec = tk => {
    let lo = 0, hi = tempos.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (tempos[m].ticks <= tk) lo = m; else hi = m - 1; }
    const t = tempos[lo];
    return t.sec + ((tk - t.ticks) / ppq) * t.uspq / 1e6;
  };

  const chansPerTrack = {};
  for (const g of groups.values()) if (g.notes.length) chansPerTrack[g.track] = (chansPerTrack[g.track] || 0) + 1;
  const tracks = [...groups.values()].filter(g => g.notes.length).map(g => {
    g.notes.sort((a, b) => a.ticks - b.ticks || a.midi - b.midi);
    for (const n of g.notes) { n.time = toSec(n.ticks); n.duration = Math.max(0.01, toSec(n.ticks + n.durationTicks) - n.time); }
    const percussion = g.channel === 9;
    let label = trackNames[g.track] || `Track ${g.track + 1}`;
    if (chansPerTrack[g.track] > 1) label += ` · kênh ${g.channel + 1}`;
    return { name: label, instrument: percussion ? "Drums" : GM_FAMILIES[g.program >> 3], percussion, notes: g.notes };
  });

  const dedupe = arr => arr.sort((a, b) => a.ticks - b.ticks)
    .filter((x, i, a) => i === a.length - 1 || a[i + 1].ticks !== x.ticks);
  return { format, ppq, tracks, timeSigs: dedupe(timeSigs), keySigs: dedupe(keySigs), title: trackNames[0] || "" };
}

const api = { parseMidi };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.MidiParser = api;
})(typeof self !== "undefined" ? self : this);
