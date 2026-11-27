// png-squeeze-01 entry v2: a lossless PNG re-encoder that squeezes screenshots
// by screening the legal PNG forms of each image (palette / grey / grey+alpha /
// RGB / RGBA, with a tRNS key when one transparent value allows it), screening
// per-row filter choices, adding the winning form's brute-force-filtered stream,
// and writing the winner with a strong optimal-parse deflate (long hash chains,
// up to three Pareto matches a position, DP rounds that keep the best parse by
// measured block bits; block layout follows the winning stream: one block for
// fixed-filter streams, 512 KiB blocks for adaptive ones).
// Pure Node built-ins, deterministic: fixed candidate order, no clock, no random.
import { deflateSync, inflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ---------------- CRC32 + PNG writer ---------------- */

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(buf) {
  let c = -1;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function chunk(type, data) {
  const out = new Uint8Array(data.length + 12);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

function pngOf(chunks) {
  let total = PNG_SIG.length;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const dv = new DataView(d.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  d[8] = 8; // bit depth 8
  d[9] = colourType;
  return d;
}

/* ---------------- PNG decoder (bit depth 8, non-interlaced) ---------------- */

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(bytes) {
  let pos = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let plte = null;
  let trns = null;
  const idat = [];
  let idatLen = 0;
  while (pos + 8 <= bytes.length) {
    const len = new DataView(bytes.buffer, bytes.byteOffset + pos, 4).getUint32(0);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      const dv = new DataView(bytes.buffer, bytes.byteOffset + pos + 8, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') {
      idat.push(data);
      idatLen += len;
    } else if (type === 'IEND') break;
    pos += 12 + len;
  }
  const joined = new Uint8Array(idatLen);
  let at = 0;
  for (const part of idat) {
    joined.set(part, at);
    at += part.length;
  }
  const raw = inflateSync(joined);
  // Fast path: an unfiltered RGBA input (the form the generator stores) is a
  // plain copy once the filter bytes are checked to be all zero.
  if (colourType === 6) {
    const stride0 = width * 4;
    let allZero = true;
    for (let y = 0; y < height; y++) {
      if (raw[y * (stride0 + 1)] !== 0) {
        allZero = false;
        break;
      }
    }
    if (allZero) {
      const rgba = new Uint8Array(width * height * 4);
      for (let y = 0; y < height; y++) {
        rgba.set(raw.subarray(y * (stride0 + 1) + 1, y * (stride0 + 1) + 1 + stride0), y * stride0);
      }
      return { rgba, width, height };
    }
  }
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  const stride = width * ch;
  const px = new Uint8Array(height * stride);
  let rp = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[rp++];
    const rowAt = y * stride;
    const upAt = rowAt - stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[rp++];
      const a = x >= ch ? px[rowAt + x - ch] : 0;
      const b = y > 0 ? px[upAt + x] : 0;
      const c = y > 0 && x >= ch ? px[upAt + x - ch] : 0;
      let out;
      if (f === 0) out = v;
      else if (f === 1) out = v + a;
      else if (f === 2) out = v + b;
      else if (f === 3) out = v + ((a + b) >> 1);
      else out = v + paeth(a, b, c);
      px[rowAt + x] = out & 0xff;
    }
  }
  // Expand to RGBA.
  const rgba = new Uint8Array(width * height * 4);
  const n = width * height;
  if (colourType === 6) rgba.set(px);
  else if (colourType === 2) {
    const key = trns && trns.length >= 6 ? [trns[1], trns[3], trns[5]] : null;
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = px[s];
      rgba[d + 1] = px[s + 1];
      rgba[d + 2] = px[s + 2];
      rgba[d + 3] = key && px[s] === key[0] && px[s + 1] === key[1] && px[s + 2] === key[2] ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns && trns.length >= 2 ? trns[1] : -1;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = px[i];
      rgba[d + 3] = px[i] === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = px[s];
      rgba[d + 3] = px[s + 1];
    }
  } else {
    // colour type 3
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const idx = px[i];
      rgba[d] = plte[idx * 3];
      rgba[d + 1] = plte[idx * 3 + 1];
      rgba[d + 2] = plte[idx * 3 + 2];
      rgba[d + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { rgba, width, height };
}

/* ---------------- Filters ---------------- */

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
    return;
  }
  for (let x = 0; x < n; x++) {
    const a = x >= bpp ? cur[x - bpp] : 0;
    const b = prev ? prev[x] : 0;
    const c = prev && x >= bpp ? prev[x - bpp] : 0;
    let pred;
    if (type === 1) pred = a;
    else if (type === 2) pred = b;
    else if (type === 3) pred = (a + b) >> 1;
    else pred = paeth(a, b, c);
    out[x] = (cur[x] - pred) & 0xff;
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

const pairSeen = new Uint32Array(65536);
let pairStamp = 0;
function pairsCost(row) {
  pairStamp++;
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const p = (row[i - 1] << 8) | row[i];
    if (pairSeen[p] !== pairStamp) {
      pairSeen[p] = pairStamp;
      n++;
    }
  }
  return n;
}

// Build the filtered byte stream of `samples` under `choice`:
// a fixed filter number 0..4, 'minsum'/'pairs' (per-row best by that cost), or
// 'brute' (per-row best by the true deflate size of the row after the stream so far).
function makeFiltered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trials = [];
  for (let t = 0; t < 5; t++) trials.push(new Uint8Array(stride));
  const bruteTrial = new Uint8Array(stride + 1);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let bestType = 0;
    let bestCost = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trials[t]);
      let cost;
      if (choice === 'minsum') cost = signedSum(trials[t]);
      else if (choice === 'pairs') cost = pairsCost(trials[t]);
      else {
        bruteTrial[0] = t;
        bruteTrial.set(trials[t], 1);
        const before = raw.subarray(Math.max(0, at - 32768), at);
        cost = deflateSync(bruteTrial, before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: before }).length;
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestType = t;
      }
    }
    raw[at] = bestType;
    raw.set(trials[bestType], at + 1);
  }
  return raw;
}

/* ---------------- Image analysis + forms ---------------- */

function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const word = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else counts.set(word, k + 1);
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.entries()].map(([word, count]) => ({
      rgba: [word & 0xff, (word >>> 8) & 0xff, (word >>> 16) & 0xff, (word >>> 24) & 0xff],
      word,
      count,
    }));
  }
  return { opaque, grey, colours };
}

function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    out[s] = rgba[d];
    if (ct === 4) out[s + 1] = rgba[d + 3];
    else if (ct === 2) {
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const tx = x.rgba[3] === 255 ? 1 : 0;
    const ty = y.rgba[3] === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const word = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
    indices[i] = index.get(word);
  }
  return { plte, trns, indices };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [0, 'minsum'] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  // Wide forms (RGB/RGBA) screen only the fixed filters 0/2/4: the per-row
  // adaptive stream is covered by the brute-force stream added later, whose
  // rows are chosen by true zlib size. Narrow forms keep the full choice list.
  const filters = bpp >= 3 ? [0, 2, 4] : [0, 2, 4, 'minsum'];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters });
  return forms;
}

/* ---------------- Screening + final encode ---------------- */

const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const FINAL_OPTS_LIST = [
  { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
  { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
];

function asU8(z) {
  return z instanceof Uint8Array && z.constructor === Uint8Array ? z : new Uint8Array(z.buffer, z.byteOffset, z.length);
}

function pngOfForm(width, height, form, idat) {
  const chunks = [chunk('IHDR', ihdrOf(width, height, form.colourType))];
  if (form.plte !== null) chunks.push(chunk('PLTE', form.plte));
  if (form.trns !== null) chunks.push(chunk('tRNS', form.trns));
  chunks.push(chunk('IDAT', idat));
  chunks.push(chunk('IEND', new Uint8Array(0)));
  return pngOf(chunks);
}

function chunkBytesOf(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function encodeImage(rgba, width, height) {
  // Screen every (form, filter choice) at zlib level 6, keep the two best.
  const screened = [];
  for (const form of formsOf(rgba)) {
    const overhead = chunkBytesOf(form);
    for (const choice of form.filters) {
      const data = makeFiltered(form.samples, width, height, form.bpp, choice);
      const z = deflateSync(data, SCREEN_OPTS);
      screened.push({ form, data, choice, bytes: z.length + overhead });
    }
  }
  screened.sort((a, b) => a.bytes - b.bytes);
  // Add a brute-force-filtered stream of the winning form (the reference
  // compressor's screen includes it too): each row's filter is the one whose
  // zlib size after the preceding 32 KiB is smallest.
  const winForm0 = screened[0].form;
  const sameForm = screened.filter((e) => e.form === winForm0);
  const lead = sameForm.length > 1 ? sameForm[1].bytes / sameForm[0].bytes : 1;
  let bruteData = null;
  if (lead < 1.1) {
    bruteData = makeFiltered(winForm0.samples, width, height, winForm0.bpp, 'brute');
    const bruteBytes = deflateSync(bruteData, SCREEN_OPTS).length + chunkBytesOf(winForm0);
    screened.push({ form: winForm0, data: bruteData, choice: 'brute', bytes: bruteBytes });
    screened.sort((a, b) => a.bytes - b.bytes);
  }
  // Final: write the winning stream with the strong custom deflate (long hash
  // chains, three Pareto matches a position, keep-best DP rounds) and keep
  // zlib level 9 as a safety net; palette winners also get the FILTERED
  // attempt, and a close runner-up form gets one level-9 attempt.
  let bestPng = null;
  const consider = (form, z) => {
    const png = pngOfForm(width, height, form, asU8(z));
    if (bestPng === null || png.length < bestPng.length) bestPng = png;
  };
  const winner = screened[0];
  // Block layout follows the winning stream's nature, by work only: a stream
  // from a fixed filter has near-uniform statistics, so one block with more
  // DP rounds wins; an adaptive (per-row) stream's statistics shift along the
  // image, so 512 KiB blocks with fresh tables win. Small streams are single
  // blocks in any case.
  let strongOpts;
  let strongBlock;
  if (winner.data.length <= 1500000) {
    strongBlock = 0;
    strongOpts = { chain: 128, multi: 2, rounds: 2 };
  } else if (typeof winner.choice === 'number') {
    strongBlock = 0;
    strongOpts = { chain: 128, multi: 2, rounds: 2 };
  } else {
    strongBlock = 512 * 1024;
    strongOpts = { chain: 128, multi: 2, rounds: 2 };
  }
  consider(winner.form, deflateCustom(winner.data, strongBlock, strongOpts));
  consider(winner.form, deflateSync(winner.data, FINAL_OPTS_LIST[0]));
  if (winner.form.colourType === 3) {
    consider(winner.form, deflateSync(winner.data, FINAL_OPTS_LIST[1]));
  }
  const runner = screened.find((s) => s.form !== winner.form);
  if (runner && runner.bytes <= winner.bytes * 1.05 + 64) {
    consider(runner.form, deflateSync(runner.data, FINAL_OPTS_LIST[0]));
  }
  return bestPng;
}


/* ---------------- Custom optimal-parse deflate (zopfli-lite) ---------------- */
// Zopfli-lite: optimal-parsing deflate with length-limited dynamic Huffman codes,
// optional fixed-size block splitting (per-block tables). Exports deflateCustom.

const LENGTH_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_CODE_OF = new Int16Array(259);
const LEN_EXTRA_OF = new Int16Array(259);
for (let code = 0; code < 29; code++) {
  const base = LENGTH_BASE[code];
  const span = code === 28 ? 1 : 1 << LENGTH_EXTRA[code];
  for (let l = base; l < base + span && l <= 258; l++) {
    LEN_CODE_OF[l] = 257 + code;
    LEN_EXTRA_OF[l] = LENGTH_EXTRA[code];
  }
}
const DIST_CODE_OF = new Int16Array(32769);
const DIST_EXTRA_OF = new Int16Array(32769);
for (let code = 0; code < 30; code++) {
  const base = DIST_BASE[code];
  const span = 1 << DIST_EXTRA[code];
  for (let d = base; d < base + span && d <= 32768; d++) {
    DIST_CODE_OF[d] = code;
    DIST_EXTRA_OF[d] = DIST_EXTRA[code];
  }
}

/* ---------- length-limited Huffman code lengths (package-merge) ---------- */

function codeLengthsFromFreq(freq, limit) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  const base = syms
    .map((s) => ({ w: freq[s], m: new Map([[s, 1]]), tie: s }))
    .sort((a, b) => a.w - b.w || a.tie - b.tie);
  let list = base;
  for (let round = 1; round < limit; round++) {
    const packed = [];
    for (let i = 0; i + 1 < list.length; i += 2) {
      const a = list[i];
      const b = list[i + 1];
      const m = new Map(a.m);
      for (const [s, c] of b.m) m.set(s, (m.get(s) || 0) + c);
      packed.push({ w: a.w + b.w, m, tie: a.tie });
    }
    const merged = [];
    let i = 0;
    let j = 0;
    while (i < base.length || j < packed.length) {
      if (j >= packed.length || (i < base.length && base[i].w <= packed[j].w)) merged.push(base[i++]);
      else merged.push(packed[j++]);
    }
    list = merged;
  }
  const take = 2 * syms.length - 2;
  for (let i = 0; i < take && i < list.length; i++) {
    for (const [s, c] of list[i].m) lengths[s] += c;
  }
  return lengths;
}

function canonicalCodes(lengths) {
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Int32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const next = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    next[bits] = code;
  }
  const codes = new Int32Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) codes[s] = next[lengths[s]]++;
  }
  return codes;
}

/* ---------- LZ77 match finding (hash chains) ---------- */

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_CHAIN = 32;

function findMatches(data, chainLimit = MAX_CHAIN, multi = 0) {
  const n = data.length;
  const mlen = new Uint16Array(n);
  const mdist = new Uint16Array(n);
  const mlenB = multi > 0 ? new Uint16Array(n) : null;
  const mdistB = multi > 0 ? new Uint16Array(n) : null;
  const mlenC = multi > 1 ? new Uint16Array(n) : null;
  const mdistC = multi > 1 ? new Uint16Array(n) : null;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const fl = [];
  const fd = [];
  for (let i = 0; i < n; i++) {
    const maxLen = Math.min(258, n - i);
    if (maxLen < 3) break;
    const h = (((data[i] * 251 + data[i + 1]) * 251 + data[i + 2]) * 2654435761 >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
    let cand = head[h];
    let bestLen = 0;
    let bestDist = 0;
    let steps = 0;
    fl.length = 0;
    fd.length = 0;
    while (cand !== -1 && steps < chainLimit) {
      const dist = i - cand;
      if (dist > 32768) break;
      if (data[cand + bestLen] === data[i + bestLen]) {
        let l = 0;
        while (l < maxLen && data[cand + l] === data[i + l]) l++;
        if (l > bestLen) {
          if (multi > 0) {
            fl.push(l);
            fd.push(dist);
          }
          bestLen = l;
          bestDist = dist;
          if (l >= maxLen || l >= 96) break;
        }
      }
      cand = prev[cand];
      steps++;
    }
    if (bestLen >= 3) {
      mlen[i] = bestLen;
      mdist[i] = bestDist;
      if (multi > 0 && fl.length > 1) {
        // Frontier entries before the longest: shorter matches at smaller dists.
        mlenB[i] = fl[0];
        mdistB[i] = fd[0];
        if (multi > 1 && fl.length > 2) {
          mlenC[i] = fl[1];
          mdistC[i] = fd[1];
        }
      }
    }
    prev[i] = head[h];
    head[h] = i;
  }
  return { mlen, mdist, mlenB, mdistB, mlenC, mdistC };
}

/* ---------- Parsing (greedy seed + optimal DP) over [start, end) ---------- */

function candidateLengths(ml, out) {
  out.length = 0;
  const top = Math.min(ml, 258);
  for (let l = 3; l <= Math.min(top, 10); l++) out.push(l);
  for (let code = 8; code < 29; code++) {
    const bandTop = code === 28 ? 258 : LENGTH_BASE[code] + (1 << LENGTH_EXTRA[code]) - 1;
    if (bandTop > 10 && bandTop < top) out.push(bandTop);
  }
  if (top > 10) out.push(top);
  return out;
}

function candidateLengthsShort(ml, out) {
  out.length = 0;
  const top = Math.min(ml, 258);
  for (let l = 3; l <= Math.min(top, 6); l++) out.push(l);
  for (let code = 8; code < 29; code++) {
    const bandTop = code === 28 ? 258 : LENGTH_BASE[code] + (1 << LENGTH_EXTRA[code]) - 1;
    if (bandTop > 10 && bandTop < top) out.push(bandTop);
  }
  if (top > 6) out.push(top);
  return out;
}

function greedyTokens(data, mlen, mdist, start, end) {
  const tokens = [];
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  let i = start;
  while (i < end) {
    const ml = Math.min(mlen[i], end - i);
    if (ml >= 3) {
      tokens.push(-ml, mdist[i]);
      litFreq[LEN_CODE_OF[ml]]++;
      distFreq[DIST_CODE_OF[mdist[i]]]++;
      i += ml;
    } else {
      tokens.push(data[i]);
      litFreq[data[i]]++;
      i++;
    }
  }
  litFreq[256]++;
  return { tokens, litFreq, distFreq };
}

function parseOptimal(data, M, litLen, distLen, start, end, scratch) {
  const { mlen, mdist, mlenB, mdistB, mlenC, mdistC } = M;
  const cost = scratch.cost;
  const pickLen = scratch.pickLen;
  const pickDist = scratch.pickDist;
  const lenCost = scratch.lenCost;
  const distCost = scratch.distCost;
  for (let l = 3; l <= 258; l++) lenCost[l] = litLen[LEN_CODE_OF[l]] + LEN_EXTRA_OF[l];
  for (let d = 1; d <= 32768; d++) distCost[d] = distLen[DIST_CODE_OF[d]] + DIST_EXTRA_OF[d];
  const cand = scratch.cand;
  cost[end] = 0;
  for (let i = end - 1; i >= start; i--) {
    let best = litLen[data[i]] + cost[i + 1];
    let bl = 0;
    let bd = 0;
    const ml = Math.min(mlen[i], end - i);
    if (ml >= 3) {
      const dc = distCost[mdist[i]];
      candidateLengths(ml, cand);
      for (let k = 0; k < cand.length; k++) {
        const l = cand[k];
        const c = dc + lenCost[l] + cost[i + l];
        if (c < best) {
          best = c;
          bl = l;
          bd = mdist[i];
        }
      }
      if (mlenB !== null && mlenB[i] >= 3 && ml < 32) {
        const mlB = Math.min(mlenB[i], end - i);
        if (mlB >= 3) {
          const dcB = distCost[mdistB[i]];
          candidateLengthsShort(mlB, cand);
          for (let k = 0; k < cand.length; k++) {
            const l = cand[k];
            const c = dcB + lenCost[l] + cost[i + l];
            if (c < best) {
              best = c;
              bl = l;
              bd = mdistB[i];
            }
          }
        }
        if (mlenC !== null && mlenC[i] >= 3) {
          const mlC = Math.min(mlenC[i], end - i);
          if (mlC >= 3) {
            const dcC = distCost[mdistC[i]];
            candidateLengthsShort(mlC, cand);
            for (let k = 0; k < cand.length; k++) {
              const l = cand[k];
              const c = dcC + lenCost[l] + cost[i + l];
              if (c < best) {
                best = c;
                bl = l;
                bd = mdistC[i];
              }
            }
          }
        }
      }
    }
    cost[i] = best;
    pickLen[i] = bl;
    pickDist[i] = bd;
  }
  const tokens = [];
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  let i = start;
  while (i < end) {
    const l = pickLen[i];
    if (l === 0) {
      tokens.push(data[i]);
      litFreq[data[i]]++;
      i++;
    } else {
      tokens.push(-l, pickDist[i]);
      litFreq[LEN_CODE_OF[l]]++;
      distFreq[DIST_CODE_OF[pickDist[i]]]++;
      i += l;
    }
  }
  litFreq[256]++;
  return { tokens, litFreq, distFreq };
}

function tablesFromFreq(litFreq, distFreq) {
  const lf = Float64Array.from(litFreq);
  const df = Float64Array.from(distFreq);
  let usedDist = 0;
  for (let i = 0; i < 32; i++) if (df[i] > 0) usedDist++;
  if (usedDist < 2) df[0] += 1;
  return { litLen: codeLengthsFromFreq(lf, 15), distLen: codeLengthsFromFreq(df, 15) };
}

/* ---------- Bit writer ---------- */

class BitWriter {
  constructor() {
    this.bytes = [];
    this.acc = 0;
    this.nbits = 0;
  }
  bits(value, count) {
    this.acc |= value << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  code(codeValue, length) {
    let rev = 0;
    for (let i = 0; i < length; i++) rev = (rev << 1) | ((codeValue >>> i) & 1);
    this.bits(rev, length);
  }
  finish() {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

/* ---------- Dynamic block emission ---------- */

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function rleLengths(seq) {
  const out = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    i += run;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        out.push([18, take]);
        r -= take;
      }
      if (r >= 3) {
        out.push([17, r]);
        r = 0;
      }
      while (r > 0) {
        out.push([0, 0]);
        r--;
      }
    } else {
      out.push([v, 0]);
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        out.push([16, take]);
        r -= take;
      }
      while (r > 0) {
        out.push([v, 0]);
        r--;
      }
    }
  }
  return out;
}

function emitDynamicBlock(bw, tokens, litLen, distLen, isFinal) {
  const litCodes = canonicalCodes(litLen);
  const distCodes = canonicalCodes(distLen);
  let hlit = 288;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 32;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  const seq = [];
  for (let i = 0; i < hlit; i++) seq.push(litLen[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLen[i]);
  const rle = rleLengths(seq);
  const clFreq = new Float64Array(19);
  for (const [sym] of rle) clFreq[sym]++;
  const clLen = codeLengthsFromFreq(clFreq, 7);
  let usedCl = 0;
  let theOne = -1;
  for (let i = 0; i < 19; i++) if (clLen[i] > 0) { usedCl++; theOne = i; }
  if (usedCl === 1) {
    for (let i = 0; i < 19; i++) {
      if (clLen[i] === 0) { clLen[i] = clLen[theOne]; break; }
    }
  }
  const clCodes = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;

  bw.bits(isFinal ? 1 : 0, 1);
  bw.bits(2, 2);
  bw.bits(hlit - 257, 5);
  bw.bits(hdist - 1, 5);
  bw.bits(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) bw.bits(clLen[CL_ORDER[i]], 3);
  for (const [sym, extra] of rle) {
    bw.code(clCodes[sym], clLen[sym]);
    if (sym === 16) bw.bits(extra - 3, 2);
    else if (sym === 17) bw.bits(extra - 3, 3);
    else if (sym === 18) bw.bits(extra - 11, 7);
  }
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok >= 0) {
      bw.code(litCodes[tok], litLen[tok]);
    } else {
      const l = -tok;
      const d = tokens[++t];
      const lc = LEN_CODE_OF[l];
      bw.code(litCodes[lc], litLen[lc]);
      const le = LEN_EXTRA_OF[l];
      if (le > 0) bw.bits(l - LENGTH_BASE[lc - 257], le);
      const dc = DIST_CODE_OF[d];
      bw.code(distCodes[dc], distLen[dc]);
      const de = DIST_EXTRA_OF[d];
      if (de > 0) bw.bits(d - DIST_BASE[dc], de);
    }
  }
  bw.code(litCodes[256], litLen[256]);
}

/* ---------- adler32 + zlib framing ---------- */

function adler32(data) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/* A writer that only counts bits: measures a block's exact emitted size. */
class CountingWriter {
  constructor() {
    this.n = 0;
  }
  bits(value, count) {
    this.n += count;
  }
  code(codeValue, length) {
    this.n += length;
  }
}

function deflateCustom(data, blockSize = 0, opts = {}) {
  const chain = opts.chain ?? 128;
  const multi = opts.multi ?? 2;
  const maxRounds = opts.rounds ?? 4;
  const n = data.length;
  const M = findMatches(data, chain, multi);
  const { mlen, mdist } = M;
  const scratch = {
    cost: new Float64Array(n + 1),
    pickLen: new Int32Array(n + 1),
    pickDist: new Int32Array(n + 1),
    lenCost: new Float64Array(259),
    distCost: new Float64Array(32769),
    cand: [],
  };
  const bs = blockSize > 0 ? blockSize : n;
  const bw = new BitWriter();
  for (let start = 0; start < n; start += bs) {
    const end = Math.min(n, start + bs);
    const isFinal = end === n;
    let model = greedyTokens(data, mlen, mdist, start, end);
    let best = null;
    let bestBits = Infinity;
    let stale = 0;
    for (let round = 0; round < maxRounds; round++) {
      const modelTables = tablesFromFreq(model.litFreq, model.distFreq);
      const parsed = parseOptimal(data, M, modelTables.litLen, modelTables.distLen, start, end, scratch);
      const finalTables = tablesFromFreq(parsed.litFreq, parsed.distFreq);
      const counter = new CountingWriter();
      emitDynamicBlock(counter, parsed.tokens, finalTables.litLen, finalTables.distLen, isFinal);
      if (counter.n < bestBits) {
        bestBits = counter.n;
        best = { tokens: parsed.tokens, litLen: finalTables.litLen, distLen: finalTables.distLen };
        stale = 0;
      } else if (++stale >= 2) {
        break; // Two rounds without beating the best parse kept: stop (deterministic).
      }
      model = parsed;
    }
    emitDynamicBlock(bw, best.tokens, best.litLen, best.distLen, isFinal);
  }
  const body = bw.finish();
  const out = new Uint8Array(body.length + 6);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(body, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

/* ---------------- Main ---------------- */

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const { rgba, width, height } = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), encodeImage(rgba, width, height));
}
