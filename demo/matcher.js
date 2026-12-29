/* RaCo keypoints with ALIKED descriptors, matched by LightGlue, in a web worker of their own (demo/aligner.js).
   The networks in demo/matcher/ are made by scripts/export_matcher.py: https://github.com/cvg/RaCo (Apache 2.0),
   https://github.com/Shiaoming/ALIKED (BSD 3-Clause), https://github.com/cvg/LightGlue (Apache 2.0).

   in: { id, step, ... }, out: { id, ...result } or { id, error }
     load      { phone } -> { usable }
     describe  { i, small: { rgb, w, h } }: rgb has 3 x h x w numbers from 0 to 1, w and h are multiples of 32
     match     { i } -> { pairs }: [[x, y in photo i, x, y in photo i - 1], ...] in pixels of the small photos */
'use strict';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/', FILES = ['raco', 'aliked', 'lightglue'], VERSION = '00584f86';
const POINTS = 512, SURE = 0.1;
let nets = null; const seen = new Map();
const tensor = (d, dims) => new ort.Tensor('float32', d, dims);

async function start(phone) {
  const adapter = self.navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
  const gpu = !!adapter && !(adapter.info && adapter.info.isFallbackAdapter);
  if (!gpu) return false;              // on the processor they take seconds per photo, AKAZE alone is nearly as good
  importScripts(ORT + 'ort.webgpu.min.js');
  ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
  const files = await Promise.all(FILES.map(async f => { const r = await fetch(`matcher/${f}.onnx?v=${VERSION}`); if (!r.ok) throw new Error(`${f}.onnx: ${r.status}`); return new Uint8Array(await r.arrayBuffer()); }));
  const got = {};
  for (let i = 0; i < FILES.length; i++) got[FILES[i]] = await ort.InferenceSession.create(files[i], { executionProviders: ['webgpu'], ...(phone ? { extra: { ep: { webgpuexecutionprovider: { maxNumPendingDispatches: '4' } } } } : {}) });
  nets = got; return true;
}

function keypoints(map, w, h) {        // the highest local maxima, moved to the centre of their 3 x 3 neighbourhood
  const top = [], at = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 0 : map[y * w + x];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = map[y * w + x]; let highest = true;
    for (let q = Math.max(0, y - 1); q <= Math.min(h - 1, y + 1) && highest; q++) for (let p = Math.max(0, x - 1); p <= Math.min(w - 1, x + 1); p++) if (map[q * w + p] > v) { highest = false; break; }
    if (highest) top.push(y * w + x);
  }
  top.sort((a, b) => map[b] - map[a]);
  const n = Math.min(POINTS, top.length), out = new Float32Array(2 * n);
  for (let k = 0; k < n; k++) {
    const x = top[k] % w, y = Math.floor(top[k] / w), v = map[top[k]]; let sum = 0, sx = 0, sy = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const e = Math.exp((at(x + dx, y + dy) - v) / 0.5); sum += e; sx += e * dx; sy += e * dy; }
    out[2*k] = x + sx / sum; out[2*k + 1] = y + sy / sum;
  }
  return out;
}
async function describe(rgb, w, h) {
  const image = tensor(rgb, [1, 3, h, w]), logits = (await nets.raco.run({ image })).logits.data, points = keypoints(logits, w, h), n = points.length / 2;
  if (n < POINTS) return null;         // LightGlue was exported for a fixed number of points
  const descriptors = (await nets.aliked.run({ image, points: tensor(points, [n, 2]) })).descriptors.data.slice();
  const half = Math.max(w, h) / 2, where = points.map((v, i) => (v + 0.5 - (i % 2 ? h : w) / 2) / half);
  return { points, descriptors, where };
}
async function match(a, b) {
  if (!a || !b) return [];
  const r = await nets.lightglue.run({ points0: tensor(a.where, [POINTS, 2]), points1: tensor(b.where, [POINTS, 2]), descriptors0: tensor(a.descriptors, [POINTS, 128]), descriptors1: tensor(b.descriptors, [POINTS, 128]) });
  const partner = r.matches.data, score = r.scores.data, out = [];
  for (let i = 0; i < POINTS; i++) if (partner[i] >= 0 && score[i] > SURE) out.push([a.points[2*i], a.points[2*i + 1], b.points[2*partner[i]], b.points[2*partner[i] + 1]]);
  if (out.some(p => !p.every(Number.isFinite))) throw new Error('LightGlue gave no numbers');
  return out;
}
const STEPS = {
  async load({ phone }) { return { usable: !!nets || await start(phone) }; },
  async describe({ i, small }) { seen.set(i, await describe(small.rgb, small.w, small.h)); return {}; },
  async match({ i }) { return { pairs: await match(seen.get(i), seen.get(i - 1)) }; },
  async forget() { seen.clear(); return {}; },
};
let queue = Promise.resolve();         // one network at a time
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try { postMessage({ id: data.id, ...await STEPS[data.step](data) }); }
    catch (e) { postMessage({ id: data.id, error: String(e.message || e) }); }
  });
};
