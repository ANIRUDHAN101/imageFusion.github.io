/* Runs the mask network on the graphics chip (WebGPU) if the browser offers one, otherwise on the processor.

   Network.load(model url) -> Promise
   Network.run(a, b, w, h, onTile) -> Promise of Float32Array(w * h): share of photo b; a and b are RGB numbers
       (3 x h x w, 0 to 1). The network sees 256 x 256 pixels. More are done in overlapping tiles, which gives the same
       result and keeps the memory small. If onTile() gives false, it stops and returns null.
   Network.tiles(w, h) -> number of tiles
   Network.device -> 'graphics chip' or 'processor', Network.parallel -> how many tiles are done at once */
window.Network = (() => {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
  const SIZE = 256, OVERLAP = 32;
  const phone = matchMedia('(pointer: coarse)').matches;
  const CORES = Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, phone || navigator.deviceMemory < 8 ? 2 : 4));      // each needs about 0.5 GB
  let model, session = null, gpu = false, broken = false;

  const script = src => new Promise((resolve, reject) => {
    const s = document.createElement('script'); s.src = src; s.onload = resolve;
    s.onerror = () => { s.remove(); reject(new Error('Could not load ' + src)); }; document.head.append(s);
  });
  async function hasGpu() {
    if (!navigator.gpu) return false;
    for (const wait of [0, 400, 1000]) {   // while the browser starts, it can answer "none" although there is one
      await new Promise(r => setTimeout(r, wait));
      try {
        const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (a) return !(a.info && a.info.isFallbackAdapter) && !a.isFallbackAdapter;     // a fallback adapter is slow software
      } catch (e) { /* ask again */ }
    }
    return false;
  }
  // Phones: free memory more often. Slower, but the browser closes a page that takes too much.
  const extra = phone ? { extra: { ep: { webgpuexecutionprovider: { maxNumPendingDispatches: '4' } } } } : {};
  const create = where => ort.InferenceSession.create(model, { executionProviders: [where], ...extra });
  async function raw(a, b) {
    const w = SIZE, h = SIZE;
    const t = d => new ort.Tensor('float32', d, [1, 3, h, w]);
    const out = (await session.run({ image_a: t(a), image_b: t(b) })).weights;
    return new Float32Array(out.data.subarray(2 * w * h, 3 * w * h));       // three maps: share of a, zeros, share of b
  }
  // A faulty driver can return nonsense without an error. Two easy photos with a known answer: noise on one half each.
  async function works() {
    const n = SIZE, a = new Float32Array(3 * n * n), b = new Float32Array(3 * n * n); let seed = 1;
    for (let i = 0; i < n * n; i++) {
      seed = seed * 48271 % 2147483647; const v = seed / 2147483647, left = i % n < n / 2;
      for (let c = 0; c < 3; c++) { a[c * n * n + i] = left ? v : .5; b[c * n * n + i] = left ? .5 : v; }
    }
    for (let k = 0; k < 2; k++) {
      const s = await raw(a, b); let l = 0, r = 0;
      for (let y = 32; y < n - 32; y++) for (let x = 32; x < 96; x++) { l += s[y * n + x]; r += s[y * n + x + 128]; }
      const m = 64 * (n - 64); if (!(l / m < .2 && r / m > .8)) return false;
    }
    return !broken;
  }

  /* ---------- processor: one worker per core, started when there is work for it ---------- */
  let cores = [], idle = [], line = [], count = 0;
  function addCore() {
    const worker = new Worker('demo/network-worker.js?v=ce9af9e8'), waiting = new Map();
    worker.onmessage = ({ data }) => { const w = waiting.get(data.id); waiting.delete(data.id); if (data.error) w.reject(new Error(data.error)); else w.resolve(data.share); };
    worker.onerror = e => { waiting.forEach(w => w.reject(new Error(e.message || 'the network stopped'))); waiting.clear(); };
    const ask = data => new Promise((resolve, reject) => { waiting.set(++count, { resolve, reject }); worker.postMessage({ id: count, ...data }); });
    const core = { ask }; cores.push(core);
    core.ready = ask({ model }).then(() => { idle.push(core); next(); }, e => {      // for example too little memory: go on with the others
      cores = cores.filter(c => c !== core); worker.terminate();
      if (!cores.length) { line.forEach(w => w.reject(e)); line = []; } throw e;
    });
    core.ready.catch(() => {});
    return core.ready;
  }
  function next() {
    while (line.length && idle.length) {
      const core = idle.pop(), w = line.shift();
      core.ask({ a: w.a, b: w.b }).then(w.resolve, w.reject).finally(() => { idle.push(core); next(); });
    }
  }
  function onProcessor(a, b) {
    return new Promise((resolve, reject) => {
      line.push({ a, b, resolve, reject }); next();
      if (line.length && cores.length < CORES) addCore();
    });
  }
  async function useProcessor() {
    gpu = false; model = new URL(model, location.href).href;
    if (!cores.length) await addCore();
  }

  async function load(url) {
    model = url; gpu = await hasGpu();
    if (gpu) {
      try {
        await script(ORT + 'ort.webgpu.min.js'); ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
        session = await create('webgpu');
        const device = await ort.env.webgpu.device;
        if (device && device.addEventListener) device.addEventListener('uncapturederror', () => { broken = true; });
        if (!await works()) throw new Error('wrong answers');
      } catch (e) { console.warn('The graphics chip cannot be used:', e); await useProcessor(); }
    } else await useProcessor();
  }
  async function one(a, b) {
    if (gpu) {
      try {
        const out = await raw(a, b);
        await new Promise(r => setTimeout(r, 0));     // errors of the graphics chip are reported a moment later
        if (!broken && out.every(Number.isFinite)) return out;
        console.warn('The graphics chip reported an error, using the processor');
      } catch (e) { console.warn('The graphics chip failed, using the processor:', e); }
      await useProcessor();
    }
    return onProcessor(a, b);
  }
  const starts = n => { const k = Math.max(1, Math.ceil((n - SIZE) / (SIZE - OVERLAP)) + 1); return Array.from({ length: k }, (_, i) => k > 1 ? Math.round(i * (n - SIZE) / (k - 1)) : 0); };
  const tiles = (w, h) => starts(w).length * starts(h).length;
  async function run(a, b, w, h, onTile = () => true) {
    if (w === SIZE && h === SIZE) return one(a, b);
    const sum = new Float32Array(w * h), weight = new Float32Array(w * h), near = i => Math.min(i + 1, SIZE - i, OVERLAP);
    const cut = (d, x0, y0) => { const o = new Float32Array(3 * SIZE * SIZE); for (let c = 0; c < 3; c++) for (let y = 0; y < SIZE; y++) { const from = c * w * h + (y0 + y) * w + x0; o.set(d.subarray(from, from + SIZE), (c * SIZE + y) * SIZE); } return o; };
    const places = starts(h).flatMap(y0 => starts(w).map(x0 => [x0, y0])); let stop = false;
    const work = async () => {
      while (places.length && !stop) {
        const [x0, y0] = places.shift(), t = await one(cut(a, x0, y0), cut(b, x0, y0));
        for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) { const i = (y0 + y) * w + x0 + x, f = near(x) * near(y); sum[i] += f * t[y * SIZE + x]; weight[i] += f; }
        if (!await onTile()) stop = true;
      }
    };
    await Promise.all(Array.from({ length: gpu ? 1 : CORES }, work));
    if (stop) return null;
    return sum.map((v, i) => v / weight[i]);
  }
  return { load, run, tiles, get device() { return gpu ? 'graphics chip' : cores.length > 1 ? `processor (${cores.length} cores)` : 'processor'; }, get parallel() { return gpu ? 1 : CORES; } };
})();
