/* Aligns a focus stack: shares the work out between several processor cores (demo/align.js) and the graphics chip
   (demo/matcher.js).

   Aligner.run(photos, W, H, { onPart, stale }) -> Promise of { photos, width, height, shifts, used }, or null if stale()
       photos: RGBA pixels of each photo (ArrayBuffer), in the order of the stack. They are not changed.
       used: how many pairs of neighbours [RaCo with LightGlue, AKAZE] brought closest together
   An error has `photo`, the number of the photo that does not fit to the one before it. */
window.Aligner = (() => {
  const phone = matchMedia('(pointer: coarse)').matches;
  const CORES = Math.max(1, Math.min((navigator.hardwareConcurrency || 2) - 1, phone ? 3 : 6));      // each needs some memory
  let team = [], matcher = null, usable = null, count = 0;

  function hire(file) {                // -> ask(step, data, transfer) -> Promise of the answer
    const worker = new Worker(file), waiting = new Map();
    worker.onmessage = ({ data }) => {
      const w = waiting.get(data.id); waiting.delete(data.id);
      if (data.error) w.reject(Object.assign(new Error(data.error), { scene: data.scene })); else w.resolve(data);
    };
    worker.onerror = e => { waiting.forEach(w => w.reject(new Error('the alignment stopped' + (e.message ? ': ' + e.message : '')))); waiting.clear(); };
    return (step, data = {}, transfer = []) => new Promise((resolve, reject) => { waiting.set(++count, { resolve, reject }); worker.postMessage({ id: count, step, ...data }, transfer); });
  }
  const quiet = promise => { promise.catch(() => {}); return promise; };       // it is awaited later, maybe after another error

  async function run(photos, W, H, { onPart = () => {}, stale = () => false } = {}) {
    const n = photos.length, pairs = n - 1, size = Math.min(CORES, pairs);
    while (team.length < size) team.push(hire('demo/align.js?v=a91a6639'));
    if (!matcher) { matcher = hire('demo/matcher.js?v=46c51110'); usable = matcher('load', { phone }).then(r => r.usable).catch(e => { console.warn('RaCo and LightGlue cannot be used:', e); return false; }); }
    const learned = await usable; if (stale()) return null;
    let done = 0; const tick = () => { if (!stale()) onPart(++done / (n + pairs + n)); };
    const worker = p => Math.floor((p - 1) * size / pairs);        // pair p is photo p with photo p - 1; neighbours share a worker

    // every worker describes the photos of its pairs, the graphics chip gets each photo once
    const small = [], ready = [];
    for (let i = 0; i < n; i++) {
      const who = [...new Set([i, i + 1].filter(p => p > 0 && p < n).map(worker))];
      ready[i] = who.map((k, first) => quiet(team[k]('describe', { photos: [photos[i]], W, H, i, small: learned && !first })));
      small[i] = quiet(ready[i][0].then(async r => { tick(); if (!learned) return null; const { w, h } = r.small; await matcher('describe', { i, small: r.small }); return { w, h }; })
        .catch(e => { console.warn('RaCo failed on photo', i + 1, e); return null; }));
    }
    const step = async p => {
      let found = [], from = { w: 1, h: 1 };
      const [a, b] = await Promise.all([small[p], small[p - 1]]);
      if (a && b) { from = a; try { found = (await matcher('match', { i: p })).pairs; } catch (e) { console.warn('LightGlue failed', e); } }
      await Promise.all([...ready[p], ...ready[p - 1]]);
      try { const r = await team[worker(p)]('register', { i: p, W, H, pairs: found, from }); tick(); return r; }
      catch (e) { if (e.scene) e.photo = p; throw e; }
    };
    const all = Array.from({ length: pairs }, (_, k) => quiet(step(k + 1)));
    try {
      const steps = []; for (const s of all) steps.push(await s);      // in order: the first photo that does not fit is named
      if (stale()) return null;
      const { moves, area, shifts } = await team[0]('plan', { steps: steps.map(s => s.move), W, H });
      const moved = await Promise.all(photos.map((buffer, i) => team[i % size]('warp', { photos: [buffer], W, H, move: moves[i], area }).then(r => { tick(); return r; })));
      const { gains } = await team[0]('gains', { levels: moved.map(m => m.level) });
      const out = moved.map(({ photo }, i) => {
        const g = gains[i], d = new Uint8ClampedArray(photo);
        if (!g.every(v => v === 1)) for (let k = 0; k < d.length; k += 4) { d[k] *= g[0]; d[k+1] *= g[1]; d[k+2] *= g[2]; }
        return d;
      });
      return { photos: out, width: area[3] - area[2], height: area[1] - area[0], shifts, moves, used: [0, 1].map(k => steps.filter(s => s.by === k).length) };
    } finally {
      await Promise.allSettled(all); [...team, matcher].forEach(ask => quiet(ask('forget')));
    }
  }
  return { run, cores: CORES };
})();
