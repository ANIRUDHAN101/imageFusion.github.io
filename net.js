/* Isometric, scroll-driven walk through the PDMNet layers.
   Each scene shows one section of the network; scrolling pans the camera to the next scene.
   Feature-map textures are illustrative (computed in the browser from a sample photo pair); only the wavelet detail is a real transform. */
(() => {
  const svg = document.getElementById('iso');
  if (!svg) return;
  const NS = 'http://www.w3.org/2000/svg', C = 0.866, S = 0.5;
  let V = false;                                   // vertical (translucent) view
  const dims = () => V ? { w: 800, h: 600 } : { w: 1000, h: 560 };
  const M = (X, Y) => V ? [400 + (Y - 290) * 0.95, 60 + X * 0.52] : [X, Y];   // horizontal layout -> vertical layout
  const steps = [...document.querySelectorAll('.net-step')];
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const tex = {};              // name -> data URL
  let cur = -1;

  const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const pt = (X, Y, u, v, z) => [X + (u - v) * C, Y + (u + v) * S - z];
  const poly = pts => pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');

  // defs: arrow head
  const defs = el('defs', {}, svg);
  const mk = el('marker', { id: 'ah', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
  el('path', { d: 'M0,0 L10,5 L0,10 z', fill: 'currentColor' }, mk);
  const pano = el('g', { id: 'pano' }, svg);
  const scenes = [];
  function makeScenes() {
    while (pano.firstChild) pano.removeChild(pano.firstChild); scenes.length = 0;
    const d = dims(); svg.setAttribute('viewBox', `0 0 ${d.w} ${d.h}`); svg.classList.toggle('vertical', V);
    for (let i = 0; i < 7; i++) { const g = el('g', { class: 'scene', transform: V ? `translate(0,${i * d.h})` : `translate(${i * d.w},0)` }, pano); scenes.push(g); }
  }
  makeScenes();

  const half = (s) => s * C;     // screen half-width of a plate of side s
  // a feature map drawn as an isometric plate: screen centre (X,Y), side s, thickness h
  function plate(g, o) {
    const { hue = 200, t, label, sub, d = 0, lines } = o, s = V ? o.s * 0.72 : o.s, h = V ? (o.h || 8) * 0.85 : (o.h || 8), a = s / 2, [X, Y] = M(o.X, o.Y);
    const al = V ? .62 : 1;
    const grp = el('g', { class: 'blk', style: `--d:${d}s` }, g);
    const top = [pt(X, Y, -a, -a, h), pt(X, Y, a, -a, h), pt(X, Y, a, a, h), pt(X, Y, -a, a, h)];
    const left = [pt(X, Y, -a, a, 0), pt(X, Y, a, a, 0), pt(X, Y, a, a, h), pt(X, Y, -a, a, h)];
    const right = [pt(X, Y, a, -a, 0), pt(X, Y, a, a, 0), pt(X, Y, a, a, h), pt(X, Y, a, -a, h)];
    el('polygon', { points: poly(left), fill: `hsl(${hue} 45% 40%)`, 'fill-opacity': al, stroke: 'rgba(0,0,0,.35)', 'stroke-width': .8 }, grp);
    el('polygon', { points: poly(right), fill: `hsl(${hue} 45% 31%)`, 'fill-opacity': al, stroke: 'rgba(0,0,0,.35)', 'stroke-width': .8 }, grp);
    el('polygon', { points: poly(top), fill: `hsl(${hue} 55% 62%)`, 'fill-opacity': al, stroke: 'rgba(0,0,0,.35)', 'stroke-width': .8 }, grp);
    if (t && tex[t]) {
      const o0 = pt(X, Y, -a, -a, h);
      el('image', { href: tex[t], width: s, height: s, preserveAspectRatio: 'none', transform: `matrix(${C} ${S} ${-C} ${S} ${o0[0]} ${o0[1]})`, opacity: V ? .8 : 1 }, grp);
    }
    let lx = X, ly = Y + a + 26, anc = 'middle', step = 24;
    if (V) { const right = X >= 340; lx = right ? X + half(s) * .9 + 14 : X - half(s) * .9 - 14; ly = Y - 2; anc = right ? 'start' : 'end'; step = 21; }
    const tx = el('text', { x: lx, y: ly, 'text-anchor': anc, class: 'lb' + (V ? ' v' : '') }, grp); tx.textContent = label || '';
    (lines || (sub ? [sub] : [])).forEach((ln, i) => { const sb = el('text', { x: lx, y: ly + step * (i + 1), 'text-anchor': anc, class: 'sb' + (V ? ' v' : '') }, grp); sb.textContent = ln; });
    return grp;
  }
  // arrow between two screen points, with a moving data dot
  function arrow(g, x1, y1, x2, y2, d = 0) {
    [x1, y1] = M(x1, y1); [x2, y2] = M(x2, y2);
    const grp = el('g', { class: 'arr', style: `--d:${d}s` }, g);
    el('line', { x1, y1, x2, y2, class: 'flow', 'marker-end': 'url(#ah)' }, grp);
    const c = el('circle', { r: 5, class: 'pkt' }, grp);
    if (!reduce) { const am = el('animateMotion', { dur: '1.8s', repeatCount: 'indefinite', path: `M${x1},${y1} L${x2},${y2}`, begin: `${d}s` }, c); }
    return grp;
  }
  function note(g, x, y, text, d = 0, cls = 'sb') { if (V) return null; [x, y] = M(x, y); const t = el('text', { x, y, 'text-anchor': 'middle', class: cls + ' blk', style: `--d:${d}s` }, g); t.textContent = text; return t; }

  function build() {
    // 0: input
    let g = scenes[0];
    plate(g, { X: 330, Y: 170, s: 170, h: 6, hue: 210, t: 'A', label: 'Photo A', sub: 'focused up close', d: 0 });
    plate(g, { X: 330, Y: 405, s: 170, h: 6, hue: 210, t: 'B', label: 'Photo B', sub: 'focused far away', d: .3 });
    arrow(g, 330 + half(170) + 14, 170, 760, 170, .7); arrow(g, 330 + half(170) + 14, 405, 760, 405, .9);
    note(g, 860, 176, 'into the', 1, 'sb'); note(g, 860, 202, 'encoder', 1, 'lb');
    note(g, 860, 411, 'into the', 1.1, 'sb'); note(g, 860, 437, 'encoder', 1.1, 'lb');

    // 1: encoder block
    g = scenes[1];
    const y1 = 270, xs = [150, 380, 610, 840];
    plate(g, { X: xs[0], Y: y1, s: 86, h: 6, hue: 210, t: 'A', label: 'Photo A', sub: 'in', d: 0 });
    plate(g, { X: xs[1], Y: y1, s: 86, h: 32, hue: 185, t: 'edge', label: '3×3 conv', sub: 'BatchNorm + GELU', d: .5 });
    plate(g, { X: xs[2], Y: y1, s: 86, h: 32, hue: 215, t: 'soft', label: 'Depthwise 3×3', sub: 'BatchNorm + GELU', d: 1 });
    plate(g, { X: xs[3], Y: y1, s: 86, h: 32, hue: 275, t: 'soft', label: 'Squeeze-excite', sub: 'channel attention', d: 1.5 });
    for (let k = 0; k < 3; k++) arrow(g, xs[k] + half(86) + 8, y1, xs[k + 1] - half(86) - 8, y1, .3 + k * .5);
    // residual bypass
    const q = (x, y) => M(x, y).map(n => n.toFixed(1)).join(' ');
    const rp = el('path', { d: `M${q(xs[1], y1 - 60)} C ${q(xs[1] + 60, y1 - 120)} ${q(xs[3] - 60, y1 - 120)} ${q(xs[3], y1 - 60)}`, class: 'flow skip blk', style: '--d:1.8s', 'marker-end': 'url(#ah)', fill: 'none' }, g);
    note(g, (xs[1] + xs[3]) / 2, y1 - 128, '+ residual connection', 1.9, 'sb');
    note(g, 500, 450, 'This block repeats D = 4 times.', 2.1, 'lb');
    note(g, 500, 484, 'Photo B goes through the same block with the same weights (a siamese network).', 2.3, 'sb');

    // 2: downsample + wavelet
    g = scenes[2];
    plate(g, { X: 140, Y: 200, s: 100, h: 32, hue: 215, t: 'soft', label: 'Features a0', sub: 'full resolution', d: 0 });
    plate(g, { X: 400, Y: 200, s: 50, h: 32, hue: 190, t: 'soft', label: 'Max-pool', sub: 'half resolution', d: .6 });
    plate(g, { X: 400, Y: 420, s: 50, h: 18, hue: 28, t: 'detailA', label: 'Wavelet (DWT) detail', sub: 'at the same size', d: 1.2 });
    plate(g, { X: 650, Y: 305, s: 50, h: 52, hue: 160, t: 'edge', label: 'Concatenate', sub: 'features + wavelet', d: 1.9 });
    plate(g, { X: 880, Y: 305, s: 50, h: 32, hue: 185, t: 'edge', label: 'Encoder block', sub: 'features a1', d: 2.5 });
    arrow(g, 140 + half(100) + 8, 200, 400 - half(50) - 8, 200, .4);
    arrow(g, 400 + half(50) + 8, 215, 650 - half(50) - 8, 290, 1.5);
    arrow(g, 400 + half(50) + 8, 405, 650 - half(50) - 8, 325, 1.7);
    arrow(g, 650 + half(50) + 8, 305, 880 - half(50) - 8, 305, 2.2);
    note(g, 500, 530, 'Sharp regions carry a lot of high-frequency detail (bright in the wavelet picture).', 2.6, 'sb');

    // 3: pyramid (A on top, B below)
    g = scenes[3];
    const px = [150, 380, 600, 820], ps = [92, 62, 42, 30];
    ['A', 'B'].forEach((p, r) => {
      const Y = r ? 410 : 165;
      ps.forEach((s, k) => plate(g, { X: px[k], Y, s, h: 28, hue: r ? 155 : 190, t: r ? 'softB' : 'soft', label: (r ? 'b' : 'a') + (k === 3 ? 'N' : k), sub: k === 0 ? 'finest' : k === 3 ? 'coarsest' : '', d: r * .3 + k * .45 }));
      for (let k = 0; k < 3; k++) arrow(g, px[k] + half(ps[k]) + 8, Y, px[k + 1] - half(ps[k + 1]) - 8, Y, r * .3 + k * .45 + .3);
    });
    note(g, 500, 524, 'Fine detail  →  coarse context. Photo B uses the same weights.', 1.8, 'sb');

    // 4: fusion
    g = scenes[4];
    plate(g, { X: 170, Y: 160, s: 74, h: 28, hue: 190, t: 'soft', label: 'a_i', sub: 'features of A', d: 0 });
    plate(g, { X: 170, Y: 420, s: 74, h: 28, hue: 155, t: 'softB', label: 'b_i', sub: 'features of B', d: .2 });
    plate(g, { X: 480, Y: 160, s: 74, h: 28, hue: 345, t: 'detailA', label: 'Texture change in A', sub: 'spatial frequency', d: .9 });
    plate(g, { X: 480, Y: 420, s: 74, h: 28, hue: 345, t: 'detailB', label: 'Texture change in B', sub: 'spatial frequency', d: 1.1 });
    plate(g, { X: 820, Y: 290, s: 90, h: 24, hue: 330, t: 'mask', label: 'Fused feature f_i', sub: 'A minus B', d: 1.9 });
    arrow(g, 170 + half(74) + 8, 160, 480 - half(74) - 8, 160, .5); arrow(g, 170 + half(74) + 8, 420, 480 - half(74) - 8, 420, .7);
    arrow(g, 480 + half(74) + 8, 175, 820 - half(90) - 8, 262, 1.4); arrow(g, 480 + half(74) + 8, 405, 820 - half(90) - 8, 318, 1.6);
    note(g, 500, 290, 'a lot of texture change = sharp', 2.4, 'sb'); note(g, 500, 316, 'little = blurred', 2.4, 'sb');

    // 5: decoder
    g = scenes[5];
    const dx = [130, 360, 600, 850], dsz = [40, 58, 78, 100];
    dsz.forEach((s, k) => {
      plate(g, { X: dx[k], Y: 345, s, h: 30, hue: 225, t: 'mask', label: k === 0 ? 'f_4' : k === 3 ? 'Decision map' : 'Decoder ' + (4 - k), sub: k === 0 ? 'smallest' : k === 3 ? 'full resolution' : 'upsample ×2', d: k * .8 });
      if (k > 0) plate(g, { X: dx[k], Y: 110, s: s * .7, h: 18, hue: 330, t: 'mask', label: 'f_' + (4 - k), sub: 'from fusion', d: k * .8 - .2 });
      if (k > 0) arrow(g, dx[k], 110 + s * .35 + 62, dx[k], 345 - s * .5 - 14, k * .8 + .2);
      if (k < 3) arrow(g, dx[k] + half(s) + 8, 345, dx[k + 1] - half(dsz[k + 1]) - 8, 345, k * .8 + .5);
    });
    note(g, 500, 508, 'each step: upsample ×2, concatenate the fused features,', 2.7, 'sb'); note(g, 500, 534, 'then conv blocks + spatial squeeze-excite (N = 4 levels shown)', 2.7, 'sb');

    // 6: decision map -> fused
    g = scenes[6];
    plate(g, { X: 170, Y: 290, s: 100, h: 8, hue: 225, t: 'mask', label: 'Decision map DM', sub: 'white → A, black → B', d: 0 });
    plate(g, { X: 500, Y: 130, s: 84, h: 6, hue: 210, t: 'A', label: 'Photo A × DM', d: .6 });
    plate(g, { X: 500, Y: 400, s: 84, h: 6, hue: 210, t: 'B', label: 'Photo B × (1 − DM)', d: .8 });
    plate(g, { X: 840, Y: 290, s: 120, h: 6, hue: 150, t: 'fused', label: 'Fused image', sub: 'sharp everywhere', d: 1.6 });
    arrow(g, 170 + half(100) + 8, 275, 500 - half(84) - 8, 150, .4); arrow(g, 170 + half(100) + 8, 305, 500 - half(84) - 8, 380, .5);
    arrow(g, 500 + half(84) + 8, 150, 840 - half(120) - 8, 270, 1.2); arrow(g, 500 + half(84) + 8, 380, 840 - half(120) - 8, 310, 1.3);
    note(g, 500, 538, 'fused = DM · photo 1 + (1 − DM) · photo 2', 2.4, 'lb');
  }

  // ---------- textures from a sample pair ----------
  const N = 128;
  const loadImg = u => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = u; });
  function cropCanvas(im) { const c = document.createElement('canvas'); c.width = c.height = N; const x = c.getContext('2d', { willReadFrequently: true }); const m = Math.min(im.naturalWidth, im.naturalHeight), sx = (im.naturalWidth - m) / 2, sy = (im.naturalHeight - m) / 2; x.drawImage(im, sx, sy, m, m, 0, 0, N, N); return c; }
  const grayOf = c => { const d = c.getContext('2d').getImageData(0, 0, N, N).data, g = new Float32Array(N * N); for (let i = 0; i < N * N; i++) g[i] = (0.299 * d[4*i] + 0.587 * d[4*i+1] + 0.114 * d[4*i+2]) / 255; return g; };
  function blur(src, r) {
    const t = new Float32Array(N * N), o = new Float32Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let s = 0, n = 0; for (let k = -r; k <= r; k++) { const xx = x + k; if (xx >= 0 && xx < N) { s += src[y*N+xx]; n++; } } t[y*N+x] = s / n; }
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let s = 0, n = 0; for (let k = -r; k <= r; k++) { const yy = y + k; if (yy >= 0 && yy < N) { s += t[yy*N+x]; n++; } } o[y*N+x] = s / n; }
    return o;
  }
  const gradOf = g => { const o = new Float32Array(N * N); for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) { const gx = g[y*N+x+1] - g[y*N+x-1], gy = g[(y+1)*N+x] - g[(y-1)*N+x]; o[y*N+x] = Math.sqrt(gx*gx + gy*gy); } return o; };
  function haar(g) { const o = new Float32Array(N * N); for (let y = 0; y < N; y += 2) for (let x = 0; x < N; x += 2) { const a = g[y*N+x], b = g[y*N+x+1], c = g[(y+1)*N+x], d = g[(y+1)*N+x+1]; const lh = (a+b-c-d)/2, hl = (a-b+c-d)/2, hh = (a-b-c+d)/2, m = Math.sqrt(lh*lh+hl*hl+hh*hh); o[y*N+x] = o[y*N+x+1] = o[(y+1)*N+x] = o[(y+1)*N+x+1] = m; } return o; }
  function toURL(fn) { const c = document.createElement('canvas'); c.width = c.height = N; const x = c.getContext('2d'), im = x.createImageData(N, N); for (let i = 0; i < N * N; i++) { const [r, g, b] = fn(i); im.data[4*i] = r; im.data[4*i+1] = g; im.data[4*i+2] = b; im.data[4*i+3] = 255; } x.putImageData(im, 0, 0); return c.toDataURL('image/png'); }
  const clamp = v => Math.max(0, Math.min(1, v));
  const heat = v => { v = clamp(v); return [255 * Math.min(1, v * 1.7), 255 * Math.pow(v, 1.7), 255 * (0.3 + 0.7 * v) * (1 - 0.6 * v)]; };
  const tint = (v, h) => { v = clamp(v); const k = h === 'teal' ? [0.1, 0.8, 0.85] : h === 'green' ? [0.2, 0.85, 0.45] : [0.35, 0.5, 0.95]; return [255 * (0.08 + v * (0.15 + k[0] * 0.85)), 255 * (0.1 + v * k[1]), 255 * (0.14 + v * k[2])]; };

  async function makeTextures() {
    const [a, b] = await Promise.all([loadImg('demo/samples/pair7_A.jpg'), loadImg('demo/samples/pair7_B.jpg')]);
    const cA = cropCanvas(a), cB = cropCanvas(b);
    tex.A = cA.toDataURL('image/jpeg', .85); tex.B = cB.toDataURL('image/jpeg', .85);
    const gA = grayOf(cA), gB = grayOf(cB), grA = gradOf(gA), grB = gradOf(gB), dA = haar(gA), dB = haar(gB);
    const mx = Math.max(...dA, ...dB), gm = Math.max(...grA, ...grB);
    tex.detailA = toURL(i => heat(dA[i] / (mx * .45))); tex.detailB = toURL(i => heat(dB[i] / (mx * .45)));
    tex.edge = toURL(i => tint(grA[i] / (gm * .5), 'teal'));
    const sA = blur(grA, 2), sB = blur(grB, 2), sm = Math.max(...sA, ...sB);
    tex.soft = toURL(i => tint(sA[i] / (sm * .8), 'blue')); tex.softB = toURL(i => tint(sB[i] / (sm * .8), 'green'));
    const eA = blur(dA, 5), eB = blur(dB, 5), m = new Float32Array(N * N); for (let i = 0; i < N * N; i++) m[i] = eA[i] / (eA[i] + eB[i] + 1e-4);
    tex.mask = toURL(i => { const v = 255 * m[i]; return [v, v, v]; });
    const dA2 = cA.getContext('2d').getImageData(0, 0, N, N).data, dB2 = cB.getContext('2d').getImageData(0, 0, N, N).data;
    tex.fused = toURL(i => [0, 1, 2].map(c => m[i] * dA2[4*i+c] + (1 - m[i]) * dB2[4*i+c]));
  }

  // ---------- scroll / camera ----------
  function setScene(i) {
    if (i === cur) return; cur = i;
    const d = dims(); pano.style.transform = V ? `translateY(${-i * d.h}px)` : `translateX(${-i * d.w}px)`;
    scenes.forEach((g, k) => g.classList.toggle('on', k === i));
    steps.forEach((s, k) => s.classList.toggle('active', k === i));
    const dots = document.querySelectorAll('#netprog button'); dots.forEach((d, k) => d.classList.toggle('on', k === i));
    document.getElementById('netcount').textContent = (i + 1) + ' / ' + scenes.length;
  }
  const prog = document.getElementById('netprog');
  steps.forEach((s, k) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-label', 'Go to section ' + (k + 1)); b.addEventListener('click', () => s.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'center' })); prog.appendChild(b); });
  function pick() {            // the text card whose centre is closest to the middle of the screen
    const mid = window.innerHeight * 0.5; let best = 0, bd = 1e9;
    steps.forEach((s, k) => { const r = s.getBoundingClientRect(), dist = Math.abs((r.top + r.bottom) / 2 - mid); if (dist < bd) { bd = dist; best = k; } });
    setScene(best);
  }
  let tick = false;
  window.addEventListener('scroll', () => { if (!tick) { tick = true; setTimeout(() => { tick = false; pick(); }, 60); } }, { passive: true });
  window.addEventListener('resize', pick);
  const vbtn = document.getElementById('netview');
  function setView(v) {
    V = v; if (vbtn) { vbtn.textContent = V ? 'Horizontal view' : 'Vertical view'; vbtn.setAttribute('aria-pressed', V); }
    pano.style.transition = 'none'; makeScenes(); build(); const want = cur < 0 ? 0 : cur; cur = -1; setScene(want); void pano.getBoundingClientRect(); pano.style.transition = '';
  }
  if (vbtn) vbtn.addEventListener('click', () => setView(!V));

  makeTextures().catch(e => console.error(e)).finally(() => { V = window.matchMedia && window.matchMedia('(max-width: 820px)').matches; if (vbtn) vbtn.textContent = V ? 'Horizontal view' : 'Vertical view'; makeScenes(); build(); const want = cur < 0 ? 0 : cur; cur = -1; setScene(want); pick(); });
  window.__netScenes = scenes; window.__netView = setView;   // for tests
})();
