/* Steps of the registration of a focus stack, for one web worker. demo/aligner.js starts several of them and shares out
   the work. Neighbours are matched in two ways, with RaCo keypoints and LightGlue (demo/matcher.js) and with AKAZE.
   RANSAC turns the matches into a movement, the better one is adjusted on blurred photos.

   in: { id, step, ... }, out: { id, ...result } or { id, error, scene }. `scene` is true if the photos do not fit together. */
'use strict';
const OPENCV = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.9.0-release.1/dist/opencv.js';
const SIDE = 1024;                     // keypoints and movements are found at this size
const SMALL = 640;                     // size for RaCo and LightGlue
const KINDS = ['similarity', 'perspective'];
const ONE = [1, 0, 0, 0, 1, 0, 0, 0, 1];

class AlignmentError extends Error {}

/* ---------- 3 x 3 matrices, row by row ---------- */
const mul = (a, b) => ONE.map((_, i) => { const r = 3 * Math.floor(i / 3), c = i % 3; return a[r]*b[c] + a[r+1]*b[c+3] + a[r+2]*b[c+6]; });
const unit = m => m.map(v => v / m[8]);
function inv([a, b, c, d, e, f, g, h, i]) {
  const A = e*i - f*h, B = f*g - d*i, C = d*h - e*g, det = a*A + b*B + c*C;
  return [A, c*h - b*i, b*f - c*e, B, a*i - c*g, c*d - a*f, C, b*g - a*h, a*e - b*d].map(v => v / det);
}
const at = (m, x, y) => { const w = m[6]*x + m[7]*y + m[8]; return [(m[0]*x + m[1]*y + m[2]) / w, (m[3]*x + m[4]*y + m[5]) / w]; };
const same = m => m.every((v, i) => Math.abs(v - ONE[i]) < 1e-9);
const cornerShift = (m, w, h) => Math.max(...[[0, 0], [w, 0], [0, h], [w, h]].map(([x, y]) => { const [u, v] = at(m, x, y); return Math.hypot(u - x, v - y); }));
function plausible(m, w, h) {          // a stack is taken from one place: no mirroring, no strong zoom, no large shift
  const det = m[0]*m[4] - m[1]*m[3], zoom = Math.sqrt(Math.abs(det));
  return m.every(Number.isFinite) && det > 0 && zoom > 0.75 && zoom < 1.33 && cornerShift(m, w, h) < 0.35 * Math.max(w, h);
}

/* ---------- memory: OpenCV.js objects must be deleted by hand ---------- */
let trash = [];
const keep = x => { trash.push(x); return x; };
const scoped = work => { const outer = trash; trash = []; try { return work(); } finally { trash.forEach(x => x.delete()); trash = outer; } };
const toMat = m => keep(cv.matFromArray(3, 3, cv.CV_64F, m));

/* ---------- movement between two neighbours ---------- */
function describe(rgba) {              // -> { gray, blurred, points, features }; the caller deletes the three OpenCV objects
  return scoped(() => {
    const gray = new cv.Mat(), blurred = new cv.Mat(), features = new cv.Mat();
    const full = keep(new cv.Mat()), found = keep(new cv.KeyPointVector()), none = keep(new cv.Mat()), akaze = keep(new cv.AKAZE());
    cv.cvtColor(rgba, full, cv.COLOR_RGBA2GRAY);
    const s = Math.min(1, SIDE / Math.max(full.cols, full.rows));
    cv.resize(full, gray, new cv.Size(Math.round(full.cols * s), Math.round(full.rows * s)), 0, 0, cv.INTER_AREA);
    cv.GaussianBlur(gray, blurred, new cv.Size(0, 0), 1.6);
    akaze.setThreshold(0.0004);        // lower than usual: much of each photo is blurred
    akaze.detectAndCompute(gray, none, found, features);
    const points = [];
    for (let i = 0; i < found.size(); i++) { const p = found.get(i).pt; points.push([p.x, p.y]); }
    return { gray, blurred, points, features };
  });
}
function smallPhoto(rgba) {            // -> { rgb, w, h } for RaCo, sides are multiples of 32
  return scoped(() => {
    const s = SMALL / Math.max(rgba.cols, rgba.rows), [w, h] = [rgba.cols, rgba.rows].map(v => Math.max(32, Math.round(v * s / 32) * 32));
    const small = keep(new cv.Mat()), n = w * h, rgb = new Float32Array(3 * n);
    cv.resize(rgba, small, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
    for (let i = 0, d = small.data; i < n; i++) { rgb[i] = d[4*i] / 255; rgb[n + i] = d[4*i+1] / 255; rgb[2*n + i] = d[4*i+2] / 255; }
    return { rgb, w, h };
  });
}
function match(a, b) {                 // pairs of keypoints that are each other's clearly best match
  if (a.points.length < 2 || b.points.length < 2) return [];
  return scoped(() => {
    const matcher = keep(new cv.BFMatcher(cv.NORM_HAMMING, false));
    const best = (from, to) => {
      const all = keep(new cv.DMatchVectorVector()), out = new Map();
      matcher.knnMatch(from.features, to.features, all, 2);
      for (let i = 0; i < all.size(); i++) {
        const two = all.get(i);
        if (two.size() > 1) { const m = two.get(0); if (m.distance < 0.8 * two.get(1).distance) out.set(m.queryIdx, m.trainIdx); }
        two.delete();
      }
      return out;
    };
    const back = best(b, a);
    return [...best(a, b)].filter(([i, j]) => back.get(j) === i).map(([i, j]) => [...a.points[i], ...b.points[j]]);
  });
}
function similarity(pairs) {           // least squares: shift + turn + zoom
  const n = pairs.length, c = [0, 0, 0, 0]; let p = 0, q = 0, r = 0;
  for (const t of pairs) for (let i = 0; i < 4; i++) c[i] += t[i] / n;
  for (const [x, y, u, v] of pairs) {
    const X = x - c[0], Y = y - c[1], U = u - c[2], V = v - c[3];
    p += X*U + Y*V; q += X*V - Y*U; r += X*X + Y*Y;
  }
  if (r < 1e-6) return null;
  p /= r; q /= r;
  return [p, -q, c[2] - p*c[0] + q*c[1], q, p, c[3] - q*c[0] - p*c[1], 0, 0, 1];
}
function fit(pairs, kind, limit = 2) { // RANSAC -> [matrix or null, number of pairs that agree]
  if (pairs.length < 8) return [null, 0];
  if (kind === 'perspective') return scoped(() => {
    const from = keep(cv.matFromArray(pairs.length, 1, cv.CV_32FC2, pairs.flatMap(p => [p[0], p[1]])));
    const to = keep(cv.matFromArray(pairs.length, 1, cv.CV_32FC2, pairs.flatMap(p => [p[2], p[3]])));
    const ok = keep(new cv.Mat()), m = keep(cv.findHomography(from, to, cv.RANSAC, limit, ok, 5000, 0.999));
    return m.empty() ? [null, 0] : [[...m.data64F], cv.countNonZero(ok)];
  });
  let seed = 1, good = [];             // fixed seed: the same photos always give the same result
  const next = () => (seed = (seed * 48271) % 2147483647) % pairs.length;
  const agree = m => pairs.filter(([x, y, u, v]) => { const [X, Y] = at(m, x, y); return (X-u)**2 + (Y-v)**2 < limit * limit; });
  for (let tries = 2000, k = 0; k < tries; k++) {
    const i = next(), j = next(), m = i !== j && similarity([pairs[i], pairs[j]]);
    if (!m) continue;
    const g = agree(m);
    if (g.length > good.length) { good = g; tries = Math.min(tries, 20 + Math.log(0.001) / Math.log(1 - Math.min(0.9999, (g.length / pairs.length) ** 2))); }
  }
  for (let k = 0; k < 3 && good.length > 1; k++) { const m = similarity(good); if (!m) break; good = agree(m); }
  const m = good.length > 1 ? similarity(good) : null;
  return [m, m ? good.length : 0];
}
function likeness(a, b, m) {           // correlation of two blurred photos after the movement, in the area they share
  return scoped(() => {
    const moved = keep(new cv.Mat()), size = new cv.Size(b.cols, b.rows), q = inv(m), w = a.cols - 1, h = a.rows - 1;
    cv.warpPerspective(a, moved, toMat(m), size, cv.INTER_LINEAR);
    const A = moved.data, B = b.data, W = b.cols, H = b.rows; let n = 0, sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
    for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) {      // they are blurred: every 2nd pixel is enough
      const z = q[6]*x + q[7]*y + q[8], u = (q[0]*x + q[1]*y + q[2]) / z, v = (q[3]*x + q[4]*y + q[5]) / z;
      if (u < 0 || v < 0 || u > w || v > h) continue;
      const i = y * W + x, p = A[i], r = B[i];
      n++; sa += p; sb += r; aa += p*p; bb += r*r; ab += p*r;
    }
    if (4 * n < 0.2 * W * H) return -1;
    return (ab/n - sa*sb/n/n) / (Math.sqrt((aa/n - (sa/n)**2) * (bb/n - (sb/n)**2)) + 1e-6);
  });
}
function refine(a, b, m, kind) {       // sub-pixel adjustment on blurred photos, kept only if they then fit better
  const found = scoped(() => {
    const flat = kind !== 'perspective', start = unit(inv(m)), none = keep(new cv.Mat());
    const warp = keep(cv.matFromArray(flat ? 2 : 3, 3, cv.CV_32F, flat ? start.slice(0, 6) : start));
    try { cv.findTransformECC(b, a, warp, flat ? 2 : 3, new cv.TermCriteria(3, 40, 1e-6), none, 5); }
    catch (e) { return null; }         // it did not converge
    return unit(inv(flat ? [...warp.data32F, 0, 0, 1] : [...warp.data32F]));
  });
  return found && plausible(found, a.cols, a.rows) && likeness(a, b, found) > likeness(a, b, m) ? found : m;
}
function direct(a, b) {                // without keypoints: strongly blurred, photos with a very different focus look alike
  return scoped(() => {
    let m = ONE;
    for (const part of [0.03, 0.012]) {
      const [p, q] = [a, b].map(x => { const o = keep(new cv.Mat()); cv.GaussianBlur(x.gray, o, new cv.Size(0, 0), part * Math.max(a.gray.cols, a.gray.rows)); return o; });
      m = refine(p, q, m, 'similarity');
      if (likeness(p, q, m) < 0.93) throw new AlignmentError('they do not seem to show the same scene');
    }
    return m;
  });
}
function register(a, b, learned) {     // movement from photo a to its neighbour b
  const ways = [learned, match(a, b)], w = a.gray.cols, h = a.gray.rows;
  let chosen = null, misfit = Infinity, by = 0;
  for (const kind of KINDS) {          // the tilt is used only if the photos then fit clearly better
    let m = null, best = -1, way = 0;
    ways.forEach((pairs, i) => {       // start from the matches that bring the photos closer together
      const [found, count] = fit(pairs, kind);
      if (!found || count < 12 || !plausible(found, w, h)) return;
      const like = likeness(a.blurred, b.blurred, found);
      if (like > best) { m = found; best = like; way = i; }
    });
    if (!m) continue;
    m = refine(a.blurred, b.blurred, m, kind);
    const left = 1 - likeness(a.blurred, b.blurred, m);
    if (left < 0.97 * misfit) { chosen = m; misfit = left; by = way; }
  }
  const found = !!chosen;
  if (!chosen) { chosen = direct(a, b); misfit = 1 - likeness(a.blurred, b.blurred, chosen); }   // too few keypoints
  const still = cornerShift(chosen, w, h) < 0.35 || 1 - misfit < likeness(a.blurred, b.blurred, ONE);
  return { move: still ? ONE : chosen, by: misfit < Infinity && found ? by : -1 };
}

/* ---------- the whole stack ---------- */
function commonArea(moves, W, H) {     // largest simple crop that every moved photo covers
  if (moves.every(same)) return [0, H, 0, W];
  const s = Math.min(1, 500 / Math.max(W, H)), w = Math.round(W * s), h = Math.round(H * s), full = new Uint8Array(w * h).fill(1);
  for (const m of moves) {
    if (same(m)) continue;
    const back = inv(m);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const [u, v] = at(back, x / (w - 1) * (W - 1), y / (h - 1) * (H - 1));
      if (u < 0 || v < 0 || u > W - 1 || v > H - 1) full[y * w + x] = 0;
    }
  }
  let t = 0, b = h, l = 0, r = w;
  while (b - t > 1 && r - l > 1) {
    const miss = [0, 0, 0, 0];
    for (let x = l; x < r; x++) { miss[0] += !full[t*w + x]; miss[1] += !full[(b-1)*w + x]; }
    for (let y = t; y < b; y++) { miss[2] += !full[y*w + l]; miss[3] += !full[y*w + r - 1]; }
    const share = [miss[0] / (r-l), miss[1] / (r-l), miss[2] / (b-t), miss[3] / (b-t)], side = share.indexOf(Math.max(...share));
    if (!share[side]) break;
    if (side === 0) t++; else if (side === 1) b--; else if (side === 2) l++; else r--;
  }
  const up = (v, n, N) => v ? Math.ceil(v / n * N) + 2 : 0, down = (v, n, N) => v === n ? N : Math.floor(v / n * N) - 2;
  const area = [up(t, h, H), down(b, h, H), up(l, w, W), down(r, w, W)];
  if ((area[1] - area[0]) * (area[3] - area[2]) < 0.25 * W * H) throw new AlignmentError('the photos share less than a quarter of their area');
  return area;
}
function gains(levels) {               // factor per photo and colour that gives all photos the brightness of the middle one
  const mid = levels[levels.length >> 1], ok = v => v > 10 && v < 240;
  return levels.map(level => [0, 1, 2].map(c => {
    const r = [];
    for (let i = c; i < level.length; i += 4) if (ok(level[i]) && ok(mid[i])) r.push(mid[i] / level[i]);
    if (r.length <= 200) return 1;
    r.sort((x, y) => x - y);
    const g = Math.min(1.25, Math.max(0.75, r[r.length >> 1]));
    return Math.abs(g - 1) < 0.01 ? 1 : g;
  }));
}
function plan(steps, W, H) {           // movements between neighbours -> movements to the middle photo, and the crop
  const n = steps.length + 1, mid = n >> 1, moves = Array(n).fill(ONE);
  for (let i = mid + 1; i < n; i++) moves[i] = unit(mul(moves[i-1], steps[i-1]));
  for (let i = mid - 1; i >= 0; i--) moves[i] = unit(mul(moves[i+1], inv(steps[i])));
  return { moves, area: commonArea(moves, W, H), shifts: moves.map(m => cornerShift(m, W, H)) };
}
const photo = (buffer, W, H) => { const m = keep(new cv.Mat(H, W, cv.CV_8UC4)); m.data.set(new Uint8Array(buffer)); return m; };
const seen = new Map();                // described photos, by number
const forget = i => { const d = seen.get(i); if (d) [d.gray, d.blurred, d.features].forEach(x => x.delete()); seen.delete(i); };
const STEPS = {
  describe({ photos: [buffer], W, H, i, small }) {
    return scoped(() => { const src = photo(buffer, W, H); forget(i); seen.set(i, describe(src)); return small ? { small: smallPhoto(src) } : {}; });
  },
  register({ i, W, H, pairs, from }) { // photo i -> photo i - 1, in full-size pixels; pairs: matches in photos of the size `from`
    const a = seen.get(i), b = seen.get(i - 1), sx = a.gray.cols / from.w, sy = a.gray.rows / from.h, s = a.gray.cols / W, t = a.gray.rows / H;
    const { move, by } = register(a, b, pairs.map(p => p.map((v, k) => (v + 0.5) * (k % 2 ? sy : sx) - 0.5)));
    return { move: mul([1/s, 0, 0, 0, 1/t, 0, 0, 0, 1], mul(move, [s, 0, 0, 0, t, 0, 0, 0, 1])), by };
  },
  plan: ({ steps, W, H }) => plan(steps, W, H),
  warp({ photos: [buffer], W, H, move, area: [top, bottom, left, right] }) {
    return scoped(() => {
      const src = photo(buffer, W, H), dst = keep(new cv.Mat()), small = keep(new cv.Mat()), w = right - left, h = bottom - top;
      if (same(move)) keep(src.roi(new cv.Rect(left, top, w, h))).copyTo(dst);
      else cv.warpPerspective(src, dst, toMat(mul([1, 0, -left, 0, 1, -top, 0, 0, 1], move)), new cv.Size(w, h), cv.INTER_LANCZOS4, cv.BORDER_REPLICATE);
      cv.resize(dst, small, new cv.Size(64, 64), 0, 0, cv.INTER_AREA);
      return { photo: new Uint8ClampedArray(dst.data).buffer, level: new Uint8Array(small.data) };
    });
  },
  gains: ({ levels }) => ({ gains: gains(levels) }),
  forget() { [...seen.keys()].forEach(forget); return {}; },
};

let ready = null;
function start() {                     // about 2.5 MB, loaded only when someone aligns photos
  return ready || (ready = new Promise((resolve, reject) => {
    try { importScripts(OPENCV); } catch (e) { ready = null; reject(new Error('the alignment library could not be loaded, check your connection')); return; }
    if (cv.Mat) resolve(); else cv.onRuntimeInitialized = resolve;
  }));
}
onmessage = async ({ data }) => {
  try {
    await start();
    const r = STEPS[data.step](data);
    postMessage({ id: data.id, ...r }, r.photo ? [r.photo] : r.small ? [r.small.rgb.buffer] : []);
  } catch (e) {
    const text = typeof e === 'number' ? cv.exceptionFromPtr(e).msg : e.message;
    postMessage({ id: data.id, error: text, scene: e instanceof AlignmentError });
  }
};
