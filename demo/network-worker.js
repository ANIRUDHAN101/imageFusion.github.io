/* One processor core of demo/network.js. in: { model } once, then { id, a, b }; out: { id, share } or { id, error } */
'use strict';
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/', SIZE = 256;
let session;
onmessage = async ({ data }) => {
  try {
    if (data.model) {
      importScripts(ORT + 'ort.wasm.min.js'); ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(data.model, { executionProviders: ['wasm'] });
      return postMessage({ id: data.id });
    }
    const t = d => new ort.Tensor('float32', d, [1, 3, SIZE, SIZE]);
    const out = (await session.run({ image_a: t(data.a), image_b: t(data.b) })).weights.data;
    const share = new Float32Array(out.subarray(2 * SIZE * SIZE, 3 * SIZE * SIZE));       // share of a, zeros, share of b
    postMessage({ id: data.id, share }, [share.buffer]);
  } catch (e) { postMessage({ id: data.id, error: String(e.message || e) }); }
};
