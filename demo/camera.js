/* Takes the photos of a focus stack.

   openCamera({ max, load, done })     load(file) -> Promise of a canvas, done(canvases) is called with the photos

   Where the browser can move the focus of the camera (mainly Chrome on some Android phones), the photos are taken one
   after another from near to far. Elsewhere, as on iPhones, the camera app takes them: there a tap sets the focus. */
(() => {
  const dlg = document.createElement('dialog'); dlg.id = 'cam'; dlg.setAttribute('aria-label', 'Take photos');
  dlg.innerHTML = `
    <div class="cbar"><b>Take photos</b><button type="button" data-c="close" aria-label="Close">&times;</button></div>
    <div class="cview"><video playsinline muted autoplay hidden></video><p class="cmsg" role="status" aria-live="polite"></p></div>
    <div class="cstrip" aria-label="Photos taken"></div>
    <div class="clive" hidden>
      <label class="cfocus">Near<input type="range" min="0" max="100" value="0" aria-label="Focus, from near to far">Far</label>
      <div class="crow"><button type="button" class="demo-primary" data-c="sweep">Take a focus stack</button>
        <label>of <select aria-label="Number of photos"><option>3</option><option selected>5</option><option>8</option></select> photos</label>
        <button type="button" class="addbtn" data-c="one">One photo</button></div>
    </div>
    <div class="cnative crow" hidden>
      <label class="demo-primary cshoot">Open camera<input type="file" accept="image/*" capture="environment"></label>
      <label class="addbtn">Choose photos<input type="file" accept="image/*" multiple></label>
    </div>
    <div class="crow cend"><button type="button" class="demo-primary" data-c="use" disabled></button></div>`;
  document.body.append(dlg);
  const $ = q => dlg.querySelector(q), video = $('video'), msg = $('.cmsg'), strip = $('.cstrip'), slider = $('.cfocus input'), use = $('[data-c=use]');
  let opts, shots = [], stream = null, track = null, focus = null, busy = false, visit = 0;
  const wait = ms => new Promise(r => setTimeout(r, ms));

  function show() {
    strip.replaceChildren(...shots.map((c, i) => {
      const box = document.createElement('div'), small = document.createElement('canvas'), x = document.createElement('button');
      const s = 160 / Math.max(c.width, c.height); small.width = c.width * s; small.height = c.height * s; small.getContext('2d').drawImage(c, 0, 0, small.width, small.height);
      x.type = 'button'; x.innerHTML = '&times;'; x.setAttribute('aria-label', `Remove photo ${i + 1}`); x.onclick = () => { if (busy) return; shots.splice(i, 1); show(); };
      box.append(small, x); return box;
    }));
    use.textContent = shots.length > 1 ? `Fuse ${shots.length} photos` : shots.length ? 'Take at least one more' : 'Take at least two photos';
    const full = shots.length >= opts.max;
    use.disabled = busy || shots.length < 2;
    dlg.querySelectorAll('[data-c=sweep]').forEach(b => { b.disabled = busy; });
    dlg.querySelectorAll('[data-c=one], .cnative input').forEach(b => { b.disabled = busy || full; });
    slider.disabled = busy;
  }
  const say = text => { msg.textContent = text; msg.hidden = !text; };
  function stop() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = track = focus = null; video.srcObject = null; }
  function native(why) {
    stop(); video.hidden = true; $('.clive').hidden = true; $('.cnative').hidden = false;
    say(`${why} Open the camera once per photo. Each time, tap a different object to focus on it, and hold the phone in the same place.`);
  }

  // Distances are in metres. Equal steps in 1 / distance change the sharp zone evenly.
  function focusRange(caps) {
    const r = caps.focusDistance;
    if (!(caps.focusMode || []).includes('manual') || !r || !(r.max > r.min)) return null;
    const inMetres = !(r.max > 20 && Number.isFinite(r.max));     // some webcams use their own units
    const near = inMetres ? Math.max(r.min, 0.05) : r.min, far = inMetres ? Math.max(near * 2, Math.min(r.max, 5)) : r.max;
    if (far > r.max) return null;
    return part => inMetres ? 1 / ((1 - part) / near + part / far) : near + part * (far - near);
  }
  const setFocus = part => track.applyConstraints({ advanced: [{ focusMode: 'manual', focusDistance: focus(part) }] });

  async function live(me) {
    say('Starting the camera…');
    let got;
    try {
      got = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 2048 }, height: { ideal: 1536 } } });
    } catch (e) { if (me === visit) native(e.name === 'NotAllowedError' ? 'The page may not use the camera.' : 'No camera could be opened here.'); return; }
    if (me !== visit) { got.getTracks().forEach(t => t.stop()); return; }
    stream = got; track = got.getVideoTracks()[0];
    await wait(300);                     // Chrome knows the abilities of the camera only after a moment
    if (me !== visit) return;
    focus = focusRange(track.getCapabilities ? track.getCapabilities() : {});
    if (!focus) { native('This camera does not let a web page set the focus.'); return; }
    video.srcObject = stream; video.hidden = false; $('.clive').hidden = false; $('.cnative').hidden = true;
    try { await video.play(); await setFocus(0); } catch (e) { if (me === visit) native('This camera does not let a web page set the focus.'); return; }
    say(''); slider.value = 0; show();
  }
  const frame = () => new Promise(r => { if (video.requestVideoFrameCallback) { video.requestVideoFrameCallback(r); setTimeout(r, 500); } else setTimeout(r, 100); });
  async function shoot() {
    await frame(); await frame();
    const c = document.createElement('canvas'), s = Math.min(1, 2048 / Math.max(video.videoWidth, video.videoHeight));
    c.width = Math.round(video.videoWidth * s); c.height = Math.round(video.videoHeight * s); c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    shots.push(c);
  }
  async function guarded(work) {
    if (busy) return; const me = visit; busy = true; show();
    try { await work(me); } catch (e) { console.error(e); if (me === visit) say('That did not work: ' + (e.message || e)); }
    if (me === visit) { busy = false; show(); }
  }
  const sweep = () => guarded(async me => {
    const n = +$('select').value; shots = [];
    for (let i = 0; i < n; i++) {
      say(`Hold still. Photo ${i + 1} of ${n}`); await setFocus(i / (n - 1)); slider.value = 100 * i / (n - 1);
      await wait(i ? 500 : 900);         // the lens needs a moment to move
      if (me !== visit) return;
      await shoot(); if (me !== visit) return; show();
    }
    say('Done. Fuse the photos, or take them again.');
  });

  let moving = false;                    // move the focus while the slider is dragged, one step at a time
  slider.addEventListener('input', async () => {
    if (moving || !focus) return; moving = true;
    try { let v; do { v = slider.value; await setFocus(v / 100); } while (focus && v !== slider.value); } catch (e) { /* camera closed */ }
    moving = false;
  });
  dlg.querySelectorAll('.cnative input').forEach(input => input.addEventListener('change', () => {
    const files = [...input.files]; input.value = '';
    guarded(async me => {
      let bad = 0;
      for (const f of files.slice(0, opts.max - shots.length)) { try { const c = await opts.load(f); if (me !== visit) return; shots.push(c); } catch (e) { bad++; } }
      say(bad ? 'Could not read that image.' : 'Now focus on something else, from the same place.');
    });
  }));
  dlg.addEventListener('click', e => {
    const a = e.target.dataset.c;
    if (a === 'close') dlg.close(); else if (a === 'sweep') sweep(); else if (a === 'one') guarded(shoot);
    else if (a === 'use') { const got = shots; dlg.close(); opts.done(got); }
  });
  dlg.addEventListener('close', () => { visit++; busy = false; stop(); shots = []; document.documentElement.style.overflow = ''; });

  window.openCamera = o => {
    opts = o; shots = []; const me = ++visit;
    video.hidden = true; $('.clive').hidden = $('.cnative').hidden = true;
    show(); dlg.showModal(); document.documentElement.style.overflow = 'hidden';
    const md = navigator.mediaDevices, can = md && md.getUserMedia && md.getSupportedConstraints && md.getSupportedConstraints().focusDistance;
    if (can) live(me); else native('This browser cannot set the focus itself.');      // do not ask for the camera in vain
  };
})();
