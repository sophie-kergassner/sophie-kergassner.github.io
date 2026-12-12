// Story version of the project page. Plain JS, no WebGPU: every image is pre-rendered with the Python reference
// implementation (render_explainer.py, render_story.py, render_stats.py, render_teaser.py), so it all works on phones.
// The 1D edge / line figure and the filter kernels are computed live in the browser.

const BASE = 'projects/phase-aligned-metamers/explainer/';

// render_explainer.py (fit.json): intensity fit of the face image, gaze at (row 400, col 700), crop x 256..1536
const FIT = {
    levels: [4, 5, 6],
    std: [0.04059, 0.05532, 0.05663],
    m: 0.0080237, b: 0.0107261, cutoff: 4,
    gaze: [0.390625, 0.346875],   // (y, x) as fractions of the crop
};

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => [...el.querySelectorAll(q)];
const h = (tag, attrs = {}, kids = []) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') el.className = v;
        else if (k === 'style') el.style.cssText = v;
        else if (k === 'html') el.innerHTML = v;
        else el.setAttribute(k, v);
    }
    for (const c of [].concat(kids)) if (c !== null && c !== undefined) el.append(c);
    return el;
};
const SVGNS = 'http://www.w3.org/2000/svg';
const s = (tag, attrs = {}) => {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
};
const maskUrl = (el, url) => { el.style.webkitMaskImage = `url(${url})`; el.style.maskImage = `url(${url})`; };
const gazeEl = (y, x) => h('div', { class: 'gaze', style: `left:${x * 100}%; top:${y * 100}%` });
const clamp01 = v => Math.min(Math.max(v, 0), 1);
const ease = t => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

// a band image with its missing region hatched (missing<k>.png: alpha = 1 where level k is blurred away)
function bandLayer(src, hatchLevel) {
    const el = h('div', { class: 'layer' }, h('img', { src: BASE + src, alt: '', decoding: 'async' }));
    if (hatchLevel !== null && hatchLevel !== undefined) {
        const ht = h('div', { class: 'hatch' });
        maskUrl(ht, `${BASE}missing${hatchLevel}.png`);
        el.append(ht);
    }
    return el;
}
function segmented(root, sel, onPick) {
    const btns = $$(sel, root);
    btns.forEach(b => b.addEventListener('click', () => {
        btns.forEach(x => x.classList.toggle('on', x === b));
        onPick(b);
    }));
}
// fill slider (.v2-fill): the fill follows the value; returns a function that redraws it
function fillSlider(label, fmt) {
    const input = $('input', label), val = $('.val', label);
    const upd = () => {
        label.style.setProperty('--p', `${(input.value - input.min) / (input.max - input.min) * 100}%`);
        if (val && fmt) val.textContent = fmt(+input.value);
    };
    input.addEventListener('input', upd);
    upd();
    return upd;
}
// runs `tick(time)` every frame while `el` is on screen, until stop() is called (e.g. on the first user input)
function whileVisible(el, tick) {
    let on = false, raf = 0, stopped = reduceMotion;
    const loop = now => { if (!on || stopped) return; tick(now); raf = requestAnimationFrame(loop); };
    new IntersectionObserver(([e]) => {
        on = e.isIntersecting;
        cancelAnimationFrame(raf);
        if (on && !stopped) raf = requestAnimationFrame(loop);
    }, { threshold: 0.25 }).observe(el);
    return { stop() { stopped = true; cancelAnimationFrame(raf); }, get stopped() { return stopped; } };
}
// drag to set a CSS variable --wipe on `root` (0..100 %); pointer capture so the release is always seen
function wipeDrag(root, onChange) {
    let drag = false;
    const set = ev => {
        const r = root.getBoundingClientRect();
        const t = clamp01((ev.clientX - r.left) / r.width);
        root.style.setProperty('--wipe', `${t * 100}%`);
        onChange && onChange(t);
    };
    root.addEventListener('pointerdown', ev => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        drag = true;
        root.setPointerCapture(ev.pointerId);
        set(ev);
    });
    root.addEventListener('pointermove', ev => { if (drag) set(ev); });
    const end = ev => { drag = false; if (root.hasPointerCapture(ev.pointerId)) root.releasePointerCapture(ev.pointerId); };
    root.addEventListener('pointerup', end);
    root.addEventListener('pointercancel', end);
    root.addEventListener('lostpointercapture', () => { drag = false; });
    root.addEventListener('keydown', ev => {
        if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
        const cur = parseFloat(root.style.getPropertyValue('--wipe')) || 50;
        const v = Math.min(Math.max(cur + (ev.key === 'ArrowLeft' ? -5 : 5), 0), 100);
        root.style.setProperty('--wipe', `${v}%`);
        onChange && onChange(v / 100);
        ev.preventDefault();
    });
}

/* ------------------------------------------------------------------ section index */
function initNav() {
    const links = $$('.v2-nav a');
    const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver(entries => {
        for (const e of entries) {
            if (!e.isIntersecting) continue;
            links.forEach(a => a.classList.remove('on'));
            const a = map.get(e.target.id);
            if (!a) continue;
            a.classList.add('on');
            const ol = a.closest('ol');
            ol.scrollTo({ left: a.offsetLeft - ol.clientWidth / 2 + a.clientWidth / 2, behavior: 'smooth' });
        }
    }, { rootMargin: '-45% 0px -50% 0px' });
    map.forEach((_, id) => { const el = document.getElementById(id); if (el) io.observe(el); });
}

/* ------------------------------------------------------------------ teaser */
// One video holds both versions stacked: foveated in the top half, ours in the bottom half, so they never drift
// apart. The canvas shows the top half left of the wipe and the bottom half right of it.
function initTeaser(root) {
    const video = $('video', root), canvas = $('canvas', root), ctx = canvas.getContext('2d');
    const poster = new Image();
    poster.src = root.dataset.poster;
    const gz = $('.gaze', root), btn = document.getElementById(root.dataset.button);
    const FPS = 15;
    let path = null, wipe = 0.5;
    fetch(root.dataset.gaze).then(r => r.json()).then(p => { path = p; draw(); }).catch(() => {});

    function draw() {
        const src = video.readyState >= 2 ? video : (poster.complete && poster.naturalWidth ? poster : null);
        if (!src) return;
        const W = src.videoWidth || src.naturalWidth, H2 = (src.videoHeight || src.naturalHeight) / 2;
        if (canvas.width !== W) { canvas.width = W; canvas.height = H2; }
        const x = Math.round(wipe * W);
        if (x < W) ctx.drawImage(src, x, H2, W - x, H2, x, 0, W - x, H2);   // ours (bottom half), right
        if (x > 0) ctx.drawImage(src, 0, 0, x, H2, 0, 0, x, H2);             // foveated (top half), left
        if (path) {
            const n = src === video ? Math.floor(video.currentTime * FPS + 1e-3) % path.length : 0;
            gz.style.top = `${path[n][0] * 100}%`; gz.style.left = `${path[n][1] * 100}%`;
            gz.hidden = false;
        }
    }
    let raf = 0;
    const loop = () => { draw(); if (!video.paused) raf = requestAnimationFrame(loop); };
    video.addEventListener('play', () => { cancelAnimationFrame(raf); loop(); });
    video.addEventListener('loadeddata', draw);
    video.addEventListener('seeked', draw);
    poster.addEventListener('load', draw);
    wipeDrag(root, t => { wipe = t; if (video.paused) draw(); });

    // the icons of the real-time demo (realtime/main.js: GAZE_ICON, FS_ICON), drawn at 0.85 px per unit
    const ICO = (box, path) => `<svg viewBox="${box.join(' ')}" width="${box[2] * 0.85}" height="${box[3] * 0.85}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;
    const ICON = { pause: ICO([6, 3.5, 12, 17], '<path d="M7 5v14M17 5v14"/>'), play: ICO([6, 3.5, 12, 17], '<path d="M7 4.5v15L17 12z"/>') };
    const FS_ICON = {
        enter: '<svg viewBox="0 0 32 18" width="27.2" height="15.3" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 6V1h6M25 1h6v5M31 12v5h-6M7 17H1v-5"/></svg>',
        exit: '<svg viewBox="0 0 32 18" width="27.2" height="15.3" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 1v5H1M31 6h-6V1M25 17v-5h6M1 12h6v5"/></svg>',
    };
    const label = () => {
        btn.innerHTML = video.paused ? ICON.play : ICON.pause;
        btn.title = video.paused ? 'Move the gaze' : 'Hold the gaze';
        btn.setAttribute('aria-label', btn.title);
    };
    const fs = $('.teaser-fs', root);
    if (fs) fs.innerHTML = FS_ICON.enter;
    document.addEventListener('fullscreenchange', () => { if (fs) fs.innerHTML = document.fullscreenElement === root ? FS_ICON.exit : FS_ICON.enter; });
    if (fs) fs.addEventListener('click', () => {
        if (document.fullscreenElement) document.exitFullscreen(); else root.requestFullscreen && root.requestFullscreen().catch(() => {});
    });
    // the icons are buttons inside the draggable image: clicks on them do not move the divider
    $$('.teaser-icons button', root).forEach(b => b.addEventListener('pointerdown', ev => ev.stopPropagation()));
    let userPaused = reduceMotion;
    btn.addEventListener('click', () => {
        if (video.paused) { userPaused = false; video.play().catch(() => {}); } else { userPaused = true; video.pause(); }
    });
    video.addEventListener('play', label); video.addEventListener('pause', label);
    label();
    new IntersectionObserver(([e]) => {
        if (e.isIntersecting && !userPaused) video.play().catch(() => {});
        else if (!e.isIntersecting) video.pause();
    }, { threshold: 0.3 }).observe(root);
}

/* ------------------------------------------------------------------ pyramid stack (sections 1 and 4) */
function buildStack(stack, hatchFor, withGaze, n = 5) {
    const names = ['L0', 'L1', 'L2', 'L3', 'L4'];
    const layers = [];
    for (let i = 0; i < n; i++) {
        // the content (5:4) sits in an inner box: on narrow screens the layer shows a 2:1 strip of it, as the photo
        const inner = h('div', { class: 'layer-inner' }, h('img', { src: `${BASE}band${i}.webp`, alt: '', decoding: 'async' }));
        const el = h('div', { class: 'layer' }, inner);
        el.inner = inner;
        const ht = hatchFor(i);
        if (ht) inner.append(ht);
        if (withGaze && i === 0) inner.append(gazeEl(FIT.gaze[0], FIT.gaze[1]));
        el.style.setProperty('--i', i);
        el.style.zIndex = 10 - i;
        stack.append(el);
        const t = h('span', { class: 'tag' }, names[i]);
        t.style.setProperty('--i', i);
        stack.append(t);
        layers.push(el);
    }
    return layers;
}

/* ------------------------------------------------------------------ 1: foveation strength */
const NFOV = 13;          // fov0 .. fov12: foveation strength 0, 1/6, .., 2 (render_story.py)
const SMAX = 2;
function initPyramid(root) {
    const pimg = $('.pyr-img', root), stack = $('.pyr-stack', root), note = $('.pyr-note', root);   // note: moved into the stack
    const fovs = [], inner = h('div', { class: 'pyr-inner' });
    pimg.append(inner);
    for (let i = 0; i < NFOV; i++) {
        const im = h('img', { src: `${BASE}fov${i}.webp`, alt: i ? '' : 'Image at the selected foveation strength', decoding: 'async' });
        im.style.opacity = i === 0 ? 1 : 0;
        inner.append(im); fovs.push(im);
    }
    inner.append(gazeEl(FIT.gaze[0], FIT.gaze[1]));
    const hatches = [];
    const layers = buildStack(stack, () => { const ht = h('div', { class: 'hatch' }); hatches.push(ht); return ht; }, true, 4);
    // the note: above the stack, with an arrow onto a point in the hatched, right half of L0 (a marker inside the
    // layer, so it follows the layer's 3D transform)
    const target = h('div', { class: 'pyr-target' });
    layers[0].inner.append(target);
    stack.append(note);
    const svg = s('svg', { class: 'pyr-arrow' });
    const defs = s('defs'), mk = s('marker', { id: 'pyrArrow', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' });
    mk.append(s('path', { d: 'M0,0 L10,5 L0,10 z', fill: '#b0345e' })); defs.append(mk); svg.append(defs);
    const arrow = s('path', { 'marker-end': 'url(#pyrArrow)' });
    svg.append(arrow); stack.append(svg);
    const placeNote = () => {
        const sr = stack.getBoundingClientRect(), r = layers[0].getBoundingClientRect(), t = target.getBoundingClientRect();
        const tx = t.left - sr.left, ty = t.top - sr.top;
        // beside the top of L0, in the empty corner left of it (the layer is a tilted rhombus)
        note.style.left = `${Math.max(0, r.left - sr.left)}px`;
        note.style.top = `${r.top - sr.top}px`;
        svg.setAttribute('viewBox', `0 0 ${sr.width} ${sr.height}`);
        const nx = note.offsetLeft + note.offsetWidth + 6, ny = note.offsetTop + note.offsetHeight * 0.5;
        arrow.setAttribute('d', `M${nx},${ny} C${tx},${ny} ${tx},${ny} ${tx},${ty - 4}`);
    };
    new ResizeObserver(placeNote).observe(stack);
    requestAnimationFrame(placeNote);

    // missing masks from the level map. Level k fades out between strength * level = k and k + 0.5 (the method's
    // masks fade over a whole level; the steeper ramp here makes the growth from the periphery inwards visible)
    const lvImg = new Image();
    let lv = null, W = 0, H = 0;
    const cv = document.createElement('canvas'), cx = cv.getContext('2d', { willReadFrequently: true });
    lvImg.onload = () => {
        W = cv.width = lvImg.naturalWidth; H = cv.height = lvImg.naturalHeight;
        cx.drawImage(lvImg, 0, 0);
        const d = cx.getImageData(0, 0, W, H).data;
        lv = new Float32Array(W * H);
        for (let i = 0; i < W * H; i++) lv[i] = d[4 * i] / 255 * 4;
        apply();
    };
    lvImg.src = BASE + 'levelmap.png';

    const input = $('input', root), label = $('.v2-fill', root);
    const redrawFill = fillSlider(label, v => `${v}%`);
    let pending = false;
    function apply() {
        const sgt = input.value / 100;
        const x = sgt / SMAX * (NFOV - 1), i0 = Math.floor(x), f = x - i0;
        fovs.forEach((im, i) => { im.style.opacity = i <= i0 ? 1 : (i === i0 + 1 ? f : 0); });
        note.style.opacity = clamp01(sgt * 4); svg.style.opacity = note.style.opacity;
        if (!lv || pending) return;
        pending = true;
        requestAnimationFrame(() => {
            pending = false;
            const s2 = input.value / 100, im = cx.createImageData(W, H);
            for (let k = 0; k < hatches.length; k++) {
                for (let i = 0; i < W * H; i++) im.data[4 * i + 3] = 255 * clamp01((s2 * lv[i] - k) * 2);
                cx.putImageData(im, 0, 0);
                maskUrl(hatches[k], cv.toDataURL());
            }
        });
    }
    input.addEventListener('input', apply);
    // until the first interaction: the foveation grows by itself, holds, and starts over
    const anim = whileVisible(root, now => {
        const T = 8000, t = (now % T) / T;
        const v = t < 0.6 ? ease(t / 0.6) : (t < 0.9 ? 1 : 1 - ease((t - 0.9) / 0.1));
        input.value = Math.round(v * SMAX * 100);
        redrawFill(); apply();
    });
    ['pointerdown', 'keydown', 'focus'].forEach(ev => input.addEventListener(ev, () => anim.stop()));
    if (reduceMotion) { input.value = 100; redrawFill(); }
    apply();
}

/* ------------------------------------------------------------------ 2: statistics of the missing signal */
function initStats(root) {
    const out = $('.rebuilt', root), enh = $('canvas.enhanced', root);
    const knobs = ['int', 'dir', 'phase'].map(k => $(`input[name=${k}]`, root));
    const STEPS = 6;   // 7 steps per slider (render_stats.py: keep = 0, 1/6, .., 1)
    const redraw = $$('.v2-fill', root).map(l => fillSlider(l, v => `${Math.round(v / STEPS * 100)}%`));
    let scale = null, fovData = null;
    const N = 384;
    enh.width = enh.height = N;
    const ctx = enh.getContext('2d', { willReadFrequently: true });
    const off = document.createElement('canvas'); off.width = off.height = N;
    const octx = off.getContext('2d', { willReadFrequently: true });
    const fov = new Image();
    fov.onload = () => { octx.drawImage(fov, 0, 0, N, N); fovData = octx.getImageData(0, 0, N, N).data; compose(); };
    fov.src = BASE + 'stats/fov.webp';
    fetch(BASE + 'stats/stats.json').then(r => r.json()).then(j => { scale = j.scale; compose(); }).catch(() => {});

    // blurred + rebuilt signal (added to the luma = to R, G and B alike)
    function compose() {
        if (!fovData || scale === null || !out.complete || !out.naturalWidth) return;
        octx.drawImage(out, 0, 0, N, N);
        const r = octx.getImageData(0, 0, N, N).data, im = ctx.createImageData(N, N);
        for (let i = 0; i < N * N * 4; i += 4) {
            const n = (r[i] / 255 - 0.5) * 2 * scale * 255;
            im.data[i] = fovData[i] + n; im.data[i + 1] = fovData[i + 1] + n; im.data[i + 2] = fovData[i + 2] + n; im.data[i + 3] = 255;
        }
        ctx.putImageData(im, 0, 0);
    }
    out.addEventListener('load', compose);
    const show = () => { out.src = `${BASE}stats/r${knobs.map(k => k.value).join('')}.webp`; };
    knobs.forEach(k => k.addEventListener('input', show));

    // until the first interaction: each statistic is turned down to random and back up, one after the other
    const seq = [];
    for (const k of [2, 1, 0]) {          // phase, orientation, intensity
        for (let v = STEPS; v >= 0; v--) seq.push([k, v, v === 0 ? 1400 : 260]);
        for (let v = 1; v <= STEPS; v++) seq.push([k, v, v === STEPS ? 1400 : 260]);
    }
    let si = 0, next = 0;
    const anim = whileVisible(root, now => {
        if (now < next) return;
        const [k, v, hold] = seq[si];
        knobs[k].value = v; redraw[k](); show();
        si = (si + 1) % seq.length; next = now + hold;
    });
    knobs.forEach(k => ['pointerdown', 'keydown', 'focus'].forEach(ev => k.addEventListener(ev, () => anim.stop())));
    seq.forEach(([k, v]) => { const key = [STEPS, STEPS, STEPS]; key[k] = v; new Image().src = `${BASE}stats/r${key.join('')}.webp`; });   // preload
    show();
}

/* ------------------------------------------------------------------ 3: phase in 1D (computed live) */
function erf(x) {   // Abramowitz & Stegun 7.1.26
    const t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return x >= 0 ? y : -y;
}
function fft(re, im, inv) {   // in place, radix 2
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const ang = 2 * Math.PI / len * (inv ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
        for (let i = 0; i < n; i += len) {
            let cr = 1, ci = 0;
            for (let j = 0; j < len / 2; j++) {
                const a = i + j, b = a + len / 2;
                const br = re[b] * cr - im[b] * ci, bi = re[b] * ci + im[b] * cr;
                re[b] = re[a] - br; im[b] = im[a] - bi; re[a] += br; im[a] += bi;
                const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
            }
        }
    }
    if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
function hilbert(x) {   // x.length: a power of 2
    const n = x.length, re = Float64Array.from(x), im = new Float64Array(n);
    fft(re, im, false);
    for (let k = 0; k < n; k++) {
        const sg = k === 0 || k === n / 2 ? 0 : (k < n / 2 ? 1 : -1);   // multiply by -i sgn(f)
        const r = re[k], i = im[k];
        re[k] = sg * i; im[k] = -sg * r;
    }
    fft(re, im, true);
    return re;
}
// an ideal signal, smoothed with sigma: bands = differences between octaves, plus the coarse rest
function idealSignal(NB, smooth) {
    const M = 4096, DOM = 4, XR = 0.7, S0 = 0.014;
    const xs = Float64Array.from({ length: M }, (_, i) => -DOM + 2 * DOM * i / M);
    const sig = k => S0 * 2 ** k;
    const i0 = Math.round((-XR + DOM) / (2 * DOM) * M), i1 = Math.round((XR + DOM) / (2 * DOM) * M);
    const pick = a => { const o = []; for (let i = i0; i <= i1; i += 4) o.push(a[i]); return o; };
    const bands = [], hil = [];
    for (let k = 0; k < NB; k++) {
        const b = xs.map(x => smooth(x, sig(k), S0) - smooth(x, sig(k + 1), S0));
        bands.push(pick(b)); hil.push(pick(hilbert(b)));
    }
    return { bands, hil, resid: pick(xs.map(x => smooth(x, sig(NB), S0))) };
}
const edgeSmooth = (x, sg) => 0.5 * (1 + erf(x / (sg * Math.SQRT2)));
const lineSmooth = (x, sg, s0) => s0 / sg * Math.exp(-x * x / (2 * sg * sg));   // a thin bright line

function initPhase1D(root) {
    const NB = 5;
    const FOV_A = [0, 0.25, 0.7, 1, 1];   // a Gaussian blur: the finest band is gone, the next ones fade less and less
    const grid = $('.p1d', root);
    const VW = 400, VH = 40, SVH = 80;   // curve viewBoxes (stretched to the column; strokes keep their width)
    const curve = (sum) => {
        const sv = s('svg', { class: 'curve' + (sum ? ' sum' : ''), viewBox: `0 0 ${VW} ${sum ? SVH : VH}`, preserveAspectRatio: 'none' });
        const H = sum ? SVH : VH;
        sv.append(s('line', { x1: 0, x2: VW, y1: H / 2, y2: H / 2, class: 'axis' }), s('line', { x1: VW / 2, x2: VW / 2, y1: 0, y2: H, class: 'guide' }));
        const ghost = s('path', { class: 'ghost' }), cur = s('path', { class: 'cur' });
        sv.append(ghost, cur);
        return { sv, ghost, cur, H };
    };
    const tileCv = (sum) => { const c = h('canvas', { class: 'tile1d' + (sum ? ' sum' : '') }); c.height = 1; return c; };
    // one row per band: label and phase slider (head), curve, the band as an image (CSS grid areas: head curve tile);
    // the notes sit directly above the curve and image of L0 and of the sum (area note)
    const row = (cls, kids) => { const r = h('div', { class: 'p1row ' + cls }, kids); grid.append(r); return r; };
    const bandNote = h('div', { class: 'note p1note' });
    const rows = [];
    for (let k = 0; k < NB; k++) {
        const label = h('label', { class: 'v2-fill' }, [
            h('input', { type: 'range', min: -180, max: 180, step: 1, value: 0, 'aria-label': `Phase of band L${k}` }),
            h('span', { class: 'v2-fill-text' }, [h('span', {}, 'Phase'), h('span', { class: 'val' })]),
        ]);
        const c = curve(false), tile = tileCv(false);
        row(k === 0 ? 'band withnote' : 'band', [h('div', { class: 'p1head' }, [h('span', { class: 'lv' }, `L${k}`), label]),
            k === 0 ? bandNote : null, h('div', { class: 'curvecell' }, c.sv), h('div', { class: 'tilecell' }, tile)]);
        const input = $('input', label);
        const redraw = fillSlider(label, v => `${v}°`);
        input.addEventListener('input', () => turn(k, +input.value * Math.PI / 180 - basePhase()));
        rows.push({ input, redraw, c, tile });
    }
    const sumNote = h('div', { class: 'note p1note' });
    const sc = curve(true), sumTile = tileCv(true);
    row('p1sum withnote', [h('div', { class: 'p1head' }, h('span', { class: 'lv' }, 'Sum of L0–L4')), sumNote,
        h('div', { class: 'curvecell' }, sc.sv), h('div', { class: 'tilecell' }, sumTile)]);

    const SRC = [idealSignal(NB, edgeSmooth), idealSignal(NB, lineSmooth)];
    const n = SRC[0].resid.length;
    const peak = Math.max(...SRC.flatMap(d => d.bands.flatMap(b => b.map(Math.abs))));
    // the sum of the five bands: zero mean, so grey where there is no signal (the coarse rest is left out)
    const sumPeak = Math.max(...SRC.map(d => Math.max(...d.resid.map((_, j) => Math.abs(d.bands.reduce((a, b) => a + b[j], 0))))));
    const px = j => (j / (n - 1) * VW).toFixed(1);
    const yOf = (v, H, p) => (H / 2 - v / p * H * 0.42).toFixed(1);
    const paintTile = (cv, vals, p) => {
        if (cv.width !== vals.length) cv.width = vals.length;
        const ctx = cv.getContext('2d'), im = ctx.createImageData(vals.length, 1);
        vals.forEach((v, i) => { const g = Math.round(255 * clamp01(0.5 + 0.5 * v / p)); im.data.set([g, g, g, 255], i * 4); });
        ctx.putImageData(im, 0, 0);
    };
    // the sliders show the absolute phase of a band: an edge has the odd phase 90 deg, a line the even phase 0
    const BASE_PHASE = [Math.PI / 2, 0];
    let mix = 0, mode = 'orig';
    const cur = { a: Array(NB).fill(1), d: Array(NB).fill(0) };
    let tgt = { a: [...cur.a], d: [...cur.d], mix: 0 };
    const lerp = (a, b, t) => a + (b - a) * t;
    const field = (key, k, j) => lerp(SRC[0][key][k][j], SRC[1][key][k][j], mix);
    const basePhase = () => lerp(BASE_PHASE[0], BASE_PHASE[1], mix);
    const wrapDeg = r => Math.round(((r * 180 / Math.PI + 540) % 360) - 180);

    function draw() {
        const sum = new Array(n).fill(0), orig = new Array(n).fill(0);
        for (let k = 0; k < NB; k++) {
            const c = Math.cos(cur.d[k]) * cur.a[k], sn = Math.sin(cur.d[k]) * cur.a[k];
            const b = Array.from({ length: n }, (_, j) => field('bands', k, j));
            const vals = b.map((x, j) => c * x + sn * field('hil', k, j));
            vals.forEach((v, j) => { sum[j] += v; orig[j] += b[j]; });
            const r = rows[k];
            r.c.cur.setAttribute('d', 'M' + vals.map((v, j) => `${px(j)},${yOf(v, VH, peak)}`).join(' L'));
            r.c.ghost.setAttribute('d', 'M' + b.map((v, j) => `${px(j)},${yOf(v, VH, peak)}`).join(' L'));
            r.c.ghost.style.opacity = cur.a[k] < 0.98 || Math.abs(Math.sin(cur.d[k] / 2)) > 0.03 ? 1 : 0;
            if (document.activeElement !== r.input) { r.input.value = wrapDeg(basePhase() + cur.d[k]); r.redraw(); }
            paintTile(r.tile, vals, peak);
        }
        sc.ghost.setAttribute('d', 'M' + orig.map((v, j) => `${px(j)},${yOf(v, SVH, sumPeak)}`).join(' L'));
        sc.cur.setAttribute('d', 'M' + sum.map((v, j) => `${px(j)},${yOf(v, SVH, sumPeak)}`).join(' L'));
        paintTile(sumTile, sum, sumPeak);
        annotate();
    }
    // what the figure shows right now, in words
    function annotate() {
        const what = mix < 0.5 ? 'edge' : 'line';
        const set = (b, sm) => { bandNote.textContent = b; sumNote.textContent = sm; };
        if (mode === 'orig') return set(what === 'edge' ? 'The steepest slopes line up.' : 'The peaks line up.', `A sharp ${what}.`);
        if (mode === 'fov') return set('The fine bands fade.', `The ${what} looks blurry.`);
        if (mode === 'rand') return set(what === 'edge' ? 'The slopes are out of line.' : 'The peaks are out of line.', `Fine detail is back, but not the ${what}.`);
        if (mode === 'ours') return set(what === 'edge' ? 'The steepest slopes line up.' : 'The peaks line up.', `Bands aligned: the ${what} is sharp again.`);
        // set by hand: aligned or not, and if aligned, which structure the common phase makes
        const mean = Math.atan2(cur.d.reduce((a, d) => a + Math.sin(d), 0), cur.d.reduce((a, d) => a + Math.cos(d), 0));
        const spread = Math.max(...cur.d.map(d => Math.abs(Math.atan2(Math.sin(d - mean), Math.cos(d - mean)))));
        if (spread > 0.35) return set('The bands are out of line.', 'No sharp structure: the bands work against each other.');
        const ph = basePhase() + mean, c = Math.cos(ph), sn = Math.sin(ph);
        set('All bands line up.', Math.abs(c) > 0.92 ? `Same phase everywhere: a ${c > 0 ? 'bright' : 'dark'} line.`
            : Math.abs(sn) > 0.92 ? 'Same phase everywhere: an edge.' : 'Same phase everywhere: between a line and an edge.');
    }
    function turn(k, d) {
        cancelAnimationFrame(raf);
        mode = 'hand';
        $$('.modes button[data-mode]', root).forEach(b => b.classList.remove('on'));
        cur.d[k] = d;
        cur.a = cur.a.map(() => 1);
        tgt = { a: [...cur.a], d: [...cur.d], mix: tgt.mix };
        draw();
    }
    let raf = 0;
    function animate() {
        cancelAnimationFrame(raf);
        if (reduceMotion) { cur.a = [...tgt.a]; cur.d = [...tgt.d]; mix = tgt.mix; draw(); return; }
        const from = { a: [...cur.a], d: [...cur.d], mix }, dur = 700;
        const dd = from.d.map((d, k) => { let x = tgt.d[k] - d; x -= 2 * Math.PI * Math.round(x / (2 * Math.PI)); return x; });
        let t0 = null;   // the start: the time of the first frame (frame times and performance.now() can disagree)
        const step = now => {
            if (t0 === null) t0 = now;
            const t = clamp01((now - t0) / dur), e = ease(t);
            for (let k = 0; k < NB; k++) { cur.a[k] = lerp(from.a[k], tgt.a[k], e); cur.d[k] = from.d[k] + dd[k] * e; }
            mix = lerp(from.mix, tgt.mix, e);
            draw();
            if (t < 1) raf = requestAnimationFrame(step);
        };
        raf = requestAnimationFrame(step);
    }
    const rnd = () => (Math.PI / 3 + Math.random() * 2 * Math.PI / 3) * (Math.random() < 0.5 ? -1 : 1);
    function setMode(m) {
        mode = m;
        $$('.modes button[data-mode]', root).forEach(b => b.classList.toggle('on', b.dataset.mode === m));
        tgt = {
            a: Array.from({ length: NB }, (_, k) => (m === 'fov' ? FOV_A[k] : 1)),
            d: Array.from({ length: NB }, (_, k) => (m === 'rand' && FOV_A[k] < 1 ? rnd() : 0)),
            mix: tgt.mix,
        };
        animate();
    }
    $$('.modes button[data-mode]', root).forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
    $('.reroll', root).addEventListener('click', () => setMode('rand'));
    segmented(root, '.sources button', b => { tgt.mix = b.dataset.src === 'line' ? 1 : 0; animate(); });
    setMode('orig');
}

/* ------------------------------------------------------------------ 4a: the analysis kernel (analytic, live) */
// steerable filter pair (Freeman & Adelson 1991): G2 = 2nd derivative of a Gaussian, H2 = its Hilbert transform.
// Left: the kernel turning (orientation). Right: at a fixed orientation, the mix of G and H changing (phase):
// cos(phi) G + sin(phi) H goes from a line detector to an edge detector and back. The pipeline samples the kernels
// on 9 x 9 pixels; here they are drawn at full resolution.
function initKernel(root) {
    const cg = $('canvas.kg', root), ch = $('canvas.kh', root);
    const N = 216, R = 2.6;
    [cg, ch].forEach(c => { c.width = c.height = N; });
    const B = [];   // Ga, Gb, Gc, Ha, Hb, Hc, Hd on the grid
    for (let i = 0; i < 7; i++) B.push(new Float32Array(N * N));
    for (let py = 0; py < N; py++) for (let px = 0; px < N; px++) {
        const x = (px / (N - 1) * 2 - 1) * R, y = (py / (N - 1) * 2 - 1) * R, e = Math.exp(-(x * x + y * y)), i = py * N + px;
        B[0][i] = 0.9213 * (2 * x * x - 1) * e; B[1][i] = 1.843 * x * y * e; B[2][i] = 0.9213 * (2 * y * y - 1) * e;
        B[3][i] = 0.9780 * (-2.254 * x + x * x * x) * e; B[4][i] = 0.9780 * (-0.7515 + x * x) * y * e;
        B[5][i] = 0.9780 * (-0.7515 + y * y) * x * e; B[6][i] = 0.9780 * (-2.254 * y + y * y * y) * e;
    }
    const G = (i, c, sn) => c * c * B[0][i] - 2 * c * sn * B[1][i] + sn * sn * B[2][i];
    const H = (i, c, sn) => c ** 3 * B[3][i] - 3 * c * c * sn * B[4][i] + 3 * c * sn * sn * B[5][i] - sn ** 3 * B[6][i];
    const paint = (cv, f) => {
        const ctx = cv.getContext('2d'), im = ctx.createImageData(N, N);
        for (let i = 0; i < N * N; i++) {
            const g = Math.round(255 * clamp01(0.5 + 0.5 * f(i) / 0.95));
            im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = g; im.data[4 * i + 3] = 255;
        }
        ctx.putImageData(im, 0, 0);
    };
    function draw(t) {
        const th = t / 3.2, c = Math.cos(th), sn = Math.sin(th);
        paint(cg, i => G(i, c, sn));
        const ph = t / 2.2, cp = Math.cos(ph), sp = Math.sin(ph);
        paint(ch, i => cp * G(i, 1, 0) + sp * H(i, 1, 0) * 1.1);
    }
    draw(0.4);
    let last = 0;
    whileVisible(root, now => { if (now - last > 50) { last = now; draw(now / 1000); } });
}

/* ------------------------------------------------------------------ 4b: intensity, a line over all levels */
// render_story.py (intlv.json): the face foveated uniformly to level 2, so L0, L1 are missing, L2 .. L6 measured.
// The plot sits under the tiles, mirrored (L6 left, L0 right), one column per tile: band strength measured on
// L2 .. L6, the fitted line extended to L1, L0, and from there arrows up into the extrapolated tiles.
function initIntLadder(root) {
    const svgHost = $('.ilad-plot-host', root);
    fetch(BASE + 'intlv.json').then(r => r.json()).then(J => {
        const NL = 7, W = 700, H = 170, T = 34, B = 140, ymax = 0.07;
        const x = k => (NL - 1 - k + 0.5) * W / NL, y = v => B - (B - T) * v / ymax;
        const svg = s('svg', { class: 'ilad-plot', viewBox: `0 0 ${W} ${H}`, role: 'img',
            'aria-label': 'Band strength per pyramid level: measured on L6 to L2, a line fitted and extended to L1 and L0.' });
        for (let k = 0; k < NL; k++) svg.append(s('line', { x1: x(k), x2: x(k), y1: T, y2: B, class: 'grid' }));
        svg.append(s('line', { x1: 0, x2: W, y1: B, y2: B, class: 'grid' }));
        const t = (xx, yy, txt, a) => { const e = s('text', { x: xx, y: yy, 'text-anchor': a || 'start' }); e.textContent = txt; svg.append(e); };
        t(4, B - 4, 'band strength');
        const f = l => Math.max(J.m * l + J.b, 0);
        svg.append(s('line', { x1: x(6), y1: y(J.m * 6 + J.b), x2: x(J.cutoff), y2: y(J.m * J.cutoff + J.b), class: 'fit' }));
        svg.append(s('line', { x1: x(J.cutoff), y1: y(f(J.cutoff)), x2: x(0), y2: y(f(0)), class: 'ext-line' }));
        J.levels.forEach((l, i) => svg.append(s('circle', { cx: x(l), cy: y(J.std[i]), r: 4.5, class: 'pt-dot' })));
        for (let l = 0; l < J.cutoff; l++) {
            svg.append(s('path', { d: `M${x(l)},${y(f(l)) - 7} L${x(l)},${4}`, class: 'arrow', 'marker-end': 'url(#iladArrow)' }));
            svg.append(s('circle', { cx: x(l), cy: y(f(l)), r: 4.5, class: 'pt-x' }));
        }
        const defs = s('defs'), mk = s('marker', { id: 'iladArrow', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' });
        mk.append(s('path', { d: 'M0,0 L10,5 L0,10 z', fill: 'var(--t-int)' }));
        defs.append(mk); svg.prepend(defs);
        svgHost.append(svg);
    }).catch(() => {});
}

/* ------------------------------------------------------------------ 4b: intensity fit plot */
function fitPlot() {
    const W = 300, H = 160, L = 34, R = 290, T = 12, B = 132;
    const xmax = 6, ymax = 0.07;
    const x = l => L + (R - L) * l / xmax, y = v => B - (B - T) * v / ymax;
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Band strength per pyramid level: measured on L4 to L6, a line fitted and extended to L0 to L3.' });
    svg.append(s('rect', { x: x(-0.5), y: T, width: x(FIT.cutoff - 0.5) - x(-0.5), height: B - T, fill: '#f4f1ea' }));
    const t = (xx, yy, txt, a) => { const e = s('text', { x: xx, y: yy, 'text-anchor': a || 'start' }); e.textContent = txt; svg.append(e); };
    t(x(1.5), T + 12, 'missing levels', 'middle');
    for (let l = 0; l <= xmax; l++) {
        svg.append(s('line', { x1: x(l), x2: x(l), y1: T, y2: B, class: 'grid' }));
        t(x(l), B + 14, `L${l}`, 'middle');
    }
    t(0, T + 4, 'std');
    const f = l => FIT.m * l + FIT.b;
    const ext = s('g', { class: 'ext-g' });
    ext.append(s('line', { x1: x(0), y1: y(f(0)), x2: x(FIT.cutoff), y2: y(f(FIT.cutoff)), class: 'ext-line' }));
    for (let l = 0; l < FIT.cutoff; l++) ext.append(s('circle', { cx: x(l), cy: y(f(l)), r: 4, class: 'pt-x' }));
    svg.append(ext, s('line', { x1: x(4), y1: y(f(4)), x2: x(6), y2: y(f(6)), class: 'fit' }));
    FIT.levels.forEach((l, i) => svg.append(s('circle', { cx: x(l), cy: y(FIT.std[i]), r: 4.5, class: 'pt-dot' })));
    const cap = h('p', { class: 'legend', html: 'Band strength per level, over the whole image: measured on the levels that exist everywhere (●), extended to the missing ones (○).' });
    return h('div', { class: 'fitplot' }, [svg, cap]);
}
/* ------------------------------------------------------------------ 6: study plots */
// 75 % thresholds (study/data/thresholds.csv), as the tolerated pyramid level L = log2(40 cpd / threshold):
// higher = a stronger foveation went unnoticed. Rows: [mask radius deg, threshold cpd, CI low cpd, CI high cpd].
const THR = {
    foveated_noCE: [[0, 25.62, 24.63, 27.976], [8, 10.791, 8.022, 14.411], [16, 5.61, 4.268, 7.418], [24, 4.7, 3.867, 6.2]],
    foveated_CE: [[0, 25.565, 24.575, 27.926], [8, 7.785, 6.812, 9.91], [16, 4.774, 3.876, 6.246], [24, 3.003, 2.477, 3.546]],
    intensity_adjusted: [[0, 23.83, 22.307, 25.574], [8, 10.247, 7.937, 12.407], [16, 5.957, 4.707, 8.424], [24, 4.237, 3.401, 5.502]],
    oriented: [[0, 23.936, 22.307, 25.186], [8, 13.63, 11.217, 19.563], [16, 4.896, 3.819, 7.38], [24, 3.859, 2.94, 5.507]],
    phase_aligned: [[0, 20.579, 17.303, 22.57], [8, 5.187, 3.769, 6.906], [16, 2.867, 1.989, 4.495], [24, 1.908, 1.451, 2.807]],
};
// colours, markers and dashes as in the paper (dataset/plots.ipynb)
const METHOD = {
    foveated_noCE: { label: 'Foveation', color: '#bf0c4c', marker: 'circle', dash: '' },
    foveated_CE: { label: 'Foveation + Contrast Enhancement', short: 'Foveation + CE', color: '#6e072c', marker: 'square', dash: '6 4' },
    intensity_adjusted: { label: 'Intensity', color: '#deaf6b', marker: 'up', dash: '2 3' },
    oriented: { label: '+ Orientation', color: '#de8400', marker: 'diamond', dash: '6 3 2 3' },
    phase_aligned: { label: '+ Phase (Ours)', color: '#377e8e', marker: 'down', dash: '' },
};
function markerPath(kind, r) {
    switch (kind) {
        case 'square': return `M${-r * 0.85},${-r * 0.85}h${1.7 * r}v${1.7 * r}h${-1.7 * r}z`;
        case 'up': return `M0,${-r * 1.1}L${r},${r * 0.75}L${-r},${r * 0.75}z`;
        case 'down': return `M0,${r * 1.1}L${r},${-r * 0.75}L${-r},${-r * 0.75}z`;
        case 'diamond': return `M0,${-r * 1.15}L${r},0L0,${r * 1.15}L${-r},0z`;
        default: return `M${r},0A${r},${r} 0 1 1 ${-r},0A${r},${r} 0 1 1 ${r},0z`;
    }
}
function initStudyPlot(root) {
    const keys = root.dataset.methods.split(',');
    const lv = cpd => Math.log2(40 / cpd);
    const W = 420, H = 270, L = 40, R = 106, T = 10, B = 38;
    const ECC = [0, 8, 16, 24], xi = e => L + ECC.indexOf(e) / 3 * (W - L - R);
    const YMAX = 5, y = v => T + (1 - v / YMAX) * (H - T - B);
    const svg = s('svg', { class: 'chart', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': root.dataset.title });
    const grid = s('g', { class: 'grid' });
    for (let v = 0; v <= YMAX; v++) {
        grid.append(s('line', { x1: L, x2: W - R + 8, y1: y(v), y2: y(v) }));
        const t = s('text', { x: L - 6, y: y(v) + 3, 'text-anchor': 'end' }); t.textContent = `L${v}`; svg.append(t);
    }
    svg.prepend(grid);
    ECC.forEach(e => { const t = s('text', { x: xi(e), y: H - B + 16, 'text-anchor': 'middle' }); t.textContent = e ? `${e}°` : 'free'; svg.append(t); });
    const xt = s('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle' }); xt.textContent = 'foveal mask radius'; svg.append(xt);
    const yt = s('text', { x: -(T + H - B) / 2, y: 10, transform: 'rotate(-90)', 'text-anchor': 'middle' }); yt.textContent = 'foveation strength'; svg.append(yt);
    const ends = [];
    keys.forEach((k, si) => {
        const M = METHOD[k], off = (si - (keys.length - 1) / 2) * 7;
        const pts = THR[k].map(([e, c, lo, hi]) => ({ e, c, lo, hi, x: xi(e) + off, y: y(lv(c)), y1: y(lv(hi)), y2: y(lv(lo)) }));
        const g = s('g');
        pts.forEach(p => g.append(s('line', { x1: p.x, x2: p.x, y1: p.y1, y2: p.y2, stroke: M.color, 'stroke-width': 1.2, opacity: 0.55 })));
        g.append(s('path', { d: 'M' + pts.map(p => `${p.x},${p.y}`).join(' L'), fill: 'none', stroke: M.color, 'stroke-width': 2, 'stroke-dasharray': M.dash }));
        pts.forEach(p => {
            const mk = s('path', { d: markerPath(M.marker, 4.5), transform: `translate(${p.x} ${p.y})`, fill: M.color, stroke: '#fff', 'stroke-width': 1.5 });
            g.append(mk);
        });
        svg.append(g);
        ends.push({ k, y: pts[3].y, color: M.color });
    });
    // direct labels at the line ends, nudged apart
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    ends.forEach(e => { const t = s('text', { x: W - R + 14, y: e.y + 3, class: 'lbl' }); t.textContent = METHOD[e.k].short || METHOD[e.k].label; svg.append(t); });
    const legend = h('div', { class: 'thr-legend' });
    keys.forEach(k => {
        const M = METHOD[k], sw = s('svg', { viewBox: '0 0 26 12' });
        sw.append(s('line', { x1: 1, x2: 25, y1: 6, y2: 6, stroke: M.color, 'stroke-width': 2, 'stroke-dasharray': M.dash }),
            s('path', { d: markerPath(M.marker, 4), transform: 'translate(13 6)', fill: M.color, stroke: '#fff', 'stroke-width': 1 }));
        legend.append(h('span', {}, [sw, M.label]));
    });
    root.append(legend, svg);
}

/* ------------------------------------------------------------------ 4c: statistic strips */
// render_strips.py (strip.json): one region from the gaze into the far periphery; in every tile the line where that
// level fades out: measured inside (around the gaze), extrapolated outside.
const STRIP = fetch(BASE + 'strip.json').then(r => r.json());
function initStrip(root) {
    STRIP.then(J => {
        $$('.frame', root).forEach((f, i) => {
            f.append(gazeEl(J.gaze[0], J.gaze[1]));
            if (i === 0) return;
            const k = +f.dataset.level, x = J.cross[k] * 100, y = J.gaze[0] * 100;
            // Extrapolated: right of the line; where there is no room (L3), in the bottom right corner, the only part
            // of the region outside its line. Measured: left of the line, where the measured part is wide enough.
            f.append(x < 62 ? h('span', { class: 'lab', style: `left:${x + 2}%; top:${y}%` }, 'Extrapolated')
                : h('span', { class: 'lab corner' }, 'Extrapolated'));
            if (x - J.gaze[1] * 100 > 30) f.append(h('span', { class: 'lab left', style: `right:${100 - x + 2}%; top:${y}%` }, 'Measured'));
        });
    });
}
// intensity: the band strength under the strip, mirrored (coarse left, fine right): L6 .. L4 under the region,
// L3 .. L0 under their tiles; measured (dots), the fitted line, extended (rings) with arrows up into the tiles
function stripPlot(root, J) {
    const F = J.fit, W = 900, H = 130, T = 24, B = 112, ymax = 0.07, col = (W + 6) / 5;   // W: the container width, so the labels keep their size
    const x = l => (l >= 4 ? (6 - l + 0.5) * col / 3 : (3 - l + 1.5) * col);
    const y = v => B - (B - T) * v / ymax, f = l => Math.max(F.m * l + F.b, 0);
    const svg = s('svg', { class: 'strip-plot', viewBox: `0 0 ${W} ${H}`, role: 'img',
        'aria-label': 'Band strength per level, over the whole image: measured on L6 to L4, a fitted line, extended to L3 to L0.' });
    const defs = s('defs'), mk = s('marker', { id: 'stripArrow', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto' });
    mk.append(s('path', { d: 'M0,0 L10,5 L0,10 z', fill: 'var(--t-int)' })); defs.append(mk); svg.append(defs);
    svg.append(s('line', { x1: 0, x2: W, y1: B, y2: B, class: 'grid' }));
    const t = (xx, yy, txt, a) => { const e = s('text', { x: xx, y: yy, 'text-anchor': a || 'middle' }); e.textContent = txt; svg.append(e); };
    [6, 5, 4].forEach(l => t(x(l), H - 2, `L${l}`));
    t(4, T - 8, 'band strength', 'start');
    svg.append(s('line', { x1: x(6), y1: y(F.m * 6 + F.b), x2: x(4), y2: y(F.m * 4 + F.b), class: 'fit' }));
    svg.append(s('line', { x1: x(4), y1: y(f(4)), x2: x(0), y2: y(f(0)), class: 'ext-line' }));
    F.levels.forEach((l, i) => svg.append(s('circle', { cx: x(l), cy: y(F.std[i]), r: 4, class: 'pt-dot' })));
    for (let l = 0; l < 4; l++) {
        svg.append(s('path', { d: `M${x(l)},${y(f(l)) - 7} L${x(l)},${2}`, class: 'arrow', 'marker-end': 'url(#stripArrow)' }));
        svg.append(s('circle', { cx: x(l), cy: y(f(l)), r: 4, class: 'pt-x' }));
    }
    root.after(svg);
}

/* ------------------------------------------------------------------ 5: synthesis */
function initSynth(root) {
    $$('img.masked', root).forEach(im => maskUrl(im, `${BASE}missing${im.dataset.level}.png`));
    $$('.frame.gz', root).forEach(f => f.append(gazeEl(FIT.gaze[0], FIT.gaze[1])));
}

/* ------------------------------------------------------------------ */
initNav();
$$('.teaser').forEach(initTeaser);
$$('.pyr').forEach(initPyramid);
$$('.stats-fig').forEach(initStats);
$$('.phase1d').forEach(initPhase1D);
$$('.kernel').forEach(initKernel);
$$('.strip').forEach(initStrip);
$$('.synth').forEach(initSynth);
$$('.thr-plot').forEach(initStudyPlot);
