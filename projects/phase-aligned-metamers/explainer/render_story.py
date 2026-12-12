"""Assets for the story page that render_explainer.py does not make:
  - fovS.webp: the foveated crop at increasing foveation strength (level map scaled by s), for the strength slider
  - levelmap.png: pyramid level per pixel (grey = level / 4), from which the page computes the missing masks
  - int1/dir1/phase1 maps in the project colour maps of the real-time demo (warm, cyclic)
  - point.json: measured and extrapolated statistics at one peripheral pixel, per pyramid level

usage: python render_story.py <package python dir> <images dir> <out dir>
"""
import sys, os, json
import numpy as np
import torch
from PIL import Image as PILImage

PKG, IMGDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PKG)
import phase_aligned_metamers.imagestats_utils as isu
from phase_aligned_metamers.view_config import ViewConfig
from phase_aligned_metamers.image import Image
from phase_aligned_metamers.worm import Worm

# Fix 2 (orientation smoothing) is in the package now (Worm(orientation_smoothing=True), the default).
GAZE = (400, 700)
CROP = (0, 1024, 256, 1536)        # as render_explainer.py
STRENGTHS = [i / 6 for i in range(13)]     # 0 .. 2: up to twice the eccentricity-dependent levels
SHOW_W = 960                       # saved width of the crop images (shown at <= 480 css px)


def crop(t, level=0):
    y0, y1, x0, x1 = (v >> level for v in CROP)
    a = t.detach().cpu().float()
    while a.dim() > 3: a = a[0]
    return a[..., y0:y1, x0:x1]


def save_rgb(t, name, q=84):
    a = crop(t).numpy().transpose(1, 2, 0).clip(0, 1)
    im = PILImage.fromarray((a * 255 + 0.5).astype(np.uint8))
    im.resize((SHOW_W, im.height * SHOW_W // im.width), PILImage.LANCZOS).save(os.path.join(OUT, name), quality=q, method=6)
    print('wrote', name)


# project colour maps (realtime/main.js: warm, cyclic), linear interpolation in sRGB
WARM = np.array([[0.114, 0.071, 0.086], [0.431, 0.027, 0.173], [0.749, 0.047, 0.298], [0.867, 0.541, 0.471], [0.945, 0.937, 0.890]])
CYC = np.array([[0.945, 0.937, 0.890], [0.749, 0.047, 0.298], [0.169, 0.102, 0.133], [0.357, 0.439, 0.533]])


def warm(t):
    x = np.clip(t, 0, 1) * 4
    i = np.minimum(np.floor(x).astype(int), 3)
    f = (x - i)[..., None]
    return WARM[i] + (WARM[i + 1] - WARM[i]) * f


def cyclic(t):
    x = (t - np.floor(t)) * 4
    i = np.minimum(np.floor(x).astype(int), 3)
    f = (x - i)[..., None]
    return CYC[i] + (CYC[(i + 1) % 4] - CYC[i]) * f


def save_map(rgb, name):
    PILImage.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, name), quality=86, method=6)
    print('wrote', name)


view = ViewConfig(device='cpu', screen_width_cm=120, screen_width_px=3840, img_size=[1, 1, 1024, 2048], viewing_distance=100)
view.update(gaze_pos_px=GAZE)
full_level = view.pyr_level_map.clone()

# ---------- foveation strength series
img = None
for i, sgt in enumerate(STRENGTHS):
    lv = (full_level * sgt).clamp(max=7)
    kernels = isu.pyramid_level_to_sigma(lv)
    if img is None:
        img = Image(device='cpu', path=os.path.join(IMGDIR, 'face.jpg'), kernels=kernels)
    else:
        img.update_foveation(kernels)
    save_rgb(isu.compose_rgb(img.fov), f'fov{i}.webp')
lv = crop(full_level)[0].numpy()
PILImage.fromarray((np.clip(lv / 4, 0, 1) * 255 + 0.5).astype(np.uint8), 'L').resize((320, 256), PILImage.BILINEAR).save(os.path.join(OUT, 'levelmap.png'))
print('wrote levelmap.png')

# ---------- pipeline at full strength
img.update_foveation(view.kernel_map)
m = Worm(device='cpu', img=img.ycbcr, pyr_level_map=view.pyr_level_map, MAX_DEPTH=5, align_phase_convention=True)
m.y = m.compute_R(m.y); m.y = m.compute_theta(m.y); m.y = m.compute_steered_G_H(m.y)
m.y = m.compute_phase(m.y); m.y = m.compute_intensity_modulators(m.y)
m.y = m.add_repaired_layer_proxies(m.y)
measured = [{k: m.y[i][k].clone() for k in ('intensity', 'dir', 'phase')} for i in range(m.depth)]
m.y = m.repair_intensity(m.y); m.y = m.repair_orientation(m.y); m.y = m.repair_phase(m.y)

# statistic maps of L1 in the project colour maps
imax = float(np.percentile(crop(m.y[1]['intensity_rep'], 1).numpy(), 99))
for kind, src, sfx in (('meas', measured[1], ''), ('rep', m.y[1], '_rep')):
    save_map(warm(crop(src['intensity' + sfx], 1)[0].numpy() / imax), f'int1_{kind}.webp')
    save_map(cyclic(crop(src['dir' + sfx], 1)[0].numpy() / np.pi + 0.5), f'dir1_{kind}.webp')       # -pi/2..pi/2
    save_map(cyclic(crop(src['phase' + sfx], 1)[0].numpy() / (2 * np.pi) + 0.5), f'phase1_{kind}.webp')

# ---------- one peripheral pixel: where L0..L2 are blurred away and L3 still exists
L = view.pyr_level_map[0, 0]
y0, y1, x0, x1 = CROP
cand = (L >= 2.75) & (L <= 3.0)
cand[:y0 + 64] = False; cand[y1 - 64:] = False; cand[:, :x0 + 64] = False; cand[:, x1 - 64:] = False
score = torch.zeros_like(L)
for k in (2, 3):   # strong structure on the levels the extrapolation starts from
    up = torch.nn.functional.interpolate(m.y[k]['G-H-complex'].abs().float(), size=L.shape, mode='nearest')[0, 0]
    score += up / up.max()
score[~cand] = -1
r, c = divmod(int(score.argmax()), L.shape[1])
print('point', r, c, 'level', float(L[r, c]))

levels = []
for k in range(m.cutoff + 1):
    rk, ck = r >> k, c >> k
    g = lambda t: float(t[0, 0, rk, ck])
    meas = measured[k] if k < len(measured) else {'intensity': m.y[k]['intensity'], 'dir': m.y[k]['dir'], 'phase': m.y[k]['phase']}
    levels.append({
        'level': k,
        'kept': float(1 - np.clip(float(L[r, c]) - k, 0, 1)),        # 1 = this level exists at the pixel
        'meas': [g(meas['intensity']), g(meas['dir']), g(meas['phase'])],
        'rep': [g(m.y[k]['intensity_rep']), g(m.y[k]['dir_rep']), g(m.y[k]['phase_rep'])],
    })
# ---------- phase chain: what the phase means (line or edge), level by level, in a region where L2 and L3 exist
# and L1, L0 are extrapolated from them. Colours as structure() of the real-time demo: line slate, edge crimson,
# fading to white where the band has little energy.
cand = (L >= 1.8) & (L <= 2.0)
R2 = 160
cand[:y0 + R2] = False; cand[y1 - R2:] = False; cand[:, :x0 + R2] = False; cand[:, x1 - R2:] = False
sc = torch.zeros_like(L)
for k in (2, 3):
    up = torch.nn.functional.interpolate(m.y[k]['G-H-complex'].abs().float(), size=L.shape, mode='nearest')[0, 0]
    sc += up / up.max()
sc = torch.nn.functional.avg_pool2d(sc[None, None], 31, 1, 15)[0, 0]
sc[~cand] = -1
rc, cc = divmod(int(sc.argmax()), L.shape[1])
print('chain centre', rc, cc, 'level', float(L[rc, cc]))
SLATE, CRIM = np.array([0.357, 0.439, 0.533]), np.array([0.749, 0.047, 0.298])
chain = []
# intensity and orientation of the same region, per level (one intensity scale for all levels)
win = lambda k: (slice((rc - R2) >> k, (rc + R2) >> k), slice((cc - R2) >> k, (cc + R2) >> k))
imax = max(np.percentile(m.y[k]['intensity_rep'][0, 0][win(k)].numpy(), 99) for k in range(4))
for k in range(4):
    it = m.y[k]['intensity_rep'][0, 0][win(k)].numpy()
    dr = m.y[k]['dir_rep'][0, 0][win(k)].numpy()
    for name, rgb in ((f'intchain{k}.webp', warm(it / imax)), (f'dirchain{k}.webp', cyclic(dr / np.pi + 0.5))):
        im = PILImage.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((320, 320), PILImage.BICUBIC)
        im.save(os.path.join(OUT, name), quality=88)
# Phase semantics (Line / Edge), as semantics.wgsl of the real-time demo: for a measured level l,
#   sem_l = angle(c_up^2 / |c_up| * conj(e^{i phase_l})) = 2 phase_{l+1} - phase_l,
# c_up = the complex response of level l+1 (|G + iH| e^{i phase}), bicubically upsampled, each tap brought into the
# orientation convention of level l (align_sign). At a line or edge the phase is the same at all scales, so sem is
# that phase (0, pi: line; +-pi/2: edge). An extrapolated level has the semantics of the level above it, only
# upsampled (repair_level.wgsl): the map stays the same down the extrapolated levels.
def cubic_w(t, a=-0.75):
    t = np.abs(t)
    return np.where(t <= 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1, np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0))


def semantics(l):
    ph_f, dir_f = measured[l]['phase'][0, 0].numpy(), measured[l]['dir'][0, 0].numpy()
    mag_c = m.y[l + 1]['G-H-complex'].abs()[0, 0].numpy()
    ph_c, dir_c = measured[l + 1]['phase'][0, 0].numpy(), measured[l + 1]['dir'][0, 0].numpy()
    H, W = ph_f.shape
    hc, wc = ph_c.shape
    py, px = np.meshgrid(np.arange(H) / 2.0, np.arange(W) / 2.0, indexing='ij')   # level l+1 pixel j sits at 2j
    by, bx = np.floor(py).astype(int), np.floor(px).astype(int)
    c_up = np.zeros((H, W), complex)
    for dj in range(-1, 3):
        wy = cubic_w(py - (by + dj))
        qy = np.clip(by + dj, 0, hc - 1)
        for di in range(-1, 3):
            wx = cubic_w(px - (bx + di))
            qx = np.clip(bx + di, 0, wc - 1)
            sg = np.where(np.cos(dir_c[qy, qx] - dir_f) < 0, -1.0, 1.0)              # align_sign
            c_up += wy * wx * mag_c[qy, qx] * np.exp(1j * sg * ph_c[qy, qx])
    c_hat = c_up ** 2 / (np.abs(c_up) + 1e-6)
    return np.angle(c_hat * np.exp(-1j * ph_f))


# chain region: L3, L2 measured (their semantics computed), L1, L0 extrapolated (the semantics of L2, upsampled)
cos2 = {}
for k in (3, 2):
    cos2[k] = np.cos(2 * semantics(k))[win(k)]
for k in (1, 0):
    cos2[k] = np.asarray(PILImage.fromarray(cos2[k + 1].astype(np.float32), 'F').resize(
        (cos2[k + 1].shape[1] * 2, cos2[k + 1].shape[0] * 2), PILImage.BICUBIC)).clip(-1, 1)
for k in range(4):
    en = m.y[k]['intensity_rep'][0, 0][win(k)].numpy()
    en = np.clip(en / (np.percentile(en, 95) + 1e-9), 0, 1)[..., None]
    edge = ((1 - cos2[k]) / 2)[..., None]                                          # sin^2(sem): 0 line, 1 edge
    rgb = 1 + (SLATE + (CRIM - SLATE) * edge - 1) * en
    im = PILImage.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((320, 320), PILImage.BICUBIC)
    im.save(os.path.join(OUT, f'chain{k}.webp'), quality=88)
    chain.append(float(1 - np.clip(float(L[rc, cc]) - k, 0, 1)))
img_rgb = img.rgb[0, :, rc - R2:rc + R2, cc - R2:cc + R2].numpy().transpose(1, 2, 0)
PILImage.fromarray((img_rgb.clip(0, 1) * 255 + 0.5).astype(np.uint8)).resize((320, 320), PILImage.LANCZOS).save(os.path.join(OUT, 'chain_img.webp'), quality=88)
json.dump({'centre': [rc, cc], 'pos': [(rc - y0) / (y1 - y0), (cc - x0) / (x1 - x0)], 'half': R2, 'level': float(L[rc, cc]), 'kept': chain},
          open(os.path.join(OUT, 'chain.json'), 'w'), indent=1)

json.dump({'pixel': [r, c], 'pos': [(r - y0) / (y1 - y0), (c - x0) / (x1 - x0)], 'level': float(L[r, c]),
           'cutoff': int(m.cutoff), 'levels': levels}, open(os.path.join(OUT, 'point.json'), 'w'), indent=1)
print(json.dumps(levels, indent=0)[:1500])


# ---------- intensity, for the explanation: the image foveated uniformly to level 2, so L0, L1 are missing and
# L2 .. L6 exist. Tiles: the region at every level, as local band strength on one colour scale (the shape of
# intensity_rep times the band strength of the level: measured on L2 .. L6, from the line fit on L0, L1).
vu = ViewConfig(device='cpu', screen_width_cm=120, screen_width_px=3840, img_size=[1, 1, 1024, 2048],
                viewing_distance=100, uniform_level=2)
iu = Image(device='cpu', path=os.path.join(IMGDIR, 'face.jpg'), kernels=vu.kernel_map)
mu = Worm(device='cpu', img=iu.ycbcr, pyr_level_map=vu.pyr_level_map, MAX_DEPTH=5, align_phase_convention=True)
# measure on every level that has a Laplacian band (the package stops one level above the cutoff), for the tiles L4 .. L6
mu.analysis_pyr_overhead = sum('laplace' in lv for lv in mu.y) - mu.depth
mu.y = mu.compute_R(mu.y); mu.y = mu.compute_theta(mu.y); mu.y = mu.compute_steered_G_H(mu.y)
mu.y = mu.compute_phase(mu.y); mu.y = mu.compute_intensity_modulators(mu.y)
mu.y = mu.add_repaired_layer_proxies(mu.y)
mu.y = mu.repair_intensity(mu.y)
NL = min(7, sum('intensity' in lv for lv in mu.y))
print('levels with statistics', NL)
tiles = []
for k in range(NL):
    it = mu.y[k]['intensity_rep' if 'intensity_rep' in mu.y[k] else 'intensity'][0, 0]   # _rep: only up to the cutoff
    shape = it / it.mean()
    tiles.append((shape * mu.y[k]['intensity_modulator'])[win(k)].numpy())
vmax = max(np.percentile(t, 99) for t in tiles)
for k, t in enumerate(tiles):
    im = PILImage.fromarray((np.clip(warm(t / vmax), 0, 1) * 255 + 0.5).astype(np.uint8)).resize((240, 240), PILImage.BICUBIC)
    im.save(os.path.join(OUT, f'intlv{k}.webp'), quality=88)
fu = mu.fit
json.dump({'cutoff': int(mu.cutoff), 'levels': [float(v) for v in fu['levels']], 'std': [float(v) for v in fu['std']],
           'm': float(fu['m']), 'b': float(fu['b']),
           'modulator': [float(mu.y[k]['intensity_modulator']) for k in range(NL)]},
          open(os.path.join(OUT, 'intlv.json'), 'w'), indent=1)
print('intensity ladder: cutoff', mu.cutoff, 'fit levels', list(fu['levels']), 'std', [round(float(v), 4) for v in fu['std']])
