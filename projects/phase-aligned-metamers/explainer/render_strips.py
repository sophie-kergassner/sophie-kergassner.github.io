"""Strips for 'We rebuild the statistics': intensity, orientation and phase semantics (line / edge) of L3 .. L0 in one
region that reaches from the gaze point far into the periphery, so that every level is measured near the gaze and
extrapolated further out. The line in each tile is where that level fades out (level map = k + 0.5).

Uses the package's defaults, including fix 2 (orientation smoothing).
usage: python render_strips.py <package python dir> <images dir> <out dir>
"""
import sys, os, json
import numpy as np
import torch
from PIL import Image as PILImage, ImageFilter

PKG, IMGDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PKG)
import phase_aligned_metamers.imagestats_utils as isu
from phase_aligned_metamers.view_config import ViewConfig
from phase_aligned_metamers.image import Image
from phase_aligned_metamers.worm import Worm

GAZE = (400, 700)
REG = (0, 1024, 512, 2048)          # (y0, y1, x0, x1): 3:2, from the gaze into the far periphery
TW, TH = 480, 320                   # tile size

view = ViewConfig(device='cpu', screen_width_cm=120, screen_width_px=3840, img_size=[1, 1, 1024, 2048], viewing_distance=100)
view.update(gaze_pos_px=GAZE)
img = Image(device='cpu', path=os.path.join(IMGDIR, 'face.jpg'), kernels=view.kernel_map)
m = Worm(device='cpu', img=img.ycbcr, pyr_level_map=view.pyr_level_map, MAX_DEPTH=5)
m.y = m.compute_R(m.y); m.y = m.compute_theta(m.y); m.y = m.compute_steered_G_H(m.y)
m.y = m.compute_phase(m.y); m.y = m.compute_intensity_modulators(m.y)
m.y = m.add_repaired_layer_proxies(m.y)
m.y = m.repair_intensity(m.y); m.y = m.repair_orientation(m.y); m.y = m.repair_phase(m.y)
print('cutoff', m.cutoff, 'orientation smoothing', getattr(m, 'orientation_smoothing', None))

y0, y1, x0, x1 = REG
win = lambda k: (slice(y0 >> k, y1 >> k), slice(x0 >> k, x1 >> k))
L = view.pyr_level_map[0, 0].numpy()[y0:y1, x0:x1]

WARM = np.array([[0.114, 0.071, 0.086], [0.431, 0.027, 0.173], [0.749, 0.047, 0.298], [0.867, 0.541, 0.471], [0.945, 0.937, 0.890]])
CYC = np.array([[0.945, 0.937, 0.890], [0.749, 0.047, 0.298], [0.169, 0.102, 0.133], [0.357, 0.439, 0.533]])
SLATE, CRIM = np.array([0.357, 0.439, 0.533]), np.array([0.749, 0.047, 0.298])


def warm(t):
    x = np.clip(t, 0, 1) * 4; i = np.minimum(np.floor(x).astype(int), 3); f = (x - i)[..., None]
    return WARM[i] + (WARM[i + 1] - WARM[i]) * f


def cyclic(t):
    x = (t - np.floor(t)) * 4; i = np.minimum(np.floor(x).astype(int), 3); f = (x - i)[..., None]
    return CYC[i] + (CYC[(i + 1) % 4] - CYC[i]) * f


# the line where level k fades out: level map = k + 0.5, at tile resolution, beige with a dark halo
Lt = np.asarray(PILImage.fromarray(L.astype(np.float32), 'F').resize((TW, TH), PILImage.BILINEAR))
def contour(k):
    inside = (Lt < k + 0.5).astype(np.uint8) * 255
    im = PILImage.fromarray(inside, 'L')
    edge = np.asarray(im.filter(ImageFilter.MaxFilter(3))).astype(int) - np.asarray(im.filter(ImageFilter.MinFilter(3))).astype(int)
    line = edge > 0
    halo = np.asarray(PILImage.fromarray((line * 255).astype(np.uint8), 'L').filter(ImageFilter.MaxFilter(5))) > 0
    return line, halo


def save(rgb, name, k=None):
    im = PILImage.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).resize((TW, TH), PILImage.BICUBIC)
    a = np.asarray(im).astype(float) / 255
    if k is not None:
        line, halo = contour(k)
        a = np.where(halo[..., None], a * 0.55, a)
        a = np.where(line[..., None], np.array([0.945, 0.937, 0.890]), a)
    PILImage.fromarray((a * 255 + 0.5).astype(np.uint8)).save(os.path.join(OUT, name), quality=86)
    print('wrote', name)


# the region of the foveated image
fov = isu.compose_rgb(img.fov)[0].numpy().transpose(1, 2, 0)[y0:y1, x0:x1]
save(fov, 'strip_img.webp')

# intensity and orientation as repaired: measured inside the line, extrapolated outside
imax = max(np.percentile(m.y[k]['intensity_rep'][0, 0][win(k)].numpy(), 99) for k in range(4))
for k in range(4):
    save(warm(m.y[k]['intensity_rep'][0, 0][win(k)].numpy() / imax), f'strip_int{k}.webp', k)
    save(cyclic(m.y[k]['dir_rep'][0, 0][win(k)].numpy() / np.pi + 0.5), f'strip_dir{k}.webp', k)


# phase semantics, as semantics.wgsl with the repaired phases: sem_l = angle(c_up^2 / |c_up| * conj(e^{i phase_l})),
# c_up = the complex response of level l+1, bicubically upsampled, each tap in the orientation convention of level l.
# Where level l is extrapolated, this is the semantics of level l+1, upsampled.
def cubic_w(t, a=-0.75):
    t = np.abs(t)
    return np.where(t <= 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1, np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0))


def semantics(l):
    ph_f, dir_f = m.y[l]['phase_rep'][0, 0].numpy(), m.y[l]['dir_rep'][0, 0].numpy()
    mag_c = m.y[l + 1]['G-H-complex'].abs()[0, 0].numpy()
    ph_c, dir_c = m.y[l + 1]['phase_rep'][0, 0].numpy(), m.y[l + 1]['dir_rep'][0, 0].numpy()
    H, W = ph_f.shape
    hc, wc = ph_c.shape
    py, px = np.meshgrid(np.arange(H) / 2.0, np.arange(W) / 2.0, indexing='ij')
    by, bx = np.floor(py).astype(int), np.floor(px).astype(int)
    c_up = np.zeros((H, W), complex)
    for dj in range(-1, 3):
        wy = cubic_w(py - (by + dj)); qy = np.clip(by + dj, 0, hc - 1)
        for di in range(-1, 3):
            wx = cubic_w(px - (bx + di)); qx = np.clip(bx + di, 0, wc - 1)
            sg = np.where(np.cos(dir_c[qy, qx] - dir_f) < 0, -1.0, 1.0)
            c_up += wy * wx * mag_c[qy, qx] * np.exp(1j * sg * ph_c[qy, qx])
    return np.angle(c_up ** 2 / (np.abs(c_up) + 1e-6) * np.exp(-1j * ph_f))


for k in range(4):
    sem = semantics(k)[win(k)]
    en = m.y[k]['intensity_rep'][0, 0][win(k)].numpy()
    en = np.clip(en / (np.percentile(en, 95) + 1e-9), 0, 1)[..., None]
    edge = (np.sin(sem) ** 2)[..., None]                                   # 0 line, 1 edge
    save(1 + (SLATE + (CRIM - SLATE) * edge - 1) * en, f'strip_sem{k}.webp', k)

# where each level's line crosses the gaze row (fraction of the region width): the labels sit on either side of it
row = L[GAZE[0] - y0]
cross = [float(np.argmax(row >= k + 0.5) / (x1 - x0)) if (row >= k + 0.5).any() else None for k in range(4)]
fit = m.fit
json.dump({'gaze': [(GAZE[0] - y0) / (y1 - y0), (GAZE[1] - x0) / (x1 - x0)], 'region': REG, 'cross': cross,
           'fit': {'levels': [float(v) for v in fit['levels']], 'std': [float(v) for v in fit['std']], 'm': float(fit['m']), 'b': float(fit['b'])},
           'cutoff': int(m.cutoff)}, open(os.path.join(OUT, 'strip.json'), 'w'), indent=1)
print('fit', fit['levels'], fit['std'])
