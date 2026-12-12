"""Renders the stage images of the 'How it works' explainer from the reference Python package.

usage: python render_explainer.py <package python dir> <images dir> <out dir> [--preview]
"""
import sys, os, json
import numpy as np
import torch
from PIL import Image as PILImage
import matplotlib
matplotlib.use('Agg')
from matplotlib import cm

PKG, IMGDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PKG)
import phase_aligned_metamers.imagestats_utils as isu
from phase_aligned_metamers.view_config import ViewConfig
from phase_aligned_metamers.image import Image
from phase_aligned_metamers.worm import Worm
from phase_aligned_metamers.noise_generator import NoiseGenerator

os.makedirs(OUT, exist_ok=True)
DEVICE = 'cpu'
GAZE = (400, 700)                 # (row, col), as in the notebook
CROP = (0, 1024, 256, 1536)       # (y0, y1, x0, x1) at full resolution: gaze + periphery
torch.manual_seed(0)

view = ViewConfig(device=DEVICE, screen_width_cm=120, screen_width_px=3840,
                  img_size=[1, 1, 1024, 2048], viewing_distance=100)
view.update(gaze_pos_px=GAZE)
img = Image(device=DEVICE, path=os.path.join(IMGDIR, 'face.jpg'), kernels=view.kernel_map)
noise_gen = NoiseGenerator(size=view.img_size, impulse_offsets=[(r, c) for r in range(8) for c in range(8)])


def analyze():
    m = Worm(device=DEVICE, img=img.ycbcr, pyr_level_map=view.pyr_level_map, MAX_DEPTH=5,
             align_phase_convention=True)
    m.y = m.compute_R(m.y); m.y = m.compute_theta(m.y); m.y = m.compute_steered_G_H(m.y)
    m.y = m.compute_phase(m.y); m.y = m.compute_intensity_modulators(m.y)
    m.y = m.add_repaired_layer_proxies(m.y)
    # keep the measured maps before the repair overwrites anything
    measured = [{k: m.y[i][k].clone() for k in ('intensity', 'dir', 'phase')} for i in range(m.depth)]
    m.y = m.repair_intensity(m.y); m.y = m.repair_orientation(m.y); m.y = m.repair_phase(m.y)
    return m, measured


def synth(m, ki=1.0, kd=1.0, kp=1.0):
    m.y = noise_gen.generate_noise(m.y, m.cutoff, keep_intensity=ki, keep_dir=kd, keep_phase=kp, seed=42)
    n = noise_gen.get_noise_enhancement(m.a, m.cutoff)
    return isu.compose_rgb(img.fov, n), n, [b.clone() for b in noise_gen.noises_small]


def crop(t, level=0):
    y0, y1, x0, x1 = (v >> level for v in CROP)
    a = t.detach().cpu().float()
    while a.dim() > 3: a = a[0]
    return a[..., y0:y1, x0:x1]


def to_np(t):  # [C,H,W] -> HxW or HxWx3
    a = t.numpy()
    return a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0)


def save(arr, name, q=86):
    arr = np.clip(arr, 0, 1)
    if arr.ndim == 2: arr = np.stack([arr] * 3, -1)
    mode = 'RGBA' if arr.shape[-1] == 4 else 'RGB'
    im = PILImage.fromarray((arr * 255 + 0.5).astype(np.uint8), mode)
    path = os.path.join(OUT, name)
    if name.endswith('.webp'): im.save(path, quality=q, method=6)
    else: im.save(path, optimize=True)
    print('wrote', name, im.size)


def cmap(a, name, vmin, vmax):
    return cm.get_cmap(name)(np.clip((a - vmin) / (vmax - vmin), 0, 1))[..., :3]


m, measured = analyze()
L = m.cutoff
print('cutoff', L, 'depth', m.depth)

# ---------- images
save(to_np(crop(img.rgb)), 'original.webp')
fov_rgb = isu.compose_rgb(img.fov)
save(to_np(crop(fov_rgb)), 'foveated.webp')

final, noise, bands = synth(m)
# full 2:1 image for the teaser comparison
save(to_np(fov_rgb.detach().cpu()[0]), 'hero_foveated.webp', q=84)
save(to_np(final.detach().cpu()[0]), 'hero_final.webp', q=84)
save(to_np(crop(final)), 'final.webp')
save(to_np(crop(noise)) * 4 + 0.5, 'noise.webp')       # enhancement signal, amplified for display

# ablations: what each statistic contributes (same seed)
ABL = []
for tag, ki, kd, kp in [('intensity', 1, 0, 0), ('orient', 1, 1, 0)]:
    m2, _ = analyze()
    f2, _, _ = synth(m2, ki, kd, kp)
    ABL.append((tag, f2))

ZOOMS = {'a': (560, 960, 1100, 1500), 'b': (40, 440, 1180, 1580)}
for zn, (y0, y1, x0, x1) in ZOOMS.items():
    for name, t in [('original', img.rgb), ('foveated', fov_rgb), ('final', final)] + ABL:
        a = t.detach().cpu()[0, :, y0:y1, x0:x1]
        save(to_np(a), f'zoom{zn}_{name}.webp', q=90)

# pyramid level per pixel (continuous), as a colour map; masks per level as alpha
lv = crop(view.pyr_level_map)[0].numpy()
save(cmap(lv, 'viridis', 0, 4), 'levelmap.webp')
for i in range(L):   # 'missing' masks: alpha = 1 where level i is blurred away (half resolution, smooth anyway)
    mk = crop(m.a[i]['mask_FR'])[0].numpy()[::2, ::2]
    save(np.stack([np.zeros_like(mk)] * 3 + [1 - mk], -1), f'missing{i}.png')

# Laplacian bands of the original luma, levels 0..L (each at its own size)
for i in range(L + 1):
    b = crop(m.y[i]['laplace'], i)[0].numpy()
    s = np.percentile(np.abs(b), 99.5) + 1e-6
    save(b / (2 * s) + 0.5, f'band{i}.webp')

# statistics of level 1 (measured, repaired) and the noise bands
fit_stats = {}
for i in range(L):
    nb = crop(bands[i], i)[0].numpy()
    s = np.percentile(np.abs(nb), 99.5) + 1e-6
    save(nb / (2 * s) + 0.5, f'noise{i}.webp')
    if i != 1: continue           # the statistics are shown for level 1 only
    meas = measured[i]; rep = m.y[i]
    imax = float(np.percentile(crop(rep['intensity_rep'], i).numpy(), 99))
    for kind, src, sfx in (('meas', meas, ''), ('rep', rep, '_rep')):
        save(cmap(crop(src['intensity' + sfx], i)[0].numpy(), 'inferno', 0, imax), f'int{i}_{kind}.webp')
        save(cmap(crop(src['dir' + sfx], i)[0].numpy(), 'twilight', -np.pi / 2, np.pi / 2), f'dir{i}_{kind}.webp')
        save(cmap(crop(src['phase' + sfx], i)[0].numpy(), 'twilight', -np.pi, np.pi), f'phase{i}_{kind}.webp')

gt_std = [float(m.y[i]['laplace'].std()) for i in range(len(m.y)) if 'laplace' in m.y[i]]
fit = m.fit
json.dump({'levels': [float(v) for v in fit['levels']], 'std': [float(v) for v in fit['std']],
           'gt_std': gt_std, 'm': float(fit['m']), 'b': float(fit['b']), 'cutoff': int(L),
           'gaze': [(GAZE[0] - CROP[0]) / (CROP[1] - CROP[0]), (GAZE[1] - CROP[2]) / (CROP[3] - CROP[2])]},
          open(os.path.join(OUT, 'fit.json'), 'w'), indent=1)
print('fit', fit['levels'], fit['std'], fit['m'], fit['b'])
