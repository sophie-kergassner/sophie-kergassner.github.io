"""Assets for 'Three statistics describe the missing signal' and the cross-section figure.

A crop of the face is blurred uniformly (pyramid level 3). The missing signal is original - foveated (luma).
Its statistics (intensity, orientation, phase) are measured on the original, as in the 'Measured' mode of the
real-time demo, and the signal is rebuilt from them, blended with a fixed random field: keep_* in {0, 1/6, .., 1}.

usage: python render_stats.py <package python dir> <images dir> <out dir>
"""
import sys, os, json, itertools, tempfile
import numpy as np
import torch
from PIL import Image as PILImage

PKG, IMGDIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, PKG)
import phase_aligned_metamers.imagestats_utils as isu
from phase_aligned_metamers.view_config import ViewConfig
from phase_aligned_metamers.image import Image
from phase_aligned_metamers.worm import Worm
from phase_aligned_metamers.noise_generator import NoiseGenerator

SUB = os.path.join(OUT, 'stats')
os.makedirs(SUB, exist_ok=True)
CROP = (150, 662, 450, 962)        # (y0, y1, x0, x1) in face.jpg: eye, brow, freckles, fingers
LEVEL = 3                          # uniform foveation level: L0..L2 are missing
KEEPS = [i / 6 for i in range(7)]   # 7 steps per slider: 343 combinations

src = PILImage.open(os.path.join(IMGDIR, 'face.jpg')).convert('RGB')
y0, y1, x0, x1 = CROP
tmp = os.path.join(tempfile.gettempdir(), 'pam_stats_crop.png')
src.crop((x0, y0, x1, y1)).save(tmp)
S = y1 - y0

view = ViewConfig(device='cpu', screen_width_cm=120, screen_width_px=3840, img_size=[1, 1, S, S],
                  viewing_distance=100, uniform_level=LEVEL)
img = Image(device='cpu', path=tmp, kernels=view.kernel_map)
noise_gen = NoiseGenerator(size=view.img_size, impulse_offsets=[(r, c) for r in range(8) for c in range(8)])

m = Worm(device='cpu', img=img.ycbcr, pyr_level_map=view.pyr_level_map, MAX_DEPTH=6, align_phase_convention=True)
m.y = m.compute_R(m.y); m.y = m.compute_theta(m.y); m.y = m.compute_steered_G_H(m.y)
m.y = m.compute_phase(m.y); m.y = m.compute_intensity_modulators(m.y)
# 'If we had all the information': the strength of each missing band is its true std (measured on the original),
# not the line fit of the method (on a crop this small, the fit even drops to 0 at L0, L1)
for i in range(m.cutoff):
    mod = m.y[i]['laplace'].std().item()
    m.y[i]['intensity_modulator'] = mod
    m.y[i]['intensity'] = m.y[i]['G-H-complex'].abs() * mod
m.y = m.add_repaired_layer_proxies(m.y)          # no repair: the measured statistics ('ground truth')
print('cutoff', m.cutoff)

gt = (img.ycbcr[:, 0:1] - img.fov[:, 0:1])[0, 0].numpy()   # the missing signal
SCALE = float(3 * gt.std())                                  # display: value = 0.5 + signal / (2 SCALE)


SHOW = 384                         # saved size (shown at ~300 px)


def grey(a):
    im = PILImage.fromarray((np.clip(0.5 + a / (2 * SCALE), 0, 1) * 255 + 0.5).astype(np.uint8), 'L')
    return im.resize((SHOW, SHOW), PILImage.LANCZOS)


def rgb(t):
    a = t[0].detach().numpy().transpose(1, 2, 0).clip(0, 1)
    return PILImage.fromarray((a * 255 + 0.5).astype(np.uint8)).resize((SHOW, SHOW), PILImage.LANCZOS)


rgb(img.rgb).save(os.path.join(SUB, 'full.webp'), quality=90)
rgb(isu.compose_rgb(img.fov)).save(os.path.join(SUB, 'fov.webp'), quality=90)
grey(gt).save(os.path.join(SUB, 'missing.webp'), quality=90)

corr = {}
for ki, kd, kp in itertools.product(KEEPS, KEEPS, KEEPS):
    m.y = noise_gen.generate_noise(m.y, m.cutoff, keep_intensity=ki, keep_dir=kd, keep_phase=kp, seed=7)
    n = noise_gen.get_noise_enhancement(m.a, m.cutoff)[0, 0].numpy()
    key = f"{round(ki * 6)}{round(kd * 6)}{round(kp * 6)}"
    grey(n).save(os.path.join(SUB, f'r{key}.webp'), quality=80)
    corr[key] = float(np.corrcoef(n.ravel(), gt.ravel())[0, 1])
    print(key, round(corr[key], 3), flush=True)

json.dump({'scale': SCALE, 'level': LEVEL, 'crop': CROP, 'corr': corr}, open(os.path.join(SUB, 'stats.json'), 'w'), indent=0)
