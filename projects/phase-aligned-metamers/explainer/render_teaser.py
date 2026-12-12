"""Teaser loop: the gaze moves over the face; per frame, foveated (top half) and ours (bottom half), stacked.

usage: python render_teaser.py <package python dir> <images dir> <frames dir> <n_frames> [first] [last]
Writes frames/fNNNN.png (W x 2H) and frames/gaze.json (gaze per frame as fractions of the image).
"""
import sys, os, json, math, time
import numpy as np
import torch
from PIL import Image as PILImage

PKG, IMGDIR, OUT, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
FIRST = int(sys.argv[5]) if len(sys.argv) > 5 else 0
LAST = int(sys.argv[6]) if len(sys.argv) > 6 else N
sys.path.insert(0, PKG)
import phase_aligned_metamers.imagestats_utils as isu
from phase_aligned_metamers.view_config import ViewConfig
from phase_aligned_metamers.image import Image
from phase_aligned_metamers.worm import Worm
from phase_aligned_metamers.noise_generator import NoiseGenerator

os.makedirs(OUT, exist_ok=True)
H, W = 1024, 2048
OW, OH = 1280, 640                 # output size of each half


def gaze(i):
    """closed, smooth path: a figure eight over both eyes and the mouth (row, col)"""
    t = 2 * math.pi * i / N
    return (560 - 170 * math.cos(2 * t), 1024 + 330 * math.sin(t))


view = ViewConfig(device='cpu', screen_width_cm=120, screen_width_px=3840, img_size=[1, 1, H, W], viewing_distance=100)
noise_gen = NoiseGenerator(size=view.img_size, impulse_offsets=[(r, c) for r in range(8) for c in range(8)])
img = None
json.dump([[gaze(i)[0] / H, gaze(i)[1] / W] for i in range(N)], open(os.path.join(OUT, 'gaze.json'), 'w'))

for i in range(FIRST, LAST):
    t0 = time.time()
    view.update(gaze_pos_px=gaze(i))
    if img is None:
        img = Image(device='cpu', path=os.path.join(IMGDIR, 'face.jpg'), kernels=view.kernel_map)
    else:
        img.update_foveation(view.kernel_map)
    m = Worm(device='cpu', img=img.ycbcr, pyr_level_map=view.pyr_level_map, MAX_DEPTH=5, align_phase_convention=True)
    m.y = m.compute_R(m.y); m.y = m.compute_theta(m.y); m.y = m.compute_steered_G_H(m.y)
    m.y = m.compute_phase(m.y); m.y = m.compute_intensity_modulators(m.y)
    m.y = m.add_repaired_layer_proxies(m.y)
    m.y = m.repair_intensity(m.y); m.y = m.repair_orientation(m.y); m.y = m.repair_phase(m.y)
    m.y = noise_gen.generate_noise(m.y, m.cutoff, seed=42)
    n = noise_gen.get_noise_enhancement(m.a, m.cutoff)
    halves = []
    for t in (isu.compose_rgb(img.fov), isu.compose_rgb(img.fov, n)):
        a = (t[0].detach().cpu().numpy().transpose(1, 2, 0).clip(0, 1) * 255 + 0.5).astype(np.uint8)
        halves.append(PILImage.fromarray(a).resize((OW, OH), PILImage.LANCZOS))
    fr = PILImage.new('RGB', (OW, 2 * OH))
    fr.paste(halves[0], (0, 0)); fr.paste(halves[1], (0, OH))
    fr.save(os.path.join(OUT, f'f{i:04d}.png'))
    print(i, f'{time.time() - t0:.1f}s', flush=True)
