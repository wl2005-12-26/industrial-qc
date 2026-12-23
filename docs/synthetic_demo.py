"""A reproducible D03 illustration on synthetic rings, NOT a casting benchmark.
Run in a fresh Python process: python docs/synthetic_demo.py
The model lives in a temporary directory, separate from production weights.
"""
from pathlib import Path
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learn import gray, network


def ring(seed, notch):
    rng = np.random.default_rng(seed)
    im = np.full((160, 160), 28, np.uint8)
    x, y = 80 + rng.integers(-5, 6, 2)
    r = int(rng.integers(55, 64))
    level = int(rng.integers(166, 214))
    cv2.circle(im, (x, y), r, level, -1, cv2.LINE_AA)
    cv2.circle(im, (x, y), r - 4, level - 25, 2, cv2.LINE_AA)
    cv2.circle(im, (x, y), 25, 28, -1, cv2.LINE_AA)
    for a in np.arange(6) * np.pi / 3 + np.pi / 6:
        center = (x + round(39 * np.cos(a)), y + round(39 * np.sin(a)))
        cv2.circle(im, center, 6, 28, -1, cv2.LINE_AA)
    if notch:
        center = (x + r - 4, y + int(rng.integers(-10, 11)))
        cv2.circle(im, center, int(rng.integers(12, 20)), 28, -1, cv2.LINE_AA)
    return np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype('uint8')


def main():
    os.chdir(ROOT)
    from engine import infer, model
    torch.manual_seed(42)
    torch.set_num_threads(1)
    net = network()
    xs = torch.tensor(np.stack([gray(ring(i, i % 2)) for i in range(128)]))[:, None]
    ys = torch.arange(len(xs)).float() % 2
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(8):
        for ix in torch.randperm(len(xs)).split(16):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xs[ix]).flatten(), ys[ix])
            loss.backward()
            opt.step()
    out = ROOT / 'runtime' / 'synthetic-rings'
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        try:
            torch.save(net.state_dict(), 'cast.pt')
            model.cache_clear()
            for notch, name in enumerate(['intact', 'notched']):
                image = out / (name + '.png')
                assert cv2.imwrite(str(image), ring(2026, notch))
                result = infer(image, 'D03', 'plus', out / (name + '-cam.jpg'), {})
                print(name, 'score=%.4f' % result['score'], 'threshold=%.4f' % result['threshold'], result['result'])
        finally:
            model.cache_clear()
            os.chdir(ROOT)
    print('Synthetic inputs and Grad-CAM overlays:', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
