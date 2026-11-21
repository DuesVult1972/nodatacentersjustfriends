import sys
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
im = np.asarray(Image.open(src).convert("RGB")).astype(np.int16)
BOX = {
 "hero": (15, 10, 560, 1010), "front": (585, 15, 765, 300),
 "happy": (515, 395, 720, 595), "clever": (722, 395, 910, 595), "thinking": (915, 385, 1105, 595),
 "excited": (1105, 395, 1305, 595), "surprised": (1300, 385, 1515, 595),
 "calling": (552, 708, 770, 922), "map": (785, 695, 994, 935), "rally": (1005, 690, 1262, 935),
 "complete": (1265, 680, 1525, 935),
}
H = {"hero": 640}
for name, (x0, y0, x1, y1) in BOX.items():
    c = im[y0:y1, x0:x1]
    edge = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    bg = np.median(edge, axis=0)
    dist = np.abs(c - bg).sum(-1)
    cand = dist < 70                               # paper incl. its texture
    lum = c.mean(-1)
    dark = lum < 90                                # ink outlines
    for _ in range(2):                             # thicken outlines: close 1-2 px gaps
        d2 = dark.copy()
        d2[1:] |= dark[:-1]; d2[:-1] |= dark[1:]; d2[:, 1:] |= dark[:, :-1]; d2[:, :-1] |= dark[:, 1:]
        dark = d2
    cand &= ~dark
    reg = np.zeros_like(cand)
    reg[0], reg[:, -1] = cand[0], cand[:, -1]
    if name != "excited":                          # excited: left edge cuts its cheek fur
        reg[:, 0] = cand[:, 0]
    if name not in ("happy", "clever", "thinking", "excited", "surprised"):
        reg[-1] = cand[-1]                         # heads: bottom edge cuts through neck fur
    while True:                                    # flood fill from the border
        g = reg.copy()
        g[1:] |= reg[:-1]; g[:-1] |= reg[1:]; g[:, 1:] |= reg[:, :-1]; g[:, :-1] |= reg[:, 1:]
        g &= cand
        if (g == reg).all():
            break
        reg = g
    alpha = np.where(reg, 0, 255).astype(np.uint8)
    if name == "hero":                             # "Action Poses" heading bleeds in at lower right
        alpha[640 - y0:, 495 - x0:] = 0
        alpha[230 - y0:, 522 - x0:] = 0               # stray specks right of the body
    # soften: pixels next to the background get partial alpha by how paper-like they are
    near = np.zeros_like(reg)
    near[1:] |= reg[:-1]; near[:-1] |= reg[1:]; near[:, 1:] |= reg[:, :-1]; near[:, :-1] |= reg[:, 1:]
    soft = near & ~reg
    alpha[soft] = np.clip((dist[soft] - 20) * 255 // 90, 60, 255).astype(np.uint8)
    rgba = np.dstack([c.astype(np.uint8), alpha])
    ys, xs = np.where(alpha > 0)
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    img = Image.fromarray(rgba)
    h = H.get(name, 300)
    img = img.resize((round(img.width * h / img.height), h), Image.LANCZOS)
    img.save(f"{out}/{name}.png", optimize=True)
    print(name, img.size, f"{(alpha == 0).mean():.0%} cleared")
