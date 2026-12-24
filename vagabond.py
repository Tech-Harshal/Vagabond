#!/usr/bin/env python3
"""Vagabond: Musashi in ASCII and kanji (16 s, 9:16, 1080x1920).

A Vagabond panel by Takehiko Inoue, redrawn as ASCII. The image isn't included,
see the README.

  1. Strokes  - edges are traced out from the closed eye and the joined hands with
                sparking strokes; each cell lights up with a direction glyph ( | / - \\ _ ).
  2. Glyphs   - a wave from the eye "focuses" every cell from the farthest glyph in
                shape space to the right one (6-circle shape vectors, after Alex Harri).
                The robe and the thick hair are the kanji of Musashi's Dokkōdō.
  3. Sun      - a vermilion glyph sun behind the head.
  4. Page     - a burning front spreads from the hands and turns the background into
                washi paper and the glyphs into sumi ink: the image becomes a manga page.
  5. Ending   - quote and seal, held on the last frame.

  python vagabond.py                              # live preview
  python vagabond.py --snap 0,3,6,10,15 --out snaps
  python vagabond.py --video vagabond.mp4         # needs ffmpeg
"""
import argparse
import math
import os
import subprocess
import time

import numpy as np
import pygame as pg

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vagabond.jpg")
FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")

W, H, FPS = 1920, 1080, 60

# ---- layout (source image is 736x798, fitted to width)
IMG_W = 995           # picture width: 995 shows the whole picture; bigger zooms in
IMG_TOP = 0           # worked out from the picture
X0 = (W - IMG_W) // 2
EYE_SRC = (227, 325)        # closed eye: strokes and the glyph wave start here
HANDS_SRC = (78, 352)       # fingertips: second stroke focus, the page front starts here
TSUBA_SRC = (655, 408)      # sword guard: glint
SUN_C, SUN_R = (960, 400), 380

# ---- timeline (s)
TRACE_START, TRACE_SPREAD = -3.0, 6.6     # negative: strokes are already going on the first frame
SEG_LEN, SEG_SPEED = 64, 150
SEG_MIN_DUR, SEG_MAX_DUR = 0.25, 0.75
FILL_START, FILL_END = 3.4, 7.8
SCRAMBLE = 0.42
SUN_T, SUN_DUR = 6.2, 1.6
GLINT_T = 8.35
FLIP_START, FLIP_END = 8.9, 11.6
QUOTE_T, SEAL_T = 11.9, 13.3
T_END = 16.0
ZOOM = 0.0

# ---- colors
DARK = np.array([14, 13, 12], np.float32)
WASHI = np.array([236, 229, 211], np.float32)
BONE = np.array([242, 236, 224], np.float32)
SUMI = np.array([22, 19, 16], np.float32)
TRACE = np.array([236, 214, 170], np.float32)
HOT = np.array([255, 252, 240], np.float32)
VERM = np.array([214, 58, 44], np.float32)
VERM_L = np.array([182, 40, 32], np.float32)
EMBER = np.array([255, 150, 70], np.float32)
IGNITE = np.array([255, 138, 52], np.float32)    # glyph color as the burning front gets close
CHAR = np.array([46, 26, 14], np.float32)        # char right behind the edge
TOAST = np.array([0.93, 0.80, 0.62], np.float32) # toasted paper multiplier
# burn ramp (T, RGB): dark red ember -> orange -> gold
BURN_RAMP = ((0.00, (0, 0, 0)), (0.20, (158, 41, 10)), (0.45, (239, 124, 43)),
             (0.72, (255, 166, 66)), (1.00, (255, 209, 115)))
KANJI_D = BONE * 0.30
KANJI_L = np.array([104, 94, 80], np.float32)
ROBE_L = np.array([24, 21, 18], np.float32)
GLYPH_ON_INK = np.array([118, 106, 92], np.float32)

QUOTE = ("Think lightly of yourself", "and deeply of the world.")
QUOTE_BY = "MIYAMOTO MUSASHI  ·  DOKKŌDŌ, 1645"
# Dokkōdō (1645) as the robe texture; vertical columns, read right to left
DOKKODO = ("独行道 世々の道をそむく事なし 身にたのしみをたくまず よろずに依怙の心なし "
           "身をあさく思世をふかく思ふ 一生の間よくしん思はず 我事において後悔をせず "
           "善悪に他をねたむ心なし いづれの道にもわかれをかなしまず 自他共にうらみかこつ心なし "
           "れんぼの道思ひよるこころなし 物毎にすきこのむ事なし 私宅においてのぞむ心なし "
           "身ひとつに美食をこのまず 末々代物なる古き道具所持せず わが身にいたり物いみする事なし "
           "兵具は格別よの道具たしなまず 道においては死をいとはず思ふ 老身に財宝所領もちゆる心なし "
           "仏神は貴し仏神をたのまず 身を捨ても名利はすてず 常に兵法の道をはなれず 新免武蔵")


# --------------------------------------------------------------- helpers
def box1d(a, r, axis):
    if r <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def blur(a, r, passes=3):
    for _ in range(passes):
        a = box1d(box1d(a, r, 0), r, 1)
    return a


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ssf(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def smooth_noise(w, h, cells, rng):
    small = (rng.random((cells, max(2, int(cells * h / w)))) * 255).astype(np.uint8)
    surf = pg.surfarray.make_surface(np.repeat(small[:, :, None], 3, 2))
    big = pg.transform.smoothscale(surf, (w, h))
    return pg.surfarray.array3d(big)[:, :, 0].astype(np.float32) / 255.0


def make_sprite(radius, color):
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    r = np.sqrt(xx * xx + yy * yy) / radius
    v = np.clip(1 - r, 0, 1) ** 2.2
    arr = (np.array(color, np.float32)[None, None, :] * v[:, :, None]).clip(0, 255)
    return pg.surfarray.make_surface(arr.astype(np.uint8))


def make_flare(size, color):
    yy, xx = np.mgrid[-size:size + 1, -size:size + 1].astype(np.float32)
    ax, ay = np.abs(xx) / size, np.abs(yy) / size
    arms = np.exp(-ay * 60) * (1 - ax).clip(0) ** 2 + np.exp(-ax * 60) * (1 - ay).clip(0) ** 2
    core = np.exp(-(xx ** 2 + yy ** 2) / (size * 0.08) ** 2)
    v = np.clip(arms + core, 0, 1)
    arr = (np.array(color, np.float32)[None, None, :] * v[:, :, None]).clip(0, 255)
    return pg.surfarray.make_surface(arr.astype(np.uint8))


def font(name, size):
    return pg.font.Font(os.path.join(FONTS, name), size)


# --------------------------------------------------------------- source
class Source:
    """Fits the image to 1080 wide; ink, figure and mass masks (W, H)."""

    def __init__(self):
        raw = pg.image.load(SRC)
        w, h = raw.get_size()
        cw, ch = min(w, h * 736 // 798), min(h, w * 798 // 736)
        part = pg.Surface((cw, ch), 0, 32)
        part.blit(raw, (0, 0), ((w - cw) // 2, (h - ch) // 2, cw, ch))
        img = pg.transform.smoothscale(part, (736, 798))
        iw, ih = img.get_size()
        self.s = s = IMG_W / iw
        nh = int(round(ih * s))
        global IMG_TOP, SUN_C
        # keep the face and hands in view when the picture is taller than the screen
        IMG_TOP = int(min(0, max(H - nh, H / 2 - 360 * s))) if nh > H else H - nh
        SUN_C = (X0 + 351 * s, max(IMG_TOP + 184 * s, 300))
        lum = pg.surfarray.array3d(pg.transform.smoothscale(img, (IMG_W, nh))).astype(np.float32).mean(2) / 255

        # figure: white reachable from the border is background
        white = pg.mask.from_threshold(img, (255, 255, 255), (40, 40, 40, 255))
        bgm = pg.mask.Mask((iw, ih))
        for x in range(0, iw, 23):
            for y in (0,):
                if white.get_at((x, y)):
                    bgm.draw(white.connected_component((x, y)), (0, 0))
        for y in range(0, ih, 23):
            for x in (0, iw - 1):
                if white.get_at((x, y)):
                    bgm.draw(white.connected_component((x, y)), (0, 0))
        bg = pg.transform.smoothscale(bgm.to_surface(setcolor=(255, 255, 255), unsetcolor=(0, 0, 0)), (IMG_W, nh))
        fig = 1 - pg.surfarray.array_red(bg).astype(np.float32) / 255

        # crisp ink: upscale 2x, threshold narrowly, box-average back down
        hr = pg.surfarray.array3d(pg.transform.smoothscale(img, (2 * IMG_W, 2 * nh))).astype(np.float32).mean(2) / 255
        crisp = sm((0.70 - hr) / 0.26)
        crisp = crisp.reshape(IMG_W, 2, nh, 2).mean((1, 3))

        def place(a, fill):
            """Put the picture on the screen-sized canvas, trimming what falls outside."""
            out = np.full((W, H), fill, np.float32)
            x0, y0 = max(X0, 0), max(IMG_TOP, 0)
            x1, y1 = min(X0 + a.shape[0], W), min(IMG_TOP + a.shape[1], H)
            out[x0:x1, y0:y1] = a[x0 - X0:x1 - X0, y0 - IMG_TOP:y1 - IMG_TOP]
            return out

        L, F, C = place(lum, 1), place(fig, 0), place(crisp, 0)
        self.crisp = C * np.clip(F * 3, 0, 1)
        self.L, self.fig = L, F
        self.ink = np.clip((0.94 - L) / 0.80, 0, 1) ** 0.9
        self.solid = np.clip((blur(self.ink, 2, 2) - 0.72) / 0.16, 0, 1) * np.clip(F * 1.5, 0, 1)
        solid = (blur(self.ink, 16, 2) > 0.95).astype(np.float32)        # black only at robe scale
        self.mass = np.clip(blur(solid, 10, 2) * 1.6, 0, 1)
        # hair/robe boundary: slanted line along the neck (source px): (330, 400) -> (500, 262), then flat
        xs_src = (np.arange(W, dtype=np.float32)[:, None] - X0) / self.s
        line = np.clip(400 - (xs_src - 330) * (138 / 170), 262, 400)
        ys_src = (np.arange(H, dtype=np.float32)[None, :] - IMG_TOP) / self.s
        self.mass *= sm((ys_src - line) / 18)

    def pt(self, p):
        return (X0 + p[0] * self.s, IMG_TOP + p[1] * self.s)


# --------------------------------------------------------------- glyph field
class GlyphField:
    """Cell grid, ASCII atlas, Harri-style shape vectors and kanji tiles."""
    CHARS = list(" .,:;'`\"^~-_=+*/\\|()<>[]{}!?#%@&$ilt1ox")
    SIZE = 11                  # 6x13 px cells, 180 columns

    def __init__(self, src, rng):
        f = font("consola.ttf", self.SIZE)
        self.cw, self.ch = cw, ch = f.size("M")[0], f.get_linesize()
        self.cols, self.rows = W // cw, H // ch
        self.x0 = (W - self.cols * cw) // 2
        self.y0 = (H - self.rows * ch) // 2
        cols, rows = self.cols, self.rows

        def make_atlas(fnt):
            out = []
            for c in self.CHARS:
                s = pg.Surface((cw, ch))
                s.blit(fnt.render(c, True, (255, 255, 255), (0, 0, 0)), (0, 0))
                out.append(pg.surfarray.array_red(s).astype(np.float32) / 255)
            return np.stack(out)                                           # (n, cw, ch)
        self.atlas = make_atlas(f)                                         # page: regular
        self.atlas_b = make_atlas(font("consolab.ttf", self.SIZE))         # dark phase: bold

        # 6 sampling circles (left column a bit lower, right a bit higher)
        X = np.arange(cw, dtype=np.float32)[:, None] + 0.5
        Y = np.arange(ch, dtype=np.float32)[None, :] + 0.5
        cx = [.28, .72, .28, .72, .28, .72]
        cy = [.22, .17, .52, .47, .82, .77]
        r = 0.32 * cw
        masks = np.stack([np.clip(r + 0.5 - np.sqrt((X - a * cw) ** 2 + (Y - b * ch) ** 2), 0, 1)
                          for a, b in zip(cx, cy)])
        masks /= masks.sum((1, 2), keepdims=True)

        def match(atlas, field):
            C = np.einsum("gxy,kxy->gk", atlas, masks)
            C /= C.max(0, keepdims=True)
            V = np.einsum("crxy,kxy->crk", self.cells(field), masks)
            m = V.max(-1, keepdims=True) + 1e-6
            V = np.clip((V / m) ** 1.6 * m, 0, 1)                          # contrast within the cell
            D = ((V[:, :, None, :] - C[None, None]) ** 2).sum(-1)          # (cols, rows, n)
            rank = np.argsort(D, -1)[:, :, :14].astype(np.int16)
            fin = rank[:, :, 0].copy()
            fin[V.max(-1) < 0.06] = 0
            return rank, fin

        ink = self.cells(src.ink)                                          # (cols, rows, cw, ch)
        self.rank, self.final = match(self.atlas, src.ink)                 # page: ink shape

        # dark phase: positive (bright paper) area, bold glyphs; full cells get dense glyphs
        self.lit_px = ((1 - src.crisp) * np.clip(src.fig * 1.3, 0, 1)).astype(np.float32)
        self.lrank, self.lit = match(self.atlas_b, self.lit_px * 0.95)
        full = self.cells(self.lit_px).mean((2, 3)) > 0.9
        dense = np.array([self.CHARS.index(c) for c in "@#%&$"], np.int16)
        self.lit[full] = dense[rng.integers(0, len(dense), int(full.sum()))]

        # mass: robe and thick hair become kanji tiles (2 cells wide)
        mc = self.cells(src.mass).mean((2, 3))
        self.tc = cols // 2
        mt = mc[:2 * self.tc].reshape(self.tc, 2, rows).mean(1)
        self.kmask = mt > 0.30                    # all the way to the edge; clipped by the pixel mask
        km_cells = np.repeat(self.kmask, 2, 0)
        if cols > 2 * self.tc:
            km_cells = np.concatenate([km_cells, np.zeros((1, rows), bool)])
        self.final[km_cells] = 0
        self.lit[km_cells] = 0
        self.any = (self.final > 0) | (self.lit > 0)
        self._kanji(rng)

        self.fig_c = self.cells(src.fig).mean((2, 3))
        self.solid_c = self.cells(src.solid).mean((2, 3))
        self.ink_c = ink.mean((2, 3))
        xs = self.x0 + (np.arange(cols) + 0.5) * cw
        ys = self.y0 + (np.arange(rows) + 0.5) * ch
        self.cx, self.cy = np.meshgrid(xs, ys, indexing="ij")

    def cells(self, a):
        cw, ch, cols, rows = self.cw, self.ch, self.cols, self.rows
        a = a[self.x0:self.x0 + cols * cw, self.y0:self.y0 + rows * ch]
        return a.reshape(cols, cw, rows, ch).transpose(0, 2, 1, 3)

    def _kanji(self, rng):
        text = [c for c in DOKKODO if not c.isspace()]
        uniq = sorted(set(text))
        kf = font("YuGothM.ttc", int(self.ch * 0.92))
        tw = 2 * self.cw
        atl = [np.zeros((tw, self.ch), np.float32)]
        for c in uniq:
            g = kf.render(c, True, (255, 255, 255), (0, 0, 0))
            s = pg.Surface((tw, self.ch))
            s.blit(g, ((tw - g.get_width()) // 2, (self.ch - g.get_height()) // 2))
            atl.append(pg.surfarray.array_red(s).astype(np.float32) / 255)
        self.katlas = np.stack(atl)
        code = np.array([uniq.index(c) + 1 for c in text], np.int32)
        # vertical columns, right to left: the text flows through the tiles in order
        kg = np.zeros((self.tc, self.rows), np.int32)
        n = 0
        for i in range(self.tc - 1, -1, -1):
            for j in range(self.rows):
                if self.kmask[i, j]:
                    kg[i, j] = code[n % len(code)]
                    n += 1
        self.kfinal = kg

    def layout(self, g, atlas, width):
        """Per-cell glyph indices (c, r) -> pixel alpha (W, H)."""
        a = atlas[g]                                                       # (c, r, w, ch)
        c, r = g.shape
        a = a.transpose(0, 2, 1, 3).reshape(c * width, r * self.ch)
        out = np.zeros((W, H), np.float32)
        out[self.x0:self.x0 + c * width, self.y0:self.y0 + r * self.ch] = a
        return out

    def up(self, v, width=None):
        """Per-cell values (c, r[, 3]) -> pixels (W, H[, 3])."""
        width = width or self.cw
        a = np.repeat(np.repeat(v, width, 0), self.ch, 1)
        out = np.zeros((W, H) + v.shape[2:], np.float32)
        out[self.x0:self.x0 + a.shape[0], self.y0:self.y0 + a.shape[1]] = a
        return out


# --------------------------------------------------------------- strokes
class Strokes:
    """Chains edges outward from the eye and hands; gives each cell a direction glyph and a trace time."""

    def __init__(self, src, gf, rng):
        self.rng = rng
        L, ink = src.L, src.ink
        g = blur(L, 2, 3)
        gx = np.zeros_like(g)
        gy = np.zeros_like(g)
        gx[1:-1, :] = g[2:, :] - g[:-2, :]
        gy[:, 1:-1] = g[:, 2:] - g[:, :-2]
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) + 180) % 180
        q = ((ang + 22.5) // 45).astype(np.int32) % 4
        nms = np.zeros_like(mag, dtype=bool)
        for d, (dx, dy) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1)]):
            a = np.roll(np.roll(mag, dx, 0), dy, 1)
            b = np.roll(np.roll(mag, -dx, 0), -dy, 1)
            nms |= (q == d) & (mag >= a) & (mag >= b)
        region = blur(src.fig, 6, 2) > 0.05
        cand = nms & region
        vals = mag[cand]
        hi, lo = np.percentile(vals, 82), np.percentile(vals, 60)
        strong, weak = cand & (mag > hi), cand & (mag > lo)
        for _ in range(40):
            grow = strong.copy()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx or dy:
                        grow |= np.roll(np.roll(strong, dx, 0), dy, 1)
            new = weak & grow
            if (new == strong).all():
                break
            strong = new
        self.edges = strong

        # focus distance: eye and hands
        e = src.pt(EYE_SRC)
        hnd = src.pt(HANDS_SRC)
        xs = np.arange(W, dtype=np.float32)[:, None]
        ys = np.arange(H, dtype=np.float32)[None, :]
        d_eye = np.sqrt((xs - e[0]) ** 2 + (ys - e[1]) ** 2)
        d_hnd = np.sqrt((xs - hnd[0]) ** 2 + (ys - hnd[1]) ** 2) * 1.15
        self.dist = np.minimum(d_eye, d_hnd)
        self._chain(self.dist, float(self.dist[self.edges].max()))

        # direction per cell: structure tensor (both sides of a line give the same angle)
        ib = blur(ink, 1, 2)
        ix = np.zeros_like(ib)
        iy = np.zeros_like(ib)
        ix[1:-1, :] = ib[2:, :] - ib[:-2, :]
        iy[:, 1:-1] = ib[:, 2:] - ib[:, :-2]
        jxx, jxy, jyy = blur(ix * ix, 2, 2), blur(ix * iy, 2, 2), blur(iy * iy, 2, 2)
        theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)                # gradient direction (y down)
        phi = -(theta + np.pi / 2)                                   # line direction, y up
        w = self.edges.astype(np.float32)
        c2 = gf.cells(np.cos(2 * phi) * w).sum((2, 3))
        s2 = gf.cells(np.sin(2 * phi) * w).sum((2, 3))
        cnt = gf.cells(w).sum((2, 3))
        yy = np.broadcast_to(np.arange(gf.ch, dtype=np.float32)[None, None, None, :], (1, 1, gf.cw, gf.ch))
        ycen = (gf.cells(w) * yy).sum((2, 3)) / np.maximum(cnt, 1) / gf.ch
        deg = (np.degrees(0.5 * np.arctan2(s2, c2)) + 180) % 180
        idx = GlyphField.CHARS.index
        glyph = np.full(deg.shape, idx("-"), np.int16)
        glyph[(deg >= 22.5) & (deg < 67.5)] = idx("/")
        glyph[(deg >= 67.5) & (deg < 112.5)] = idx("|")
        glyph[(deg >= 112.5) & (deg < 157.5)] = idx("\\")
        horiz = glyph == idx("-")
        glyph[horiz & (ycen > 0.62)] = idx("_")
        on = cnt >= max(3, 0.10 * gf.cw * gf.ch * 0.5)
        glyph[~on] = 0
        self.cglyph = glyph
        tt = gf.cells(self.tpx).reshape(gf.cols, gf.rows, -1).min(-1)
        self.ctime = np.where(on, tt, np.inf).astype(np.float32)

    def _chain(self, dist, dmax):
        edge, rng = self.edges, self.rng
        visited = np.zeros_like(edge)
        pts = np.argwhere(edge)
        order = np.argsort(dist[pts[:, 0], pts[:, 1]])
        nbrs = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        paths = []
        for i in order:
            x, y = int(pts[i, 0]), int(pts[i, 1])
            if visited[x, y]:
                continue
            path = [(x, y)]
            visited[x, y] = True
            pdir = None
            while True:
                best, bscore = None, -9
                for di, (dx, dy) in enumerate(nbrs):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H and edge[nx, ny] and not visited[nx, ny]:
                        s = 0 if pdir is None else -min((di - pdir) % 8, (pdir - di) % 8)
                        if s > bscore:
                            bscore, best = s, di
                if best is None:
                    break
                dx, dy = nbrs[best]
                x, y = x + dx, y + dy
                visited[x, y] = True
                path.append((x, y))
                pdir = best
            if len(path) >= 12:
                paths.append(path)

        tpx = np.full((W, H), np.inf, np.float32)
        P, off, ln, st, du = [], [], [], [], []
        n = 0
        for path in paths:
            for s in range(0, len(path), SEG_LEN):
                seg = path[s:s + SEG_LEN]
                if len(seg) < 2:
                    continue
                a = np.array(seg, np.int32)
                d0 = dist[a[0, 0], a[0, 1]] / dmax
                start = TRACE_START + TRACE_SPREAD * d0 ** 0.85 + rng.uniform(0, 0.4)
                dur = float(np.clip(len(seg) / SEG_SPEED, SEG_MIN_DUR, SEG_MAX_DUR))
                u = np.arange(len(seg), dtype=np.float32) / max(1, len(seg) - 1)
                tt = start + dur * (1 - (1 - u) ** 2)
                tpx[a[:, 0], a[:, 1]] = np.minimum(tpx[a[:, 0], a[:, 1]], tt)
                P.append(a)
                off.append(n)
                ln.append(len(seg))
                st.append(start)
                du.append(dur)
                n += len(seg)
        self.tpx = tpx
        self.seg_pts = np.concatenate(P)
        self.seg_off = np.array(off)
        self.seg_len = np.array(ln)
        self.seg_start = np.array(st, np.float32)
        self.seg_dur = np.array(du, np.float32)
        self.n_paths = len(paths)


# --------------------------------------------------------------- scene
class Scene:
    def __init__(self, seed=11):
        t0 = time.perf_counter()
        rng = self.rng = np.random.default_rng(seed)
        self.src = src = Source()
        self.gf = gf = GlyphField(src, rng)
        self.st = Strokes(src, gf, rng)
        cols, rows = gf.cols, gf.rows

        # glyph wave: distance from the eye + noise
        e = src.pt(EYE_SRC)
        d = np.sqrt((gf.cx - e[0]) ** 2 + (gf.cy - e[1]) ** 2)
        warp = (smooth_noise(cols, rows, 9, rng) - 0.5) * 0.18
        dn = np.clip(d / d[gf.final > 0].max() + warp, 0, 1)
        self.tfill = (FILL_START + (FILL_END - FILL_START) * dn ** 0.95).astype(np.float32)
        kd = self.tfill[:2 * gf.tc].reshape(gf.tc, 2, rows).mean(1)
        self.tkanji = kd + 0.15

        # sun: outside the figure, a glyph disc with a dry brush texture
        sx, sy = SUN_C
        sd = np.sqrt((gf.cx - sx) ** 2 + ((gf.cy - sy)) ** 2)
        ang = np.arctan2(gf.cy - sy, gf.cx - sx)
        rag = 1 + 0.025 * np.sin(ang * 7 + 1.3) + 0.015 * np.sin(ang * 17)
        streak = smooth_noise(cols, rows, 4, rng) * 0.5 + np.repeat(rng.random((1, rows)), cols, 0) * 0.5
        inside = (sd < SUN_R * rag) & (gf.fig_c < 0.35) & (gf.final == 0)
        val = np.clip(0.62 + 0.45 * (streak - 0.5) + 0.15 * (1 - sd / SUN_R), 0.3, 0.98)
        ramp = " .:-=+*#%@"
        cov = np.array([gf.atlas[GlyphField.CHARS.index(c)].mean() for c in ramp])
        order = np.argsort(cov)
        rg = np.array([GlyphField.CHARS.index(ramp[i]) for i in order])
        self.sun_rg = rg[2:]
        self.sun_g = np.where(inside, rg[np.clip((val * len(rg)).astype(int), 1, len(rg) - 1)], 0).astype(np.int16)
        self.sun_t = (SUN_T + SUN_DUR * (sd / SUN_R) ** 1.3 + rng.uniform(0, 0.15, sd.shape)).astype(np.float32)
        xs = np.arange(W, dtype=np.float32)[:, None]
        ys = np.arange(H, dtype=np.float32)[None, :]
        rd = np.sqrt((xs - sx) ** 2 + (ys - sy) ** 2)
        self.sun_px = (np.clip((SUN_R - rd) / 6, 0, 1) * (1 - np.clip(src.fig * 1.4, 0, 1))).astype(np.float32)
        self.sun_rd = rd.astype(np.float32)

        # page front: from the hands, per pixel
        hnd = src.pt(HANDS_SRC)
        dh = np.sqrt((xs - hnd[0]) ** 2 + (ys - hnd[1]) ** 2)
        nz = smooth_noise(W, H, 10, rng) - 0.5
        nz2 = smooth_noise(W, H, 34, rng) - 0.5
        nz3 = smooth_noise(W, H, 110, rng) - 0.5
        nz4 = smooth_noise(W, H, 300, rng) - 0.5
        dhn = np.clip(dh / dh.max() + nz * 0.14 + nz2 * 0.04 + nz3 * 0.014 + nz4 * 0.005, 0, 1)  # fibrous edge
        self.tflip = (FLIP_START + (FLIP_END - FLIP_START) * dhn ** 0.8).astype(np.float32)

        # background textures
        g1 = smooth_noise(W, H, 60, rng) - 0.5
        g2 = smooth_noise(W, H, 220, rng) - 0.5
        fib = (smooth_noise(W // 4, H, 90, rng) - 0.5)
        fib = pg.surfarray.array_red(pg.transform.smoothscale(
            pg.surfarray.make_surface(np.repeat(((fib + 0.5) * 255).astype(np.uint8)[:, :, None], 3, 2)),
            (W, H))).astype(np.float32) / 255 - 0.5
        vig = np.sqrt(((xs - W / 2) / (W * 0.75)) ** 2 + ((ys - H * 0.55) / (H * 0.7)) ** 2)
        vig = np.clip(1 - vig ** 2 * 0.55, 0.45, 1)
        self.bg_d = DARK[None, None] * vig[..., None] * (1 + 0.25 * g1[..., None])
        self.bg_l = WASHI[None, None] * (vig[..., None] * 0.25 + 0.75) + (g1 * 6 + g2 * 5 + fib * 7)[..., None]
        km = np.repeat(gf.kmask, 2, 0).astype(np.float32)
        self.solid_px = np.maximum(blur(gf.up(km), 1, 1) * src.mass, src.solid)
        self.robe_px = np.maximum(self.solid_px, src.crisp)                 # ink on the page
        self.kclip = np.clip(src.mass * 1.3, 0, 1)                         # kanji end at the robe shape

        # cell liveliness
        self.phase = rng.random((cols, rows)).astype(np.float32)

        # sprites and particles
        self.head = make_sprite(6, (255, 236, 210))
        self.spark = [[make_sprite(3, [c * i / 8 for c in col]) for i in range(1, 9)]
                      for col in ((255, 120, 80), (255, 225, 180))]
        self.flare = make_flare(54, (255, 244, 225))
        self.pp = np.zeros((0, 2), np.float32)
        self.pv = np.zeros((0, 2), np.float32)
        self.pa = np.zeros(0, np.float32)
        self.pl = np.zeros(0, np.float32)
        self.pc = np.zeros(0, np.int32)
        self.last_t = None

        self.burn = Burn(self.tflip, rng)
        self.ui = Overlay()
        self.prep_time = time.perf_counter() - t0

    # ------------------------------------------------------------ particles
    def emit(self, pos, speed, life, cols):
        if len(pos) == 0:
            return
        rng, m = self.rng, len(pos)
        ang = rng.uniform(0, 2 * np.pi, m)
        sp = rng.uniform(0.2, 1.0, m) * speed
        vel = np.stack([np.cos(ang) * sp, np.sin(ang) * sp - 8], 1).astype(np.float32)
        self.pp = np.concatenate([self.pp, pos.astype(np.float32) + rng.normal(0, 1.5, (m, 2)).astype(np.float32)])
        self.pv = np.concatenate([self.pv, vel])
        self.pa = np.concatenate([self.pa, np.zeros(m, np.float32)])
        self.pl = np.concatenate([self.pl, rng.uniform(life * 0.5, life, m).astype(np.float32)])
        self.pc = np.concatenate([self.pc, rng.choice(cols, m).astype(np.int32)])

    def step_particles(self, dt):
        if len(self.pp) == 0:
            return
        self.pa += dt
        self.pv *= (1 - 1.6 * dt)
        self.pv[:, 1] -= 6 * dt
        self.pp += self.pv * dt
        keep = self.pa < self.pl
        if len(keep) > 3000:
            keep[: len(keep) - 3000] = False
        self.pp, self.pv, self.pa, self.pl, self.pc = (
            self.pp[keep], self.pv[keep], self.pa[keep], self.pl[keep], self.pc[keep])

    # ------------------------------------------------------------ cell state
    def cell_state(self, t):
        """Glyph, brightness and type of each cell right now (0 final, 1 trace, 2 sun)."""
        gf, st = self.gf, self.st
        tf = self.tfill
        g = np.zeros((gf.cols, gf.rows), np.int16)
        A = np.zeros((gf.cols, gf.rows), np.float32)
        kind = np.zeros((gf.cols, gf.rows), np.int8)
        gp = np.zeros((gf.cols, gf.rows), np.int16)                       # page phase glyphs
        Ap = np.zeros((gf.cols, gf.rows), np.float32)

        # 1) trace glyphs: 2-3 random glyphs once traced, then the direction glyph; fades with the fill
        age = t - st.ctime
        tr = (age >= 0) & (t < tf + 0.12)
        if tr.any():
            dec = tr & (age < 0.12)
            g[tr] = st.cglyph[tr]
            if dec.any():
                k = (np.floor(t * 30) + self.phase[dec] * 97).astype(int) % 13 + 1
                g[dec] = gf.lrank[dec, k]
            hot = np.clip(1 - age / 0.35, 0, 1)
            A[tr] = (0.95 + 0.6 * hot[tr]) * np.clip(1 - (t - tf[tr]) / 0.12, 0, 1)
            kind[tr] = 1

        # 2) fill: focus from the k-th nearest glyph in shape space to the right one
        u = (t - (tf - SCRAMBLE)) / SCRAMBLE
        scr = (u > 0) & (u < 1) & gf.any
        if scr.any():
            k = np.clip(((1 - u[scr]) * 13).astype(int), 0, 13)
            g[scr] = gf.lrank[scr, k]
            A[scr] = 0.35 + 0.45 * u[scr]
            kind[scr] = 0
        done = (u >= 1) & gf.any
        if done.any():
            g[done] = gf.lit[done]
            A[done] = 1.0 + 0.65 * np.exp(-((t - tf[done]) / 0.22))       # short flash when it locks
            kind[done] = 0
            gp[done] = gf.final[done]
            Ap[done] = 1.0 - 0.5 * gf.solid_c[done]

        # 3) sun
        sg = self.sun_g > 0
        us = (t - self.sun_t) / 0.35
        sv = sg & (us > 0)
        if sv.any():
            rnd = self.sun_rg[(np.floor(t * 24) + self.phase[sv] * 89).astype(int) % len(self.sun_rg)]
            g[sv] = np.where(us[sv] < 1, rnd, self.sun_g[sv])
            A[sv] = 0.55 + 0.45 * np.clip(us[sv], 0, 1)
            kind[sv] = 2
            gp[sv], Ap[sv] = g[sv], A[sv]
        return g, A, kind, gp, Ap

    def kanji_state(self, t):
        gf = self.gf
        u = (t - (self.tkanji - SCRAMBLE)) / SCRAMBLE
        g = np.zeros_like(gf.kfinal)
        a = np.zeros(gf.kfinal.shape, np.float32)
        on = gf.kmask & (u > 0)
        n = gf.katlas.shape[0] - 1
        scr = on & (u < 1)
        if scr.any():
            g[scr] = (gf.kfinal[scr] + (np.floor(t * 20) + self.phase[:gf.tc][scr] * 50).astype(int)) % n + 1
            a[scr] = 0.5 * u[scr]
        done = on & (u >= 1)
        g[done] = gf.kfinal[done]
        a[done] = 1.0 + 0.5 * np.exp(-((t - self.tkanji[done]) / 0.25))
        return g, a

    # ------------------------------------------------------------ frame
    def render(self, t, screen):
        gf, st = self.gf, self.st
        dt = 1 / FPS if self.last_t is None else max(0.0, min(0.1, t - self.last_t))
        self.last_t = t

        burning = FLIP_START - 0.4 < t < FLIP_END + 1.6
        d = (t - self.tflip) if t > FLIP_START - 0.4 else None          # time relative to the front (s)
        fp = sm(d / 0.035)[..., None] if d is not None else None
        g, A, kind, gp, Ap = self.cell_state(t)
        kg, ka = self.kanji_state(t)

        # background
        if fp is None:
            bg = self.bg_d.copy()
        else:
            bg = self.bg_d + (self.bg_l - self.bg_d) * fp
            robe = (self.robe_px[..., None] * fp)
            bg = bg + (ROBE_L - bg) * robe
        # sun background tone (page only)
        if fp is not None:
            sw = self.sun_px * sm((t - FLIP_END + 0.6) / 1.0)
            bg = bg + (np.array([230, 128, 100], np.float32) - bg) * (sw[..., None] * fp * 0.30)
            if burning:
                bg = self.burn.scorch(bg, d)

        # glyphs
        # dark phase: bold glyph mask x sharp positive tone of the image (traces and sun aren't toned)
        lit = np.where(gf.up((kind == 0).astype(np.float32)) > 0.5, gf.lit_px, 1.0)
        alpha = gf.layout(g, gf.atlas_b, gf.cw) * gf.up(np.clip(A, 0, 1)) * lit
        if fp is not None:
            alpha_l = gf.layout(gp, gf.atlas, gf.cw) * gf.up(np.clip(Ap, 0, 1))
            alpha = alpha + (alpha_l - alpha) * fp[..., 0]
        pal_d = np.stack([BONE * 1.35, TRACE, VERM])
        pal_l = np.stack([SUMI, SUMI, VERM_L])
        boost = 1 + np.maximum(A - 1, 0)
        col_d = gf.up(pal_d[kind] * boost[..., None])
        if fp is None:
            col = col_d
        else:
            col_l = gf.up(pal_l[kind])
            on_ink = self.solid_px * gf.up((kind == 0).astype(np.float32))     # light glyphs on flat black
            col_l = col_l + (GLYPH_ON_INK - col_l) * on_ink[..., None]
            if burning:
                col_d = self.burn.ignite(col_d, d)
            col = col_d + (col_l - col_d) * fp
        frame = bg + (col - bg) * alpha[..., None]

        kalpha = gf.layout(kg, gf.katlas, 2 * gf.cw) * gf.up(np.clip(ka, 0, 1), 2 * gf.cw) * self.kclip
        kcol = KANJI_D * gf.up(np.maximum(ka, 1), 2 * gf.cw)[..., None]
        if fp is not None:
            kcol = kcol + (KANJI_L - kcol) * fp
        frame = frame + (kcol - frame) * kalpha[..., None]

        # glowing layer: glyphs in the dark phase + front embers
        emis = np.zeros_like(frame)
        if fp is None:
            emis += col_d * alpha[..., None] * 0.55
        else:
            emis += col_d * (alpha[..., None] * 0.55) * (1 - fp)
            if burning:
                fire = self.burn.light(t, d)                               # ember line + flame tongues
                emis += fire * 0.7
                frame += fire * 0.6

        arr = np.clip(frame, 0, 255).astype(np.uint8)
        pg.surfarray.blit_array(screen, arr)
        es = pg.surfarray.make_surface(np.clip(emis, 0, 255).astype(np.uint8))
        for div, amt in ((5, 70), (14, 75)):
            small = pg.transform.smoothscale(es, (W // div, H // div))
            big = pg.transform.smoothscale(small, (W, H))
            big.fill((amt, amt, amt), special_flags=pg.BLEND_MULT)
            screen.blit(big, (0, 0), special_flags=pg.BLEND_ADD)

        # stroke tips
        act = (t >= st.seg_start) & (t < st.seg_start + st.seg_dur)
        idx = np.nonzero(act)[0]
        if len(idx) and t < FLIP_START:
            u = (t - st.seg_start[idx]) / st.seg_dur[idx]
            u = 1 - (1 - u) ** 2
            j = st.seg_off[idx] + np.minimum(st.seg_len[idx] - 1, (u * st.seg_len[idx]).astype(int))
            heads = st.seg_pts[j]
            screen.blits([(self.head, (int(x) - 6, int(y) - 6), None, pg.BLEND_ADD) for x, y in heads],
                         doreturn=False)
            m = self.rng.random(len(heads)) < 0.35
            self.emit(heads[m], 40, 0.9, [0, 1])
        self.step_particles(dt)
        if len(self.pp):
            life = 1 - self.pa / self.pl
            lvl = np.clip((life ** 1.3 * 8).astype(int), 0, 7)
            screen.blits([(self.spark[c][l], (int(x) - 3, int(y) - 3), None, pg.BLEND_ADD)
                          for (x, y), c, l in zip(self.pp, self.pc, lvl)], doreturn=False)

        # sparks rising from the front
        if burning or len(self.burn.p):
            self.burn.sparks(t, dt, screen, emit=FLIP_START < t < FLIP_END + 0.1)

        # glint on the guard
        a = math.exp(-((t - GLINT_T) / 0.2) ** 2)
        if a > 0.02:
            s = max(4, int(108 * (0.4 + 0.6 * a)))
            fl = pg.transform.smoothscale(self.flare, (s, s))
            fl.fill((int(255 * a),) * 3, special_flags=pg.BLEND_MULT)
            p = self.src.pt(TSUBA_SRC)
            screen.blit(fl, (int(p[0]) - s // 2, int(p[1]) - s // 2), special_flags=pg.BLEND_ADD)

        # camera: slow push in (toward the eye)
        z = 1 + ZOOM * ssf(t / T_END)
        if z > 1.0005:
            e = self.src.pt(EYE_SRC)
            cw, ch = W / z, H / z
            x0 = min(max(0, e[0] - cw * (e[0] / W)), W - cw)
            y0 = min(max(0, e[1] - ch * (e[1] / H)), H - ch)
            sub = screen.subsurface((int(x0), int(y0), int(cw), int(ch))).copy()
            pg.transform.smoothscale(sub, (W, H), screen)

        self.ui.draw(screen, t, fp)



# --------------------------------------------------------------- burning paper
def burn_ramp(T):
    """Temperature (0-1) -> ember color (..., 3)."""
    xs = [a for a, _ in BURN_RAMP]
    return np.stack([np.interp(T, xs, [c[i] for _, c in BURN_RAMP]) for i in range(3)], -1).astype(np.float32)


class Burn:
    """Draws the page front as a burning paper edge. `d` = t - tflip (s): <0 not burnt yet."""
    Q = 4                       # flame layer at quarter res
    RIM = 0.011                 # half width of the ember line (s; ~8 px)
    FLAME_STEPS, FLAME_DECAY = 10, 0.78

    def __init__(self, tflip, rng):
        q = self.Q
        self.rng = rng
        self.tq = tflip.reshape(W // q, q, H // q, q).mean((1, 3))
        # flicker: slowly blends between two noise textures
        self.f1 = smooth_noise(W // q, H // q, 40, rng)
        self.f2 = smooth_noise(W // q, H // q, 40, rng)
        # beading: noise pinned to the paper, so the ember line thickens and thins and the edge doesn't swim
        b = smooth_noise(W // 2, H // 2, 140, rng)
        self.bead = np.repeat(np.repeat(0.45 + 0.85 * b ** 1.5, 2, 0), 2, 1)
        pores = smooth_noise(W // 2, H // 2, 200, rng)
        self.pores = np.repeat(np.repeat(np.clip((pores - 0.3) * 2.2, 0, 1), 2, 0), 2, 1)
        # flame tongues: noise stretched vertically, scrolling up (cells ~4 px wide, ~30 px tall)
        small = (rng.random((70, 34)) * 255).astype(np.uint8)
        big = pg.transform.smoothscale(pg.surfarray.make_surface(np.repeat(small[:, :, None], 3, 2)),
                                       (W // q, 2 * H // q))
        self.tongue = pg.surfarray.array_red(big).astype(np.float32) / 255
        # sparks
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)
        self.ph = np.zeros(0, np.float32)
        self.big = np.zeros(0, bool)
        self.spr = {r: [make_sprite(r, tuple(burn_ramp(np.array(1 - k / 9)) * (1 - k / 11)))
                        for k in range(10)] for r in (2, 3)}

    def _flicker(self, t):
        a = 0.5 + 0.5 * math.sin(t * 6.3)
        b = 0.5 + 0.5 * math.sin(t * 9.1 + 1.7)
        return 0.72 + 0.28 * (self.f1 * a + self.f2 * (1 - a)) * (0.8 + 0.2 * b)

    def _up(self, a):
        """Quarter res (w, h[, 3]) -> full res, smooth upscale."""
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, 2)
        s = pg.surfarray.make_surface(np.clip(a, 0, 255).astype(np.uint8))
        return pg.surfarray.array3d(pg.transform.smoothscale(s, (W, H))).astype(np.float32)

    def ignite(self, col_d, d):
        """Dark-phase glyphs turn ember colored as the front gets close (~0.2 s before burning)."""
        h = np.where(d < 0, np.exp(np.minimum(d, 0) / 0.065), 0.0)[..., None]
        return col_d + (IGNITE * 1.15 - col_d) * h * 0.9

    def scorch(self, bg, d):
        """Uncovered paper: a char band right behind the edge, then slowly cooling toast."""
        pos = d > 0
        ch = np.where(pos, np.exp(-np.maximum(d, 0) / 0.018), 0.0) * (0.35 + 0.65 * self.pores)
        bg = bg + (CHAR - bg) * ch[..., None] * 0.7
        to = np.where(pos, np.exp(-np.maximum(d, 0) / 0.55), 0.0)[..., None] * 0.55
        return bg * (1 - to * (1 - TOAST))

    def light(self, t, d):
        """Ember line (full res) + flame tongues (quarter res) -> light (W, H, 3)."""
        q = self.Q
        fl = np.repeat(np.repeat(self._flicker(t), q, 0), q, 1)
        bw = self.RIM * self.bead
        T = np.exp(-(d / bw) ** 2) * fl * np.clip(self.bead, 0.6, 1.1)
        rim = burn_ramp(np.clip(T, 0, 1)) * np.clip(T * 1.15, 0, 1)[..., None]
        halo = np.exp(-(d / 0.075) ** 2)[..., None] * np.array([150, 52, 16], np.float32) * 0.20
        out = rim + halo

        # flame tongues: drag the ember line up at quarter res, break it up with rising noise
        dq = t - self.tq
        Tq = np.exp(-(dq / (self.RIM * 1.3)) ** 2) * self._flicker(t * 1.3)
        Tq *= ssf((t - FLIP_START - 0.3) / 0.5)                            # no flames for the first 0.3 s
        if Tq.max() > 0.02:
            hq = Tq.shape[1]
            F = np.zeros_like(Tq)
            wob = (np.sin(np.arange(hq) * 0.21 + t * 4.0) * 1.2).astype(int)
            for i in range(1, self.FLAME_STEPS + 1):
                sh = np.roll(Tq, -wob[(i * 7) % hq] if i % 3 == 0 else 0, 0)
                F[:, :-i] += sh[:, i:] * self.FLAME_DECAY ** i
            off = int(t * 95) % hq                                   # noise flows up
            tg = self.tongue[:, off:off + hq]
            if tg.shape[1] < hq:
                tg = np.concatenate([tg, self.tongue[:, :hq - tg.shape[1]]], 1)
            F *= np.clip((tg - 0.50) * 2.6, 0, 1) * 0.38
            F = np.clip(F, 0, 1)
            fcol = burn_ramp(np.clip(F * 1.25, 0, 0.92)) * np.clip(F * 2.2, 0, 1)[..., None]
            out += self._up(fcol)
        return out

    def sparks(self, t, dt, screen, emit=True):
        rng = self.rng
        if emit:
            smp = np.stack([rng.integers(0, W, 5000), rng.integers(0, H, 5000)], 1)
            dd = t - self.tq[smp[:, 0] // self.Q, smp[:, 1] // self.Q]
            cand = smp[np.abs(dd) < 0.012]
            n = min(len(cand), int(rng.poisson(0.55)))
            if n:
                c = cand[:n].astype(np.float32)
                m = len(c)
                self.p = np.concatenate([self.p, c])
                self.v = np.concatenate([self.v, np.stack([rng.normal(0, 10, m),
                                                           -rng.uniform(25, 70, m)], 1).astype(np.float32)])
                self.age = np.concatenate([self.age, np.zeros(m, np.float32)])
                self.life = np.concatenate([self.life, rng.uniform(0.7, 1.7, m).astype(np.float32)])
                self.ph = np.concatenate([self.ph, rng.uniform(0, 6.28, m).astype(np.float32)])
                self.big = np.concatenate([self.big, rng.random(m) < 0.25])
        if not len(self.p):
            return
        # like incense: slight lift, drag, sway
        self.age += dt
        self.v[:, 0] += np.sin(self.age * 13.0 + self.ph) * 75 * dt       # ~2 Hz, a few px of sway
        self.v[:, 1] -= 8 * dt
        self.v *= (1 - 0.7 * dt)
        self.p += self.v * dt
        keep = self.age < self.life
        self.p, self.v, self.age, self.life, self.ph, self.big = (
            self.p[keep], self.v[keep], self.age[keep], self.life[keep], self.ph[keep], self.big[keep])
        if not len(self.p):
            return
        u = self.age / self.life
        tw = 0.75 + 0.25 * np.sin(self.age * 23 + self.ph * 3)               # twinkle
        lvl = np.clip((u * 9 + (1 - tw) * 3).astype(int), 0, 9)
        items = []
        for (x, y), (vx, vy), lv, b in zip(self.p, self.v, lvl, self.big):
            r = 3 if b else 2
            spr = self.spr[r]
            items.append((spr[lv], (int(x) - r, int(y) - r), None, pg.BLEND_ADD))
            for k in (1, 2):                                                 # short trail
                items.append((spr[min(9, lv + 2 * k + 1)],
                              (int(x - vx * 0.012 * k) - r, int(y - vy * 0.012 * k) - r), None, pg.BLEND_ADD))
        screen.blits(items, doreturn=False)

# --------------------------------------------------------------- overlay
class Overlay:
    def __init__(self):
        self.qf = font("GARAIT.TTF", 36)
        self.bf = font("GARA.TTF", 16)
        # seal: vermilion square, 武蔵 carved in white
        n = 92
        seal = np.zeros((n, n), np.float32)
        seal[4:-4, 4:-4] = 1
        kf = font("YuGothB.ttc", 38)
        txt = pg.Surface((n, n))
        for j, c in enumerate("武蔵"):
            g = kf.render(c, True, (255, 255, 255), (0, 0, 0))
            txt.blit(g, ((n - g.get_width()) // 2, 6 + j * 40))
        carve = pg.surfarray.array_red(txt).astype(np.float32) / 255
        rng = np.random.default_rng(5)
        wear = smooth_noise(n, n, 18, rng)
        ink = np.clip(seal - carve, 0, 1) * (wear > 0.18) * (0.82 + 0.18 * wear)
        rgb = np.zeros((n, n, 3), np.float32) + VERM_L
        s = pg.Surface((n, n), pg.SRCALPHA)
        pg.surfarray.blit_array(s, rgb.astype(np.uint8))
        pg.surfarray.pixels_alpha(s)[:] = (ink * 255).astype(np.uint8)
        self.seal = pg.transform.rotozoom(s, 3, 1.0)

    def backing(self, surf, x, y, img, a):
        """Soft paper strip so the words stay readable over the picture."""
        strip = pg.Surface((img.get_width() + 30, img.get_height() + 6), pg.SRCALPHA)
        strip.fill((236, 229, 211, int(215 * a)))
        surf.blit(strip, (x - 15, y - 3))

    def draw(self, surf, t, fp):
        sumi = tuple(int(c) for c in SUMI)
        for j, line in enumerate(QUOTE):
            a = ssf((t - QUOTE_T - 0.5 * j) / 0.8)
            if a <= 0.01:
                continue
            img = self.qf.render(line, True, sumi)
            img.set_alpha(int(235 * a))
            x, y = 230 - img.get_width() // 2, 120 + j * 48 + int(10 * (1 - a))
            self.backing(surf, x, y, img, a)
            surf.blit(img, (x, y))
        a = ssf((t - QUOTE_T - 1.1) / 0.8)
        if a > 0.01:
            img = self.bf.render(QUOTE_BY, True, (110, 98, 86))
            img.set_alpha(int(255 * a))
            x = 230 - img.get_width() // 2
            self.backing(surf, x, 230, img, a)
            surf.blit(img, (x, 230))
        u = (t - SEAL_T) / 0.28
        if u > 0:
            sc = 1 + 0.35 * (1 - ssf(u)) ** 2
            img = pg.transform.rotozoom(self.seal, 0, sc)
            img.set_alpha(int(255 * ssf(u * 1.5)))
            cx, cy = W - 130, H - 130
            surf.blit(img, (cx - img.get_width() // 2, cy - img.get_height() // 2))


# --------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=None, help="live window scale")
    ap.add_argument("--snap", help="save PNGs at these seconds and exit, e.g. 0,3,6,10,15")
    ap.add_argument("--out", default="snaps", help="output folder for --snap")
    ap.add_argument("--video", help="save as 60 fps mp4 (needs ffmpeg)")
    args = ap.parse_args()
    if os.name == "nt":                         # use the real screen resolution on Windows
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()

    offscreen = bool(args.snap or args.video)
    if offscreen:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pg.init()
    if not offscreen:
        info = pg.display.Info()
    pg.display.set_mode((1, 1))
    if not os.path.exists(SRC):
        raise SystemExit("vagabond.jpg not found next to vagabond.py, see the README")
    sc = Scene()
    print(f"ready in {sc.prep_time:.1f}s · {sc.gf.cols}x{sc.gf.rows} cells ({sc.gf.cw}x{sc.gf.ch} px) · "
          f"{sc.st.n_paths} paths · {len(sc.st.seg_start)} strokes · {int(sc.gf.kmask.sum())} kanji")
    canvas = pg.Surface((W, H))

    if args.snap:
        os.makedirs(args.out, exist_ok=True)
        times = sorted(float(s) for s in args.snap.split(","))
        for s in times:
            # short warm-up for the particles
            for tw in np.arange(max(0.0, s - 0.3), s, 1 / FPS):
                sc.render(float(tw), canvas)
            sc.render(s, canvas)
            p = os.path.join(args.out, f"vagabond_{s:05.2f}.png")
            pg.image.save(canvas, p)
            print("saved", p)
        return

    if args.video:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", args.video]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = int(T_END * FPS)
        t1 = time.perf_counter()
        for i in range(n):
            sc.render(i / FPS, canvas)
            proc.stdin.write(pg.image.tobytes(canvas, "RGB"))
            if i % 60 == 0:
                print(f"\r{i / FPS:5.1f}/{T_END}s", end="", flush=True)
        proc.stdin.close()
        proc.wait()
        print(f"\nwrote {args.video} ({time.perf_counter() - t1:.1f}s)")
        return

    win = pg.display.set_mode((0, 0), pg.FULLSCREEN)
    sw, sh = win.get_size()
    scale = min(sw / W, sh / H)                 # fit everything, crop nothing
    view = (int(W * scale), int(H * scale))
    corner = ((sw - view[0]) // 2, (sh - view[1]) // 2)
    pg.mouse.set_visible(False)
    pg.display.set_caption("vagabond")
    clock = pg.time.Clock()
    start = time.perf_counter()
    while True:
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN and e.key == pg.K_SPACE:
                start = time.perf_counter()
                sc.last_t = None
        t = time.perf_counter() - start
        if t > T_END + 1.0:
            start = time.perf_counter()
            sc.last_t = None
            continue
        sc.render(min(t, T_END), canvas)
        win.fill(canvas.get_at((2, 2)))         # side bars follow the background colour
        win.blit(pg.transform.smoothscale(canvas, view), corner)
        pg.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()