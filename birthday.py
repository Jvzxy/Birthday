"""birthday.py - a quiet birthday.  One guy, one candle, a dark kitchen, rain on the window.

    python main.py

Timeline of one loop (24 s):  he looks at the flame -> breathes in -> blows it out -> smoke,
darkness, a flash of lightning -> he says "Keep going" -> the trick candle relights itself.
The room is lit by the candle (warm, with falloff + flicker) and the cold light of the rain.
Everything is a pure function of t and repeats every `loop` seconds.
"""
import math

import numpy as np

from canvas import Canvas
from figure import BODY, COAT, HAT, SKIN, Geo, Person, pose_sit, smooth
from geometry import TAU, cloud, merge, unit_sphere

SPEECH = "Keep going"                          # what he says (change me!)
FLOOR = -3.4
WALL_Z = -7.0
TABLE_Y = FLOOR + 1.2
WIN = (-8.0, -3.0, -0.6, 3.7)                     # window on the back wall: x0, x1, y0, y1
GUY_X, GUY_Z = 2.45, 0.15                         # where his hips are
CAKE_X = 0.55
WICK = np.array([CAKE_X, TABLE_Y + 0.05 + 0.40 + 0.30 + 0.50, 0.0], np.float32)   # top of the candle
LOOP_KEYS_LEAN = [(0.0, 0.10), (0.27, 0.10), (0.33, -0.10), (0.355, 0.52), (0.40, 0.52),
                  (0.47, 0.12), (0.56, 0.20), (0.76, 0.20), (0.90, 0.10), (1.0, 0.10)]
COOL = np.array([0.55, 0.75, 1.00], np.float32)
WARM = np.array([1.00, 0.64, 0.32], np.float32)


def keyframe(u, keys):
    for (u0, v0), (u1, v1) in zip(keys, keys[1:]):
        if u <= u1:
            return v0 + (v1 - v0) * smooth((u - u0) / (u1 - u0))
    return keys[-1][1]


# ------------------------------------------------------------- primitives
def box(rng, ppu, c, size, col, spec=0.05, jitter=0.04, skip=()):
    w, h, d = size
    parts = []
    for ax, sg, area in ((0, 1, h * d), (0, -1, h * d), (1, 1, w * d), (1, -1, w * d), (2, 1, w * h), (2, -1, w * h)):
        if (ax, sg) in skip:
            continue
        n = max(6, int(area * ppu))
        p = (rng.random((n, 3)) - 0.5) * np.array(size)
        p[:, ax] = sg * 0.5 * size[ax]
        nrm = np.zeros((n, 3))
        nrm[:, ax] = sg
        col_v = np.asarray(col) * (1 - jitter + 2 * jitter * rng.random(n))[:, None]
        parts.append(cloud(p + np.asarray(c), nrm, col_v, spec=spec))
    return merge(parts)


def cyl(rng, ppu, c, r, h, col, spec=0.1, top=True, jitter=0.04):
    """Upright cylinder; c = centre of the base."""
    n = max(12, int(2 * math.pi * r * h * ppu))
    a, y = rng.uniform(0, TAU, n), rng.random(n) * h
    parts = [cloud(np.stack([c[0] + r * np.cos(a), c[1] + y, c[2] + r * np.sin(a)], -1),
                   np.stack([np.cos(a), np.zeros(n), np.sin(a)], -1),
                   np.asarray(col) * (1 - jitter + 2 * jitter * rng.random(n))[:, None], spec=spec)]
    if top:
        n = max(8, int(math.pi * r * r * ppu))
        a, rr = rng.uniform(0, TAU, n), r * np.sqrt(rng.random(n))
        parts.append(cloud(np.stack([c[0] + rr * np.cos(a), np.full(n, c[1] + h), c[2] + rr * np.sin(a)], -1),
                           np.tile([0.0, 1.0, 0.0], (n, 1)),
                           np.asarray(col) * (1 - jitter + 2 * jitter * rng.random(n))[:, None], spec=spec))
    return merge(parts)


def ball(rng, ppu, c, r, col, spec=0.3, amp=0.0):
    n = max(10, int(4 * math.pi * r * r * ppu))
    u = unit_sphere(rng, n)
    return cloud(np.asarray(c) + r * u, u, col, spec=spec, amp=amp, cyc=0, ph=math.pi / 2)


def panel(rng, ppu, x0, x1, y0, y1, z, ncols, nrows, col, seam=0.45, handles=True):
    """A flat front with door seams (darker lines) and small bright handles."""
    n = max(30, int((x1 - x0) * (y1 - y0) * ppu))
    x, y = rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)
    fx = ((x - x0) / (x1 - x0) * ncols) % 1.0
    fy = ((y - y0) / (y1 - y0) * nrows) % 1.0
    line = (fx < 0.03) | (fx > 0.97) | (fy < 0.03) | (fy > 0.97)
    c = np.asarray(col) * (0.97 + 0.06 * rng.random(n))[:, None] * np.where(line, seam, 1.0)[:, None]
    parts = [cloud(np.stack([x, y, np.full(n, z)], -1), np.tile([0.0, 0.0, 1.0], (n, 1)), c, spec=0.1)]
    if handles:
        for i in range(ncols):
            for j in range(nrows):
                hx = x0 + (i + (0.86 if i % 2 == 0 else 0.14)) * (x1 - x0) / ncols
                hy = y0 + (j + 0.5) * (y1 - y0) / nrows
                parts.append(ball(rng, ppu, (hx, hy, z + 0.04), 0.05, (0.7, 0.7, 0.75), 0.6))
    return merge(parts)


# -------------------------------------------------------------------- room
def make_wall(rng, ppu):
    x0, x1, y1 = -12.0, 12.0, 7.0
    n = int((x1 - x0) * (y1 - FLOOR) * ppu)
    x, y = rng.uniform(x0, x1, n), rng.uniform(FLOOR, y1, n)
    keep = ~((x > WIN[0]) & (x < WIN[1]) & (y > WIN[2]) & (y < WIN[3]))
    x, y = x[keep], y[keep]
    n = len(x)
    col = np.array([0.22, 0.28, 0.35]) * (0.97 + 0.06 * rng.random(n))[:, None]
    tile = (x > 0.2) & (y > -1.93) & (y < 1.9)                           # tiled backsplash
    fx, fy = (x / 0.55) % 1.0, (y / 0.55) % 1.0
    grout = (fx < 0.07) | (fy < 0.07)
    col = np.where(tile[:, None], np.array([0.34, 0.43, 0.50]) * np.where(grout, 0.55, 1.0)[:, None]
                   * (0.97 + 0.06 * rng.random(n))[:, None], col)
    nrm = np.tile([0.0, 0.0, 1.0], (n, 1))
    return cloud(np.stack([x, y, np.full(n, WALL_Z)], -1), nrm, col, spec=0.03)


def make_floor(rng, n):
    x, z = rng.uniform(-12, 12, n), rng.uniform(WALL_Z, 5.6, n)
    plank = np.floor((z - WALL_Z) / 0.5)
    seam = ((z - WALL_Z) / 0.5) % 1.0 < 0.07
    tone = (0.75 + 0.5 * ((np.sin(plank * 12.9898) * 43758.5453) % 1.0))
    col = np.array([0.40, 0.26, 0.16]) * ((0.9 + 0.2 * tone) * np.where(seam, 0.55, 1.0))[:, None]
    nrm = np.tile([0.0, 1.0, 0.0], (n, 1))
    return cloud(np.stack([x, np.full(n, FLOOR), z], -1), nrm, col, spec=0.12)


def make_rug(rng, ppu):
    x0, x1, z0, z1 = -3.4, 3.9, -2.0, 2.4
    n = int((x1 - x0) * (z1 - z0) * ppu * 0.6)
    x, z = rng.uniform(x0, x1, n), rng.uniform(z0, z1, n)
    edge = np.minimum.reduce([x - x0, x1 - x, z - z0, z1 - z])
    col = np.where((edge < 0.18) | ((edge > 0.3) & (edge < 0.4)), 1, 0)[:, None] * np.array([0.42, 0.32, 0.20]) \
        + np.where((edge < 0.18) | ((edge > 0.3) & (edge < 0.4)), 0, 1)[:, None] * np.array([0.24, 0.07, 0.10])
    col = col * (0.95 + 0.1 * rng.random(n))[:, None]
    return cloud(np.stack([x, np.full(n, FLOOR + 0.02), z], -1), np.tile([0.0, 1.0, 0.0], (n, 1)), col, spec=0.02)


def make_window(rng, ppu):
    x0, x1, y0, y1 = WIN
    fr = (0.70, 0.74, 0.80)
    t, dep = 0.22, 0.3
    parts = [box(rng, ppu, ((x0 + x1) / 2, y1 + t / 2, WALL_Z + dep / 2), (x1 - x0 + 2 * t, t, dep), fr, 0.2),
             box(rng, ppu, ((x0 + x1) / 2, y0 - t / 2, WALL_Z + dep / 2), (x1 - x0 + 2 * t, t, dep), fr, 0.2),
             box(rng, ppu, (x0 - t / 2, (y0 + y1) / 2, WALL_Z + dep / 2), (t, y1 - y0, dep), fr, 0.2),
             box(rng, ppu, (x1 + t / 2, (y0 + y1) / 2, WALL_Z + dep / 2), (t, y1 - y0, dep), fr, 0.2),
             box(rng, ppu, ((x0 + x1) / 2, (y0 + y1) / 2, WALL_Z + dep / 2 - 0.05), (0.14, y1 - y0, 0.14), fr, 0.2),
             box(rng, ppu, ((x0 + x1) / 2, (y0 + y1) / 2 + 0.3, WALL_Z + dep / 2 - 0.05), (x1 - x0, 0.14, 0.14), fr, 0.2),
             box(rng, ppu, ((x0 + x1) / 2, y0 - t - 0.06, WALL_Z + 0.35), (x1 - x0 + 0.9, 0.12, 0.7), fr, 0.2)]   # sill
    return merge(parts)


def make_kitchen(rng, ppu):
    wood, steel = (0.52, 0.33, 0.21), (0.62, 0.66, 0.72)
    top = -1.93
    parts = [
        panel(rng, ppu, 0.4, 8.4, FLOOR, top - 0.05, -5.6, 6, 1, wood),                         # base cabinets
        box(rng, ppu, (4.4, top - 0.025, -6.25), (8.1, 0.1, 1.5), (0.55, 0.57, 0.62), 0.3),     # worktop
        panel(rng, ppu, 0.8, 8.0, 1.9, 4.7, -6.55, 5, 1, wood),                                  # wall cabinets
        panel(rng, ppu, 8.6, 11.4, FLOOR, 3.0, -5.7, 1, 2, steel, seam=0.35, handles=False),     # fridge
        box(rng, ppu, (8.75, 0.5, -5.62), (0.08, 2.2, 0.1), (0.7, 0.7, 0.75), 0.5),              # fridge handles
        box(rng, ppu, (8.75, -1.9, -5.62), (0.08, 1.0, 0.1), (0.7, 0.7, 0.75), 0.5),
        box(rng, ppu, (5.9, top + 0.5, -6.35), (2.0, 1.0, 0.8), (0.34, 0.36, 0.42), 0.2),        # microwave
        box(rng, ppu, (5.9, top + 0.5, -5.93), (1.7, 0.75, 0.04), (0.14, 0.15, 0.19), 0.3),
        box(rng, ppu, (2.5, top + 0.06, -6.2), (2.4, 0.12, 1.3), (0.26, 0.27, 0.30), 0.3),       # hob
    ]
    for bx in (1.8, 3.2):                                                                          # burners
        for bz in (-6.55, -5.85):
            parts.append(cyl(rng, ppu, (bx, top + 0.12, bz), 0.28, 0.02, (0.05, 0.05, 0.06), 0.1))
    kettle = [cyl(rng, ppu, (2.5, top + 0.12, -6.4), 0.34, 0.5, steel, 0.6),
              ball(rng, ppu, (2.5, top + 0.66, -6.4), 0.12, steel, 0.6),
              box(rng, ppu, (2.9, top + 0.55, -6.4), (0.4, 0.07, 0.07), steel, 0.6)]
    mug = cyl(rng, ppu, (4.3, top, -5.95), 0.2, 0.3, (0.85, 0.85, 0.88), 0.3)
    return merge(parts + kettle + [mug])


def make_furniture(rng, ppu):
    wood, dark = (0.55, 0.36, 0.22), (0.44, 0.29, 0.18)
    parts = [box(rng, ppu, (0.25, TABLE_Y - 0.05, 0.0), (3.4, 0.1, 1.7), wood, 0.2)]               # table top
    for lx in (-1.3, 1.8):
        for lz in (-0.7, 0.7):
            parts.append(box(rng, ppu, (lx, FLOOR + (TABLE_Y - 0.1 - FLOOR) / 2, lz),
                             (0.14, TABLE_Y - 0.1 - FLOOR, 0.14), dark, 0.1))
    for cx, back in ((GUY_X + 0.1, 1), (-2.35, -1)):                                               # two chairs
        parts.append(box(rng, ppu, (cx, FLOOR + 0.55, GUY_Z if back > 0 else 0.1), (0.95, 0.08, 0.95), dark, 0.1))
        parts.append(box(rng, ppu, (cx + back * 0.43, FLOOR + 1.15, GUY_Z if back > 0 else 0.1), (0.08, 1.2, 0.95), dark, 0.1))
        for lx in (-0.38, 0.38):
            for lz in (-0.38, 0.38):
                parts.append(box(rng, ppu, (cx + lx, FLOOR + 0.26, (GUY_Z if back > 0 else 0.1) + lz), (0.07, 0.52, 0.07), dark, 0.1))
    # the empty place setting
    parts.append(cyl(rng, ppu, (-0.85, TABLE_Y, 0.1), 0.42, 0.03, (0.80, 0.80, 0.84), 0.4))
    parts.append(box(rng, ppu, (-1.0, TABLE_Y + 0.02, 0.62), (0.5, 0.03, 0.06), (0.7, 0.7, 0.75), 0.5))
    # pendant lamp, switched off
    parts.append(box(rng, ppu, (0.25, 5.0, 0.0), (0.04, 4.6, 0.04), (0.1, 0.1, 0.12), 0.1))
    n = max(60, int(math.pi * 0.9 * 1.0 * ppu))
    s, a = np.sqrt(rng.random(n)), rng.uniform(0, TAU, n)
    r = 0.95 * s
    parts.append(cloud(np.stack([0.25 + r * np.cos(a), 3.0 - 0.9 * s + 0.9, r * np.sin(a)], -1),
                       np.stack([np.cos(a), np.full(n, 0.9), np.sin(a)], -1), np.array([0.11, 0.13, 0.17]), spec=0.3))
    parts.append(ball(rng, ppu, (0.25, 2.35, 0.0), 0.16, (0.45, 0.45, 0.4), 0.5))
    return merge(parts)


def make_cake(rng, ppu):
    y0 = TABLE_Y
    cream, pink = np.array([0.96, 0.86, 0.78]), np.array([0.95, 0.55, 0.65])
    parts = [cyl(rng, ppu, (CAKE_X, y0, 0.0), 0.92, 0.04, (0.86, 0.86, 0.9), 0.4),                 # plate
             cyl(rng, ppu, (CAKE_X, y0 + 0.04, 0.0), 0.68, 0.40, pink, 0.25),
             cyl(rng, ppu, (CAKE_X, y0 + 0.44, 0.0), 0.47, 0.30, cream, 0.25)]
    for i in range(14):                                                                           # frosting drips
        a = i * TAU / 14
        parts.append(ball(rng, ppu, (CAKE_X + 0.68 * math.cos(a), y0 + 0.40, 0.68 * math.sin(a)), 0.07, cream, 0.3))
    for i in range(8):                                                                            # strawberries
        a = i * TAU / 8 + 0.2
        parts.append(ball(rng, ppu, (CAKE_X + 0.36 * math.cos(a), y0 + 0.78, 0.36 * math.sin(a)), 0.085, (0.85, 0.08, 0.14), 0.5))
    candle_y = y0 + 0.74
    for k in range(10):                                                                           # striped candle
        parts.append(cyl(rng, ppu * 1.6, (CAKE_X, candle_y + k * 0.05, 0.0), 0.045, 0.05,
                         (0.95, 0.95, 0.98) if k % 2 == 0 else (0.35, 0.55, 0.95), 0.3, top=(k == 9)))
    return merge(parts)


# ------------------------------------------------------------------- guy
def make_guy(rng, ppu):
    spec = dict(h=1.87, off=(0, 0), role="idle", coat=9, pants=0, skin=1, hair=0, hat=None, long=False, scarf=9)
    p = Person(rng, ppu, spec)
    s = p.s
    g = Geo(rng, ppu * s * s)
    hc = np.array([0.005, 0.935, 0.0], np.float32)
    base = hc + np.array([-0.01, 0.045, 0.0], np.float32)
    apex = base + np.array([-0.03, 0.21, 0.0], np.float32)
    g.cone(base, apex, 0.07, lambda t: np.where(np.floor(t * 7) % 2 == 0, HAT, 7), BODY)       # paper party hat
    g.ellipsoid(apex, (0.026,) * 3, 7, BODY)
    pts, nrm = np.concatenate(g.pts), np.concatenate(g.nrm)
    mat, part = np.concatenate(g.mat).astype(int), np.concatenate(g.part).astype(int)
    stripe = np.where(mat[:, None] == HAT, np.array([1.0, 0.35, 0.62]), np.array([1.0, 0.88, 0.35])).astype(np.float32)
    p.col = np.concatenate([p.col, stripe * (0.9 + 0.2 * rng.random(len(pts)))[:, None]]).astype(np.float32)
    p.spec = np.concatenate([p.spec, np.full(len(pts), 0.1, np.float32)])
    p.pts, p.nrm = np.concatenate([p.pts, pts]), np.concatenate([p.nrm, nrm])
    p.mat, p.part = np.concatenate([p.mat, mat]), np.concatenate([p.part, part])
    hood = np.array([0.34, 0.38, 0.55], np.float32)                                              # slate hoodie
    m = p.mat == COAT
    p.col[m] = hood * (0.9 + 0.2 * rng.random(int(m.sum())))[:, None]
    return p


# ------------------------------------------------------------------ flame
class Flame:
    def __init__(self, rng, n=300):
        s = rng.random(n).astype(np.float32)
        a = rng.uniform(0, TAU, n).astype(np.float32)
        r = 0.075 * np.sin(np.pi * s ** 0.6) ** 0.9
        self.s, self.a, self.r = s, a, r
        lo, mid, hi = np.array([0.55, 0.65, 1.0]), np.array([1.0, 0.92, 0.55]), np.array([1.0, 0.50, 0.12])
        k = s[:, None]
        self.col = np.where(k < 0.25, lo + (mid - lo) * (k / 0.25),
                            mid + (hi - mid) * np.clip((k - 0.25) / 0.75, 0, 1)).astype(np.float32)

    def points(self, wick, f, bend, t, loop):
        if f < 0.03:
            return None
        H = 0.36 * f
        s = self.s
        flick = 0.03 * np.sin(TAU * 157 * t / loop + s * 4) + 0.02 * np.sin(TAU * 233 * t / loop + s * 7)
        x = self.r * f ** 0.5 * np.cos(self.a) + (flick - bend * 0.55) * s ** 1.5
        y = s * H * (1 - 0.25 * bend * s)
        z = self.r * f ** 0.5 * np.sin(self.a)
        pos = np.stack([x, y, z], -1) + wick
        nrm = np.stack([np.cos(self.a), np.full(len(s), 0.3), np.sin(self.a)], -1)
        return pos.astype(np.float32), nrm.astype(np.float32), self.col, float(H)


# ---------------------------------------------------------------- renderer
class BirthdayRenderer(Canvas):
    def __init__(self, width, height, font_size=None, font_path=None, seed=7,
                 caption="@yourname.ascii", loop=24.0, shift=0.0, hud=True, tilt=0.10, **_):
        self._setup_canvas(width, height, font_size, font_path, loop, caption, hud, tilt)
        self.cam = 26.0
        self.Mt = self._matrix(0.0)
        self.scale_r = self.rows / 7.4
        self.scale_c = self.scale_r * self.ch / self.cw
        self.cx, self.cy = self.cols * (0.5 + shift), self.rows * 0.47
        self.ramp_soft = np.array([self.cmap[c] for c in ".:-=+*#"])                 # coarse steps = calm walls
        self.ramp_cake = np.array([self.cmap[c] for c in ".:-=+*#%@"])
        self.ramp_guy = np.array([self.cmap[c] for c in ":;+=ox*#%&8B@"])

        rng = np.random.default_rng(seed)
        ppu = 3.0 * self.scale_r * self.scale_c
        room = [make_wall(rng, ppu * 0.55), make_floor(rng, 7000), make_rug(rng, ppu), make_window(rng, ppu),
                make_kitchen(rng, ppu), make_furniture(rng, ppu)]
        cake = make_cake(rng, ppu)
        self.n_room = sum(len(c["pos"]) for c in room)
        self.S = merge(room + [cake])
        self.S_pos = self.S["pos"] @ self.Mt.T
        self.S_nrm = self.S["nrm"] @ self.Mt.T
        self.S_face = self.S_nrm[:, 2] > -0.3

        self.guy = make_guy(rng, 4.0 * self.scale_r * self.scale_c)
        self.guy_base = np.array([GUY_X, FLOOR - 0.224 * self.guy.s, GUY_Z], np.float32)
        self.guy_head = (self.guy.mat == SKIN) & (self.guy.part == BODY)
        self.flame = Flame(rng)
        self.dither = np.random.default_rng(seed + 2).random((self.rows, self.cols, 3)).astype(np.float32)
        h = np.array([0.0, 0.3, 1.0], np.float32)
        self.half = h / np.linalg.norm(h)
        w = np.array([-0.7, 0.25, -0.65], np.float32)
        self.win_dir = w / np.linalg.norm(w)

        # rain: coordinates in "window units" so it fits any screen
        self.rect0 = self._window_rect(0.0)
        H, W = self.rect0[2] - self.rect0[0], self.rect0[3] - self.rect0[1]
        self.Hw, self.Ww = max(H, 4), max(W, 4)
        n = 170
        self.r_u, self.r_v = rng.random(n), rng.random(n)
        self.r_layer = rng.choice(3, n, p=[0.45, 0.33, 0.22])
        self.r_k = np.array([14, 18, 24])[self.r_layer]
        self.r_m = np.maximum(1, np.round(0.85 * self.r_k * self.Hw / self.Ww)).astype(int)
        self.r_len = np.array([2, 3, 4])[self.r_layer]
        nb = 26
        self.b_u, self.b_v = rng.random(nb), 0.58 + 0.38 * rng.random(nb)
        self.b_col = np.array([(255, 190, 90), (120, 210, 255), (255, 120, 170), (255, 230, 150)])[rng.integers(0, 4, nb)]
        self.b_m, self.b_ph = rng.integers(1, 5, nb), rng.uniform(0, TAU, nb)
        self.b_big = rng.random(nb) < 0.4
        nd = 10
        self.d_u, self.d_v = rng.random(nd), rng.random(nd)
        self.d_k = rng.integers(1, 3, nd)

    # --------------------------------------------------------- timeline
    def state(self, u):
        if u < 0.355:
            f = 1.0
        elif u < 0.388:
            f = 1 - smooth((u - 0.355) / 0.033)
        elif u < 0.80:
            f = 0.0
        elif u < 0.88:
            f = smooth((u - 0.80) / 0.08)
        else:
            f = 1.0
        bend = smooth((u - 0.338) / 0.02) * (1 - smooth((u - 0.384) / 0.012))
        flash = sum(math.exp(-((u - c) / w) ** 2) * a for c, w, a in ((0.490, 0.0055, 1.0), (0.505, 0.009, 0.6)))
        return dict(f=f, bend=bend, lean=keyframe(u, LOOP_KEYS_LEAN), flash=flash,
                    puff=smooth((u - 0.34) / 0.01) * (1 - smooth((u - 0.385) / 0.01)),
                    smoke=(u - 0.388) * self.loop if 0.388 <= u < 0.62 else None,
                    spark=(u - 0.80) * self.loop if 0.80 <= u < 0.835 else None,
                    typed=float(np.clip((u - 0.46) / 0.10, 0, 1)),
                    alpha=1.0 - smooth((u - 0.72) / 0.06) if u > 0.46 else 0.0)

    # ------------------------------------------------------------ pieces
    def _window_rect(self, dx):
        corners = np.array([[WIN[0], WIN[3], WALL_Z], [WIN[1], WIN[2], WALL_Z]], np.float32)
        r, c = self._project((corners - np.array([dx, 0, 0], np.float32)) @ self.Mt.T)
        return int(r[0]), int(c[0]), int(r[1]), int(c[1])

    def _outside(self, ci, cc, t, rect, flash):
        r0, c0, r1, c1 = rect
        H, W = self.Hw, self.Ww
        g = 1.0 + 2.5 * flash
        L = self.loop

        def put_cell(rr, c_, glyph, color):
            ok = (rr >= max(r0, 0)) & (rr < min(r0 + H, self.rows)) & (c_ >= max(c0, 0)) & (c_ < min(c0 + W, self.cols))
            if ok.any():
                ci[rr[ok], c_[ok]] = self.cmap[glyph]
                col = np.asarray(color, np.float32)
                cc[rr[ok], c_[ok]] = col[ok] if col.ndim == 2 else col

        # the pane glows faintly with city light
        rr, c_ = np.mgrid[0:H, 0:W]
        glow = np.array([34, 50, 84], np.float32)[None, None, :] * (0.35 + 0.65 * rr[..., None] / H) * g
        ok = (r0 + rr >= 0) & (r0 + rr < self.rows) & (c0 + c_ >= 0) & (c0 + c_ < self.cols)
        ci[(r0 + rr)[ok], (c0 + c_)[ok]] = self.cmap["."]
        cc[(r0 + rr)[ok], (c0 + c_)[ok]] = glow[ok]
        # distant city lights, out of focus
        tw = 0.55 + 0.45 * np.sin(TAU * self.b_m * t / L + self.b_ph)
        br, bc = (r0 + self.b_v * H).astype(int), (c0 + self.b_u * W).astype(int)
        for big, glyph in ((True, "O"), (False, "o")):
            m = self.b_big == big
            put_cell(br[m], bc[m], glyph, self.b_col[m] * (0.5 * tw[m, None] * (1 + 0.6 * flash)))
        # falling rain
        for layer, bright in ((0, 0.30), (1, 0.55), (2, 0.95)):
            m = self.r_layer == layer
            k, mm, ln = self.r_k[m][0], self.r_m[m][0], self.r_len[m][0]
            ycum = k * H * t / L
            slant = mm * W / (k * H)
            y = (self.r_v[m] * H + ycum) % H
            x = (self.r_u[m] * W - slant * ycum) % W
            for j in range(ln):
                yy = (y - j) % H
                xx = (x + slant * j) % W
                put_cell((r0 + yy).astype(int), (c0 + xx).astype(int), "/" if slant > 0.35 else "|",
                         np.array([120, 150, 205], np.float32) * bright * g * (1 - 0.22 * j))
        # drops creeping down the glass
        yd = (self.d_v * H + self.d_k * H * 0.5 * t / L * 2) % H
        xd = (self.d_u * W).astype(int)
        for j in range(4):
            put_cell((r0 + (yd - j) % H).astype(int), c0 + xd, "." if j == 0 else ":" if j == 1 else "'",
                     np.array([160, 185, 225], np.float32) * (0.9 - 0.2 * j) * g)

    def _paint_bd(self, ci, cc, r, c, P, N, spec, e, base, ramp, gb, st, fill=0.0):
        if len(r) == 0:
            return
        d = self.Lc - P
        dist2 = (d * d).sum(1) + 0.15
        ldir = d / np.sqrt(dist2)[:, None]
        diff = np.clip(0.10 + 0.90 * (N * ldir).sum(1), 0, 1)
        warm = diff / (1.0 + 0.07 * dist2) * self.F * 3.4
        cool = (0.20 + fill + 0.30 * np.clip(N @ self.win_dir, 0, 1)) * (1 + 2.3 * st["flash"])
        light = cool[:, None] * COOL + warm[:, None] * WARM
        sp = np.clip(N @ self.half, 0, 1) ** 30 * np.maximum(spec, 0) * warm
        color = base * light + e[:, None] * (0.55 * base + 0.2) + sp[:, None] * 0.5
        color = np.clip(color, 0, 1)
        luma = color @ np.array([0.30, 0.59, 0.11], np.float32)
        lum = np.clip(luma * 1.7 + gb, 0, 1)
        ci[r, c] = ramp[(lum * (len(ramp) - 1)).astype(int)]
        cc[r, c] = color * 255

    def _overlays(self, ci, cc, t, st, dx, mouth, head_rc):
        """Breath, smoke, ember, spark, the microwave clock and the speech bubble."""
        put = self._put_factory(ci, cc)
        off = np.array([dx, 0, 0], np.float32)

        def pj(p):
            r, c = self._project((np.asarray(p, np.float32).reshape(-1, 3) @ self.Mt.T) - off)
            return r, c

        if st["puff"] > 0.05:                                         # his breath, towards the flame
            for j in range(9):
                q = ((j + 0.5) / 9 + 0.05 * math.sin(TAU * 5 * t / self.loop)) % 1.0
                p = mouth + (self.wick_now - mouth) * q + np.array([0, 0.06 * math.sin(q * 9 + TAU * 100 * t / self.loop), 0], np.float32)
                r, c = pj(p)
                put(r, c, "-~="[j % 3], np.array([200, 215, 245], np.float32) * st["puff"] * (0.5 + 0.5 * q))
        if st["smoke"] is not None:
            tt = st["smoke"]
            for j in range(16):
                age = tt - j * 0.14
                if age < 0:
                    continue
                y = 0.7 * age ** 0.9
                x = 0.16 * math.sin(age * 3.1 + j) * min(1.0, age) + 0.04 * age
                a = max(0.0, 1 - age / 4.5) * (1 - 0.5 * j / 16)
                r, c = pj(WICK + np.array([x, y, 0.0], np.float32))
                put(r, c, "~s)("[j % 4], np.array([150, 158, 175], np.float32) * a)
            if tt < 0.9:
                r, c = pj(WICK)
                put(r, c, ".", np.array([255, 90, 40], np.float32) * (1 - tt / 0.9))
        if st["spark"] is not None:
            r, c = pj(WICK)
            k = 1 - st["spark"] / (0.035 * self.loop)
            put(r, c, "*", np.array([255, 245, 210], np.float32) * k)
            for dr, dc, g in ((-1, 0, "|"), (1, 0, "|"), (0, -2, "-"), (0, 2, "-")):
                put(r + dr, c + dc, g, np.array([255, 220, 150], np.float32) * k * 0.8)
        # the clock on the microwave: it is midnight, of course
        r, c = pj([6.55, -1.27, WALL_Z + 1.12])
        colon = ":" if int(t % self.loop) % 2 == 0 else " "
        self._text(ci, cc, int(r[0]), int(c[0]) - 2, "00" + colon + "00", np.array([70, 235, 130], np.float32))
        # speech bubble
        if st["alpha"] > 0.02 and head_rc is not None:
            self._bubble_bd(ci, cc, head_rc[0], head_rc[1], st)

    def _bubble_bd(self, ci, cc, hr, hc, st):
        text = SPEECH
        n = int(round(st["typed"] * len(text)))
        shown = text[:n]
        cursor = "_" if (n < len(text) or int(st["typed"] * 997) % 2 == 0) and st["typed"] < 1.0 else ""
        box_w = len(text) + 6
        r0 = max(1, hr - 10)
        steps = max(2, hr - 2 - (r0 + 3))
        start = hc - 2 - 2 * steps
        c0 = start - (box_w - 3)
        a = st["alpha"]
        col = np.array([235, 225, 200], np.float32) * a
        edge = np.array([170, 175, 195], np.float32) * a
        r1, c1 = r0 + 3, c0 + box_w
        ci[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = 0                      # clear the bubble's inside
        self._text(ci, cc, r0, c0, "." + "-" * (box_w - 2) + ".", edge)
        self._text(ci, cc, r0 + 1, c0, "|" + " " * (box_w - 2) + "|", edge)
        self._text(ci, cc, r0 + 2, c0, "|" + " " * (box_w - 2) + "|", edge)
        self._text(ci, cc, r0 + 3, c0, "'" + "-" * (box_w - 2) + "'", edge)
        self._text(ci, cc, r0 + 1, c0 + 3, (shown + cursor).ljust(len(text)), col)
        for i in range(steps):
            self._text(ci, cc, r0 + 4 + i, start + 2 * i, "\\", edge)

    def _hud_bd(self, ci, cc, t, st):
        dim = (95, 105, 125)
        left, r0 = 4, 3
        lit = 1 if st["f"] > 0.1 else 0
        self._text(ci, cc, r0, left, self.caption, (150, 162, 190))
        self._text(ci, cc, r0 + 2, left, f"candles lit {lit}/1", dim)
        self._text(ci, cc, r0 + 3, left, "guests 1", dim)
        self._text(ci, cc, r0 + 4, left, "rain 100%", dim)
        self._text(ci, cc, r0 + 5, left, "mood: keep going", dim)
        timer = f"t {t % self.loop:05.2f}s"
        c = self.cols - len(timer) - 4
        self._text(ci, cc, 3, c, timer, (150, 162, 190))
        self._text(ci, cc, 3, c - 2, "*", (235, 70, 70) if int(t * 2) % 2 == 0 else (110, 40, 40))

    # ----------------------------------------------------------------- frame
    def cells(self, t):
        ci = np.zeros((self.rows, self.cols), np.int32)
        cc = np.zeros((self.rows, self.cols, 3), np.float32)
        u = (t % self.loop) / self.loop
        st = self.state(u)
        dx = 0.22 * math.sin(TAU * t / self.loop)
        off = np.array([dx, 0, 0], np.float32)
        self._outside(ci, cc, t, self._window_rect(dx), st["flash"])

        # the guy, the flame
        gp, gn = pose_sit(self.guy, self.guy_base, math.pi, st["lean"], th=math.pi / 2, kn=-math.pi / 2, au=0.55, af=0.95)
        gp, gn = gp @ self.Mt.T - off, gn @ self.Mt.T
        fl = self.flame.points(WICK, st["f"], st["bend"], t, self.loop)
        if fl is not None:
            fp, fn, fcol, H = fl
            fp, fn = fp @ self.Mt.T - off, fn @ self.Mt.T
            self.wick_now = WICK + np.array([-st["bend"] * 0.25, H * 0.5, 0], np.float32)
        else:
            fp = fn = np.zeros((0, 3), np.float32)
            fcol = np.zeros((0, 3), np.float32)
            self.wick_now = WICK.copy()
        flick = 1 + 0.07 * math.sin(TAU * 157 * t / self.loop) + 0.05 * math.sin(TAU * 233 * t / self.loop + 1.0)
        ember = 0.10 * math.exp(-st["smoke"] / 0.7) if st["smoke"] is not None else 0.0
        self.F = st["f"] * flick + ember
        self.Lc = (self.wick_now @ self.Mt.T - off).astype(np.float32)

        Ns, Ng = len(self.S_pos), len(gp)
        pos = np.concatenate([self.S_pos - off, gp, fp])
        facing = np.concatenate([self.S_face, gn[:, 2] > -0.3, np.ones(len(fp), bool)])
        row, col = self._project(pos)
        ok = facing & (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        ids = np.nonzero(ok)[0]
        cell = row[ids] * self.cols + col[ids]
        z = pos[ids, 2].astype(np.float64)
        order = np.argsort(cell + (z.max() - z) / (z.max() - z.min() + 1e-6) * 0.999)
        cs = cell[order]
        first = np.ones(len(cs), bool)
        first[1:] = cs[1:] != cs[:-1]
        sel = ids[order[first]]

        S = self.S
        i = sel[sel < Ns]
        room = i < self.n_room
        for m, ramp, gb in ((room, self.ramp_soft, 0.05), (~room, self.ramp_cake, 0.04)):
            k = i[m]
            self._paint_bd(ci, cc, row[k], col[k], pos[k], self.S_nrm[k], S["spec"][k], np.zeros(len(k), np.float32),
                           S["col"][k], ramp, gb, st)
        i = sel[(sel >= Ns) & (sel < Ns + Ng)]
        j = i - Ns
        G = self.guy
        self._paint_bd(ci, cc, row[i], col[i], pos[i], gn[j], G.spec[j], np.zeros(len(j), np.float32), G.col[j],
                       self.ramp_guy, 0.16, st, fill=0.30)
        i = sel[sel >= Ns + Ng]
        j = i - Ns - Ng
        if len(i):
            self._paint_bd(ci, cc, row[i], col[i], pos[i], fn[j], np.zeros(len(j), np.float32), np.ones(len(j), np.float32),
                           fcol[j], self.ramp_cake, 0.5, st)

        hp = gp[self.guy_head].mean(axis=0) + off
        hp_world = hp @ np.linalg.inv(self.Mt.T)                          # back to world space for the mouth
        mouth = (hp_world + np.array([-0.07, -0.03, 0.0], np.float32) * self.guy.s).astype(np.float32)
        hr, hc = self._project((hp)[None, :] - off)
        self._overlays(ci, cc, t, st, dx, mouth, (int(hr[0]), int(hc[0])))
        if self.hud_on:
            self._hud_bd(ci, cc, t, st)
        return ci, cc
