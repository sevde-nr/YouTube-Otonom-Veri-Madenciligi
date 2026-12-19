"""Procedural animation engine: physically consistent geometry and lighting rendered with NumPy + FFmpeg.

For scenes where the geometry IS the explanation (orbits, phases, eclipses, rotation, signal travel), an
image/video diffusion model can invent wrong physics (e.g. a 'new moon' that looks like a solar eclipse).
This engine renders the scene from a small spec instead. Every frame is drawn from the scene state at that
time: objects really move, light directions stay consistent and the terminator follows the geometry.
It is NOT a zoom or pan over a still image.

Templates are generic (not Space-only): lit sphere, orbit system (planet or star at the centre, optional
shadow cone and 'view from the centre' inset), phase/rotation view of a body, expanding signal fronts.
No text or labels are drawn. The lower third stays free for captions. CPU only (no VRAM).

Usage: python src/29_procedural_engine.py --spec '{"template": "phase_view", ...}' --out preview.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

PALETTES = {
    # top colour, bottom colour, two nebula tints (0-1 RGB). Never plain black.
    'indigo': ((0.05, 0.06, 0.16), (0.10, 0.07, 0.20), (0.30, 0.20, 0.55), (0.10, 0.30, 0.55)),
    'teal': ((0.03, 0.10, 0.14), (0.05, 0.14, 0.20), (0.10, 0.45, 0.50), (0.25, 0.25, 0.55)),
    'dawn': ((0.10, 0.07, 0.16), (0.22, 0.10, 0.14), (0.65, 0.35, 0.20), (0.35, 0.20, 0.50)),
    'violet': ((0.08, 0.04, 0.14), (0.14, 0.06, 0.18), (0.55, 0.20, 0.55), (0.20, 0.15, 0.50)),
    'ember': ((0.10, 0.04, 0.05), (0.16, 0.06, 0.08), (0.55, 0.18, 0.12), (0.30, 0.12, 0.35)),
}
# One large soft light lobe per palette (x, y, width, height as frame fractions; strength). Different palettes
# put their brightest area in different places, so scenes do not share one dark layout. Lower third stays dark.
LOBES = {
    'indigo': (0.15, 0.10, 0.55, 0.30, 0.22),
    'teal': (0.90, 0.20, 0.50, 0.35, 0.26),
    'dawn': (0.50, -0.05, 0.90, 0.30, 0.34),
    'violet': (0.75, 0.55, 0.45, 0.25, 0.20),
    'ember': (0.05, 0.40, 0.50, 0.40, 0.30),
}
BODIES = {
    'moon': {'albedo': (0.86, 0.84, 0.80), 'texture': 'moon', 'night': (0.09, 0.10, 0.13)},
    'earth': {'albedo': (0.20, 0.42, 0.85), 'texture': 'earth', 'night': (0.02, 0.03, 0.07), 'atmosphere': (0.35, 0.60, 1.0)},
    'sun': {'emissive': (1.0, 0.86, 0.55)},
    'satellite': {'albedo': (0.85, 0.85, 0.9), 'texture': None, 'night': (0.06, 0.06, 0.08)},
}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# Optional surface detail (quality profile): an equirectangular relief map (maria, craters, roughness) built once
# per body kind and sampled in body coordinates, so it rotates with the body. Off = baseline look.
DETAIL = {'enabled': False}
_MAPS = {}
MAP_W, MAP_H = 1024, 512


def _relief_map(kind):
    if kind in _MAPS:
        return _MAPS[kind]
    rng = np.random.default_rng(20261216 + (0 if kind == 'moon' else 7))
    lat = (0.5 - (np.arange(MAP_H, dtype=np.float32) + 0.5) / MAP_H) * math.pi
    lon = ((np.arange(MAP_W, dtype=np.float32) + 0.5) / MAP_W * 2 - 1) * math.pi
    LON, LAT = np.meshgrid(lon, lat)
    X, Y, Z = np.cos(LAT) * np.sin(LON), np.sin(LAT), np.cos(LAT) * np.cos(LON)
    out = np.ones((MAP_H, MAP_W), np.float32)
    amp, f = 0.06, 5.0
    for k in range(5):  # fine multi-octave roughness
        ph = rng.uniform(0, 6.3, 3)
        out += amp * np.sin(f * X + ph[0]) * np.sin(f * 1.13 * Y + ph[1]) * np.sin(f * 0.91 * Z + ph[2])
        amp, f = amp * 0.55, f * 2.1
    if kind == 'moon':
        for _ in range(5):  # dark maria (large smooth basins)
            c = rng.normal(size=3)
            c /= np.linalg.norm(c)
            ang = np.arccos(np.clip(X * c[0] + Y * c[1] + Z * c[2], -1, 1))
            out *= 1 - 0.20 * np.exp(-(ang / rng.uniform(0.25, 0.45)) ** 2)
        for _ in range(140):  # craters: many small, few large; soft floor, bright rim, faint ejecta
            c = rng.normal(size=3)
            c /= np.linalg.norm(c)
            r = 0.012 + 0.11 * rng.random() ** 3
            d = rng.uniform(0.06, 0.16)
            ang = np.arccos(np.clip(X * c[0] + Y * c[1] + Z * c[2], -1, 1))
            near = ang < 2.2 * r
            a = ang[near]
            v = (1 - d * (1 - smoothstep(0.35 * r, r, a))) * (1 + 0.45 * d * np.exp(-((a - r) / (0.22 * r)) ** 2)) \
                * (1 + 0.04 * np.exp(-((a - 1.6 * r) / (0.5 * r)) ** 2))
            out[near] *= v
    _MAPS[kind] = out.astype(np.float32)
    return _MAPS[kind]


# Space style v2 (quality experiment, 2026-12-17): textured Earth (fractal continents, latitude-dependent biomes,
# ice caps, separate rotating cloud layer, ocean glint, twilight band, night-side city lights, atmospheric halo),
# limb-darkened granulated Sun with layered corona, larger bodies, finer star field and a cinematic grade.
# Off by default: the active production profile is unchanged until a reviewed experiment activates it.
STYLE = {'v2': False}
_V2 = {}


def _value_noise3(X, Y, Z, freq, seed):
    """Smooth 3D value noise (trilinear, smoothstep fade) on unit-sphere coordinates; deterministic per seed."""
    rng = np.random.default_rng(seed)
    n = int(freq) + 3
    lat = rng.random((n, n, n)).astype(np.float32)
    X, Y, Z = np.clip(X, -1.0, 1.0), np.clip(Y, -1.0, 1.0), np.clip(Z, -1.0, 1.0)  # lattice bounds
    px, py, pz = (X + 1.0) * 0.5 * freq, (Y + 1.0) * 0.5 * freq, (Z + 1.0) * 0.5 * freq
    ix, iy, iz = np.floor(px).astype(np.int32), np.floor(py).astype(np.int32), np.floor(pz).astype(np.int32)
    fx, fy, fz = px - ix, py - iy, pz - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                out = out + w * lat[ix + dx, iy + dy, iz + dz]
    return out


def _fbm(X, Y, Z, base, octaves, seed, gain=0.5):
    total, amp, norm = 0.0, 1.0, 0.0
    for k in range(octaves):
        total = total + amp * _value_noise3(X, Y, Z, base * (2.03 ** k), seed + 17 * k)
        norm += amp
        amp *= gain
    return total / norm


def _sphere_grid(w=MAP_W, h=MAP_H):
    lat = (0.5 - (np.arange(h, dtype=np.float32) + 0.5) / h) * math.pi
    lon = ((np.arange(w, dtype=np.float32) + 0.5) / w * 2 - 1) * math.pi
    LON, LAT = np.meshgrid(lon, lat)
    return np.cos(LAT) * np.sin(LON), np.sin(LAT), np.cos(LAT) * np.cos(LON), LAT


def _earth_v2_maps():
    """Equirectangular maps: albedo RGB, ocean mask, city lights, clouds (built once, ~1 s)."""
    if 'earth' in _V2:
        return _V2['earth']
    X, Y, Z, LAT = _sphere_grid()
    height = _fbm(X, Y, Z, 2.2, 6, 4101)
    sea = float(np.quantile(height, 0.70))                         # ~30 % land, as on Earth
    land = smoothstep(sea - 0.004, sea + 0.004, height)
    alt = np.clip((height - sea) / max(float(height.max()) - sea, 1e-6), 0, 1)
    moist = _fbm(X, Y, Z, 3.0, 4, 5202)
    abslat = np.abs(LAT) / (math.pi / 2)
    desert = smoothstep(0.52, 0.62, moist) * np.exp(-((abslat - 0.28) / 0.12) ** 2)   # subtropical dry belts
    green = np.array((0.12, 0.30, 0.10), np.float32)
    tan = np.array((0.66, 0.55, 0.36), np.float32)
    rock = np.array((0.42, 0.36, 0.30), np.float32)
    landcol = green * (1 - desert[..., None]) + tan * desert[..., None]
    landcol = landcol * (1 - smoothstep(0.45, 0.85, alt)[..., None]) + rock * smoothstep(0.45, 0.85, alt)[..., None]
    deep, shallow = np.array((0.02, 0.09, 0.28), np.float32), np.array((0.05, 0.28, 0.45), np.float32)
    coast = smoothstep(sea - 0.06, sea, height)
    oceancol = deep * (1 - coast[..., None]) + shallow * coast[..., None]
    albedo = oceancol * (1 - land[..., None]) + landcol * land[..., None]
    ice = smoothstep(0.80, 0.88, abslat + 0.04 * (_value_noise3(X, Y, Z, 9, 6303) - 0.5)) \
        + land * smoothstep(0.80, 0.95, alt)
    ice = np.clip(ice, 0, 1)
    albedo = albedo * (1 - ice[..., None]) + 0.92 * ice[..., None]
    cities = land * (1 - ice) * smoothstep(0.74, 0.86, _fbm(X, Y, Z, 24, 2, 7404)) * (1 - desert * 0.7)
    cl = _fbm(X, Y, Z, 3.5, 6, 8505)
    clouds = smoothstep(0.55, 0.72, cl) * (0.55 + 0.45 * smoothstep(0.0, 0.4, abslat))
    _V2['earth'] = {'albedo': albedo.astype(np.float32), 'ocean': (1 - land).astype(np.float32),
                    'cities': cities.astype(np.float32), 'clouds': clouds.astype(np.float32)}
    return _V2['earth']


def _sample(m, x, y, z):
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y, -1, 1))
    hh, ww = m.shape[:2]
    u = ((lon / math.pi + 1) * 0.5 * (ww - 1)).astype(np.int32)
    v = ((0.5 - lat / math.pi) * (hh - 1)).astype(np.int32)
    return m[np.clip(v, 0, hh - 1), np.clip(u, 0, ww - 1)]


def _rot(nx, nz, spin):
    c, s = math.cos(spin), math.sin(spin)
    return c * nx + s * nz, -s * nx + c * nz


def draw_earth_v2(cv, img, cx, cy, r, light, spin=0.0):
    maps = _earth_v2_maps()
    pad = 0.10 * r                                                      # atmospheric halo outside the limb
    x0, x1 = max(int(cx - r - pad - 2), 0), min(int(cx + r + pad + 3), cv.w)
    y0, y1 = max(int(cy - r - pad - 2), 0), min(int(cy + r + pad + 3), cv.h)
    if x0 >= x1 or y0 >= y1:
        return
    xx, yy = cv.xx[y0:y1, x0:x1], cv.yy[y0:y1, x0:x1]
    nx, ny = (xx - cx) / r, -(yy - cy) / r
    rr = nx * nx + ny * ny
    d = np.sqrt(rr)
    alpha = np.clip((1 - d) * r + 0.5, 0, 1)
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    L = np.array(light, np.float32) / (np.linalg.norm(light) + 1e-9)
    lam = nx * L[0] + ny * L[1] + nz * L[2]
    day = smoothstep(-0.10, 0.12, lam)
    bx, bz = _rot(nx, nz, spin)
    albedo = _sample(maps['albedo'], bx, ny, bz)
    ocean = _sample(maps['ocean'], bx, ny, bz)
    cities = _sample(maps['cities'], bx, ny, bz)
    cxr, czr = _rot(nx, nz, spin * 1.25 + 0.6)                          # clouds drift relative to the ground
    clouds = _sample(maps['clouds'], cxr, ny, czr)
    diffuse = np.clip(lam, 0, 1) ** 0.8
    twilight = (np.exp(-((lam + 0.02) / 0.14) ** 2) * (1 - nz) ** 0.5)[..., None] * np.array((0.05, 0.022, 0.008), np.float32)
    hx, hy, hz = L[0], L[1], L[2] + 1.0
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    spec = np.clip((nx * hx + ny * hy + nz * hz) / hn, 0, 1) ** 60 * ocean * (1 - clouds) * 0.9
    surf = albedo * (1 - clouds[..., None] * 0.85) + 0.95 * clouds[..., None]
    col = surf * (diffuse * (0.80 + 0.20 * nz))[..., None] + spec[..., None] * np.array((1.0, 0.95, 0.85), np.float32)
    col = col + twilight * (1 - clouds[..., None] * 0.5)
    night = smoothstep(0.10, -0.25, lam) * (1 - clouds * 0.9)              # deep night only, no terminator sparks
    col = col + (cities * night)[..., None] * np.array((1.0, 0.72, 0.35), np.float32) * 0.18
    col = col + np.array((0.010, 0.016, 0.035), np.float32) * (1 - day)[..., None]   # faint earthshine floor
    fres = (1 - nz) ** 2.5 * smoothstep(-0.3, 0.4, lam)
    col = col + np.array((0.30, 0.55, 1.0), np.float32) * (0.55 * fres)[..., None]
    region = img[y0:y1, x0:x1]
    region[:] = region * (1 - alpha[..., None]) + col * alpha[..., None]
    outside = np.clip(d - 1, 0, None)
    lit_side = smoothstep(-0.4, 0.5, (nx * L[0] + ny * L[1]) / np.maximum(d, 1e-6))
    halo = np.exp(-outside / 0.035) * (d > 1) * (0.25 + 0.75 * lit_side) * 0.55
    region += np.array((0.30, 0.55, 1.0), np.float32) * halo[..., None]


def draw_sun_v2(cv, img, cx, cy, r, t=0.0):
    for rad, k in ((5.0, 0.10), (2.4, 0.25), (1.45, 0.55)):            # layered corona / bloom
        cv.glow(img, cx, cy, r * rad, (1.0, 0.78, 0.45), k)
    x0, x1 = max(int(cx - r - 2), 0), min(int(cx + r + 3), cv.w)
    y0, y1 = max(int(cy - r - 2), 0), min(int(cy + r + 3), cv.h)
    if x0 >= x1 or y0 >= y1:
        return
    xx, yy = cv.xx[y0:y1, x0:x1], cv.yy[y0:y1, x0:x1]
    nx, ny = (xx - cx) / r, -(yy - cy) / r
    rr = nx * nx + ny * ny
    alpha = np.clip((1 - np.sqrt(rr)) * r + 0.5, 0, 1)
    mu = np.sqrt(np.clip(1 - rr, 0, 1))
    limb = 1 - 0.62 * (1 - mu) - 0.18 * (1 - mu) ** 2                  # quadratic limb darkening
    bx, bz = _rot(nx, mu, 0.25 * t)
    gran = _value_noise3(bx, ny + 0.05 * t, bz, 38, 9606) * 0.6 + _value_noise3(bx, ny, bz, 90, 9707) * 0.4
    core, edge = np.array((1.0, 0.97, 0.86), np.float32), np.array((1.0, 0.55, 0.18), np.float32)
    col = (core * mu[..., None] + edge * (1 - mu[..., None])) * (limb * (0.90 + 0.16 * gran))[..., None] * 1.25
    region = img[y0:y1, x0:x1]
    region[:] = region * (1 - alpha[..., None]) + col * alpha[..., None]


def surface_detail(kind, x, y, z):
    """Relief factor sampled from the body's map at body-space direction (x, y, z)."""
    m = _relief_map('moon' if kind == 'moon' else 'earth')
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y, -1, 1))
    u = ((lon / math.pi + 1) * 0.5 * (MAP_W - 1)).astype(np.int32)
    v = ((0.5 - lat / math.pi) * (MAP_H - 1)).astype(np.int32)
    return m[np.clip(v, 0, MAP_H - 1), np.clip(u, 0, MAP_W - 1)]


class Canvas:
    def __init__(self, w, h, palette, seed, margin=48, scale=1):
        self.scale = int(scale)
        margin = margin * self.scale
        self.w, self.h, self.margin = w, h, margin
        rng = np.random.default_rng(seed)
        top, bottom, n1, n2 = (np.array(c, np.float32) for c in PALETTES[palette])
        H, W = h + 2 * margin, w + 2 * margin
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = (yy / H)[..., None]
        base = top * (1 - t) + bottom * t
        neb = 0.05 if STYLE['v2'] else 0.10
        if STYLE['v2']:
            base = base * 0.55 + np.array((0.004, 0.008, 0.02), np.float32)   # deeper space, less haze
        for _ in range(4):  # soft nebula clouds
            cx, cy = rng.uniform(0, W), rng.uniform(0, H * 0.7)
            sx, sy = rng.uniform(0.25, 0.6) * W, rng.uniform(0.15, 0.35) * H
            tint = n1 if rng.random() < 0.5 else n2
            g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
            base += tint * (neb * g)[..., None]
        lx, ly, lw, lh, ls = LOBES.get(palette, (0.5, 0.2, 0.5, 0.3, 0.0))
        lobe = np.exp(-(((xx - lx * W) / (lw * W)) ** 2 + ((yy - ly * H) / (lh * H)) ** 2))
        base += (n1 * 0.6 + 0.4 * top / max(float(top.max()), 1e-6) * 0.5)[None, None, :] * (ls * lobe)[..., None]
        sc = self.scale
        Hb, Wb = H // sc, W // sc
        stars_b = np.zeros((Hb, Wb), np.float32)
        n = int(Wb * Hb / 900)
        sx, sy = rng.integers(0, Wb, n), rng.integers(0, Hb, n)
        stars_b[sy, sx] = rng.uniform(0.25, 1.0, n) ** 2
        stars = np.zeros((H, W), np.float32)
        stars[:Hb * sc, :Wb * sc] = np.kron(stars_b, np.ones((sc, sc), np.float32)) if sc > 1 else stars_b
        if STYLE['v2']:  # a few brighter, soft, slightly coloured stars (not single pixels only)
            for _ in range(int(W * H / (60000 * sc * sc)) + 8):
                px, py = rng.uniform(0, W), rng.uniform(0, H * 0.8)
                rad = rng.uniform(0.8, 2.2) * sc
                tint = np.array(((0.75, 0.85, 1.0), (1.0, 0.92, 0.80), (1.0, 1.0, 1.0))[rng.integers(3)], np.float32)
                g = np.exp(-(((xx - px) ** 2 + (yy - py) ** 2) / (rad * rad)))
                base += tint * (rng.uniform(0.3, 0.8) * g)[..., None]
        self.background = base
        self.stars = stars
        self.twinkle = rng.uniform(0, 2 * math.pi, (H, W)).astype(np.float32)
        self.yy, self.xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def frame(self, t, drift=(36.0, 22.0)):
        ox = int(round(self.margin + drift[0] * self.scale * (t - 0.5)))
        oy = int(round(self.margin + drift[1] * self.scale * (t - 0.5)))
        bg = self.background[oy:oy + self.h, ox:ox + self.w].copy()
        st = self.stars[oy:oy + self.h, ox:ox + self.w] * (0.75 + 0.25 * np.sin(self.twinkle[oy:oy + self.h, ox:ox + self.w] + 6 * t))
        return bg + st[..., None] * 0.9

    def glow(self, img, cx, cy, radius, color, strength=1.0):
        d2 = ((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (radius * radius)
        img += np.array(color, np.float32) * (strength / (1.0 + d2 * 1.6))[..., None]

    def ring(self, img, cx, cy, radius, color, width=1.4, alpha=0.35, dash=None):
        width = width * self.scale
        d = np.sqrt((self.xx - cx) ** 2 + (self.yy - cy) ** 2)
        a = np.clip(1 - np.abs(d - radius) / width, 0, 1) * alpha
        if dash:
            ang = np.arctan2(self.yy - cy, self.xx - cx)
            a *= (np.sin(ang * dash) > -0.2)
        img[:] = img * (1 - a[..., None]) + np.array(color, np.float32) * a[..., None]


def body_texture(kind, nx, ny, nz, spin=0.0):
    """Cheap, smooth surface texture in body coordinates (rotates with `spin` around the body axis)."""
    if kind is None:
        return np.ones_like(nx)
    c, s = math.cos(spin), math.sin(spin)
    x, z = c * nx + s * nz, -s * nx + c * nz
    if kind == 'moon':
        if DETAIL['enabled']:
            base = 1.0 - 0.30 * smoothstep(0.55, 0.85, 0.5 + 0.5 * np.sin(3.1 * x + 1.7) * np.sin(2.7 * ny + 0.4) * np.cos(2.2 * z))
            return base * surface_detail('moon', x, ny, z)
        tex = 1.0 - 0.36 * smoothstep(0.55, 0.85, 0.5 + 0.5 * np.sin(3.1 * x + 1.7) * np.sin(2.7 * ny + 0.4) * np.cos(2.2 * z))
        tex -= 0.10 * (0.5 + 0.5 * np.sin(11 * x + 7 * ny) * np.sin(9 * z - 5 * ny))
        return tex
    if kind == 'earth':
        land = smoothstep(0.15, 0.35, np.sin(2.3 * x + 0.5) * np.sin(1.9 * ny + 1.1) + 0.45 * np.sin(4.1 * z - 2.0 * ny))
        clouds = smoothstep(0.55, 0.9, 0.5 + 0.5 * np.sin(6.0 * ny + 3.0 * x) * np.sin(5.0 * z + 1.3))
        if DETAIL['enabled']:
            land = np.clip(land * surface_detail('earth', x, ny, z), 0, 1)
            clouds = np.clip(clouds * (0.85 + 0.3 * (surface_detail('earth', 2 * x, 2 * ny, 2 * z) - 1) + 0.15), 0, 1)
        return np.stack([land, clouds], -1)
    return np.ones_like(nx)


def draw_sphere(cv: Canvas, img, cx, cy, r, light, body='moon', spin=0.0, shadow=None, eclipse_tint=0.0):
    """Lambert-lit sphere. `light` is the unit vector TOWARD the light in view coordinates (x right, y up, z to viewer)."""
    spec = BODIES[body]
    if STYLE['v2'] and body == 'earth' and shadow is None:
        return draw_earth_v2(cv, img, cx, cy, r, light, spin)
    if STYLE['v2'] and body == 'sun':
        return draw_sun_v2(cv, img, cx, cy, r, spin)
    x0, x1 = max(int(cx - r - 2), 0), min(int(cx + r + 3), cv.w)
    y0, y1 = max(int(cy - r - 2), 0), min(int(cy + r + 3), cv.h)
    if x0 >= x1 or y0 >= y1:
        return
    xx, yy = cv.xx[y0:y1, x0:x1], cv.yy[y0:y1, x0:x1]
    nx, ny = (xx - cx) / r, -(yy - cy) / r
    rr = nx * nx + ny * ny
    alpha = np.clip((1 - np.sqrt(rr)) * r + 0.5, 0, 1)
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    region = img[y0:y1, x0:x1]
    if 'emissive' in spec:
        col = np.array(spec['emissive'], np.float32) * (0.85 + 0.15 * nz)[..., None]
        region[:] = region * (1 - alpha[..., None]) + col * alpha[..., None]
        return
    L = np.array(light, np.float32) / (np.linalg.norm(light) + 1e-9)
    lam = nx * L[0] + ny * L[1] + nz * L[2]
    lit = smoothstep(-0.04, 0.10, lam) * np.clip(lam * 0.85 + 0.25, 0, 1)
    limb = 0.75 + 0.25 * nz
    tex = body_texture(spec.get('texture'), nx, ny, nz, spin)
    albedo = np.array(spec['albedo'], np.float32)
    if body == 'earth':
        land, clouds = tex[..., 0], tex[..., 1]
        surf = albedo * (1 - land[..., None]) + np.array((0.25, 0.55, 0.30), np.float32) * land[..., None]
        surf = surf * (1 - 0.8 * clouds[..., None]) + 0.95 * clouds[..., None]
    else:
        surf = albedo * tex[..., None]
    col = surf * (lit * limb)[..., None] + np.array(spec['night'], np.float32) * ((1 - lit) * (0.7 + 0.3 * (tex if tex.ndim == 2 else 1.0)))[..., None]
    if shadow is not None:  # fraction of each pixel inside a shadow (e.g. Earth's umbra), tinted copper red
        sh = shadow(xx, yy)
        red = np.array((0.55, 0.16, 0.08), np.float32) * (0.45 + 0.4 * tex[..., None] if tex.ndim == 2 else 0.6)
        col = col * (1 - sh[..., None]) + red * sh[..., None] * (lit * limb)[..., None]
    if 'atmosphere' in spec:
        rim = (1 - nz) ** 3 * smoothstep(-0.2, 0.3, lam)
        col = col + np.array(spec['atmosphere'], np.float32) * (0.6 * rim)[..., None]
    region[:] = region * (1 - alpha[..., None]) + col * alpha[..., None]


def seen_from_centre(orbit_angle):
    """Light direction (view coordinates) for an orbiter seen from the central body.

    Star far away on the -x side; orbiter at angle a (counter-clockwise, seen from the north).
    Viewer at the centre looks at the orbiter with 'up' = north: light = (-sin a, 0, cos a).
    a = 0 -> opposite the star (full), a = 180 -> between centre and star (new),
    a in (180, 360) -> lit on the right (waxing, northern-hemisphere view).
    """
    return (-math.sin(orbit_angle), 0.04, math.cos(orbit_angle))


# ------------------------------------------------------------------------------------------- templates
def t_lit_sphere(cv, img, t, p):
    """A large body lit from one side while the camera circles it: the lit half always faces the light."""
    az = math.radians(p.get('azimuth_start', -25) + (p.get('azimuth_end', 55) - p.get('azimuth_start', -25)) * t)
    cx, cy, r = cv.w * 0.5, cv.h * p.get('y', 0.36), cv.w * p.get('radius', 0.34) * (1 + 0.10 * t)
    # Sun on the left of the body in world space; as the camera circles, it moves on screen.
    light = (-math.cos(az), 0.12, math.sin(az))
    sun_x = cx - math.cos(az) * cv.w * 0.9
    cv.glow(img, sun_x, cy - r * 0.1, cv.w * 0.16, BODIES['sun']['emissive'], 0.6)
    draw_sphere(cv, img, cx, cy, r, light, p.get('body', 'moon'), spin=0.3 * t)


def orbit_positions(p, t):
    ang = math.radians(p.get('angle_start', 20) + (p.get('angle_end', 110) - p.get('angle_start', 20)) * t)
    return ang


def t_orbit_top(cv, img, t, p):
    """Top-down orbit: central body, orbiting body, light from one side or from a central star.

    The camera dollies in (zoom) and rolls slowly around the centre; light directions roll with the
    geometry, so lighting stays physically consistent.
    """
    scale = p.get('zoom_start', 1.0) + (p.get('zoom_end', 1.18) - p.get('zoom_start', 1.0)) * t
    roll = math.radians(p.get('roll_offset', 0.0) + p.get('roll_degrees', 0.0) * t)
    cx, cy = cv.w * p.get('cx', 0.5), cv.h * p.get('cy', 0.40)
    R = cv.w * p.get('orbit_radius', 0.34) * scale
    central, orbiter = p.get('central', 'earth'), p.get('orbiter', 'moon')
    rc, ro = cv.w * p.get('central_radius', 0.11) * scale, cv.w * p.get('orbiter_radius', 0.055) * scale
    if STYLE['v2']:  # readable bodies on a phone screen (diagram, not to scale - as in the baseline)
        rc, ro = max(rc, cv.w * 0.13 * scale), max(ro, cv.w * 0.085 * scale)
    ang = orbit_positions(p, t)

    def screen(wx, wy):  # world (x right, y up) around the centre -> screen, with camera roll
        c, s_ = math.cos(roll), math.sin(roll)
        return cx + (c * wx - s_ * wy), cy - (s_ * wx + c * wy)

    def rolled(lx, ly, lz):
        c, s_ = math.cos(roll), math.sin(roll)
        return (c * lx - s_ * ly, s_ * lx + c * ly, lz)

    mx, my = screen(R * math.cos(ang), R * math.sin(ang))
    star_centre = central == 'sun'
    if not star_centre:  # distant star off-frame on the world -x side
        gx, gy = screen(-cv.w * 0.75, 0.0)
        cv.glow(img, gx, gy, cv.w * 0.30, BODIES['sun']['emissive'], 0.55)
    cv.ring(img, cx, cy, R, (0.75, 0.8, 1.0), alpha=0.22, dash=36)
    if star_centre:
        if not STYLE['v2']:
            cv.glow(img, cx, cy, rc * 2.2, BODIES['sun']['emissive'], 1.2)
        draw_sphere(cv, img, cx, cy, rc, (0, 0, 1), 'sun', spin=t)
        light_o = (cx - mx, -(cy - my), 0.0)
    else:
        draw_sphere(cv, img, cx, cy, rc, rolled(-1, 0, 0.15), central, spin=0.8 * t)
        light_o = rolled(-1, 0, 0.15)
    draw_sphere(cv, img, mx, my, ro, light_o, orbiter, spin=ang)
    if p.get('inset') and not star_centre:
        # View of the orbiter as seen from the central body: phase follows the geometry, not the camera.
        ix, iy, ir = cv.w * 0.80, cv.h * 0.12, cv.w * 0.13
        cv.ring(img, ix, iy, ir * 1.18, (0.85, 0.9, 1.0), width=1.8, alpha=0.6)
        draw_sphere(cv, img, ix, iy, ir, seen_from_centre(ang), orbiter, spin=0.2)
        cv.ring(img, mx, my, ro * 1.9, (0.85, 0.9, 1.0), width=1.6, alpha=0.55)


def draw_shadow_cone(cv, img, cx, cy, rc, length):
    """Umbra behind a body lit from the left: a tapering dark wedge to the right."""
    x = cv.xx - cx
    half = rc * np.clip(1 - x / length, 0, 1)
    inside = (x > 0) & (np.abs(cv.yy - cy) < half)
    edge = smoothstep(0, 6, half - np.abs(cv.yy - cy)) * inside
    img *= (1 - 0.45 * edge)[..., None]


def t_eclipse(cv, img, t, p):
    """Side view: star light from the left, a planet's umbra to the right, a moon crossing into it."""
    z = 1 + 0.38 * t
    ex, ey, re = cv.w * (0.30 - 0.14 * t), cv.h * 0.36, cv.w * 0.15 * z
    length = cv.w * 1.6
    cv.glow(img, -cv.w * 0.15, ey, cv.w * 0.42, BODIES['sun']['emissive'], p.get('sun_strength', 0.95))
    draw_shadow_cone(cv, img, ex, ey, re, length)
    draw_sphere(cv, img, ex, ey, re, (-1, 0, 0.2), 'earth', spin=0.6 * t)
    mx = cv.w * (0.74 - 0.06 * t)
    my = ey + cv.h * (p.get('y_start', -0.40) + (p.get('y_end', 0.02) - p.get('y_start', -0.40)) * t)
    rm = cv.w * 0.125 * z

    def umbra(xx, yy):
        half = re * np.clip(1 - (xx - ex) / length, 0, 1)
        return smoothstep(-3, 3, half - np.abs(yy - ey)).astype(np.float32)
    draw_sphere(cv, img, mx, my, rm, (-1, 0, 0.25), 'moon', shadow=umbra)


def t_lineup(cv, img, t, p):
    """Side view of star -> orbiter -> planet (e.g. new moon): the orbiter's lit side faces the star, its dark
    side faces the planet. The inset shows the orbiter as seen from the planet (phase from the same angle)."""
    z = p.get('zoom_start', 0.9) + (p.get('zoom_end', 1.3) - p.get('zoom_start', 0.9)) * t
    a = math.radians(p.get('angle_start', 70) + (p.get('angle_end', 180) - p.get('angle_start', 70)) * t)
    cy = cv.h * 0.38
    cv.glow(img, -cv.w * 0.10, cy, cv.w * 0.45, BODIES['sun']['emissive'], 1.1)
    ex, re = cv.w * (0.80 + 0.04 * t), cv.w * 0.24 * z
    draw_sphere(cv, img, ex, cy + cv.h * 0.06, re, (-1, 0.05, 0.25), p.get('planet', 'earth'), spin=0.5 * t)
    # orbiter on a circle around the planet, seen edge-on: angle 180 -> exactly on the star side of the line
    R = cv.w * 0.42 * z
    mx = ex + R * math.cos(math.pi - (a - math.pi))  # a=180 -> ex - R (between star and planet)
    my = cy - cv.h * 0.20 * math.sin(math.pi - a) * 1.0
    draw_sphere(cv, img, mx, my, cv.w * 0.10 * z, (-1, 0.05, 0.2), p.get('orbiter', 'moon'), spin=a)
    if p.get('inset', True):
        ix, iy, ir = cv.w * 0.22, cv.h * 0.12, cv.w * 0.12
        cv.ring(img, ix, iy, ir * 1.18, (0.85, 0.9, 1.0), width=1.8, alpha=0.6)
        draw_sphere(cv, img, ix, iy, ir, seen_from_centre(a), p.get('orbiter', 'moon'), spin=0.2)


def t_phase_view(cv, img, t, p):
    """A body seen from the viewer while its phase angle (or its spin) changes: real terminator motion."""
    a0, a1 = p.get('angle_start', 215), p.get('angle_end', 505)
    ang = math.radians(a0 + (a1 - a0) * t)
    cx, cy, r = cv.w * 0.5, cv.h * p.get('y', 0.36), cv.w * p.get('radius', 0.32) * (1 + 0.05 * t)
    light = seen_from_centre(ang) if p.get('light', 'orbit') == 'orbit' else (-1.0, 0.1, 0.35)
    draw_sphere(cv, img, cx, cy, r, light, p.get('body', 'moon'),
                spin=math.radians(p.get('spin_degrees', 25)) * t)
    if p.get('orbit_inset'):  # small top-down diagram synced with the phase
        ix, iy, R = cv.w * 0.20, cv.h * 0.10, cv.w * 0.10
        cv.ring(img, ix, iy, R, (0.8, 0.85, 1.0), alpha=0.4, dash=20)
        draw_sphere(cv, img, ix, iy, cv.w * 0.03, (-1, 0, 0.2), 'earth')
        draw_sphere(cv, img, ix + R * math.cos(ang), iy - R * math.sin(ang), cv.w * 0.016, (-1, 0, 0.2), 'moon')


def t_signal_fronts(cv, img, t, p):
    """Emitters above a planet send expanding fronts; where fronts meet, a receiver lights up."""
    ey, er = cv.h * 1.25, cv.w * 1.05
    draw_sphere(cv, img, cv.w * 0.5, ey, er, (-0.4, 0.6, 0.7), 'earth', spin=0.2 * t)
    rx, ry = cv.w * 0.52, ey - er
    emitters = [(cv.w * 0.14, cv.h * 0.12), (cv.w * 0.55, cv.h * 0.06), (cv.w * 0.88, cv.h * 0.16)]
    speed = cv.h * 0.75
    for k, (sx, sy) in enumerate(emitters):
        sx += cv.w * 0.03 * math.sin(2 * math.pi * (t + k / 3))
        dist = math.hypot(rx - sx, ry - sy)
        for wave in range(3):
            rad = (t * 1.6 - wave * 0.33) * speed
            if 0 < rad:
                cv.ring(img, sx, sy, rad, (0.45, 0.85, 1.0), width=2.2, alpha=0.45 * max(0, 1 - rad / (dist * 1.25)))
        cv.glow(img, sx, sy, cv.w * 0.03, (0.8, 0.9, 1.0), 0.9)
        draw_sphere(cv, img, sx, sy, cv.w * 0.012, (0.3, 0.5, 0.8), 'satellite')
    reached = smoothstep(0.55, 0.9, t)
    cv.glow(img, rx, ry - cv.h * 0.01, cv.w * 0.03, (0.4, 0.8, 1.0), 0.2 + 1.2 * reached)


def t_star_scintillation(cv, img, t, p):
    """A bright point star seen through turbulent air (scintillation): brightness, colour and a tiny position
    jitter change several times a second. Smooth sums of sines below the 8 Hz Nyquist limit of a 16 fps clip,
    so the twinkle is visible without single-frame flashes."""
    secs = t * float(p.get('seconds', 5.0))
    tau = 2 * math.pi
    flick = 0.78 + 0.14 * math.sin(tau * 3.1 * secs) + 0.08 * math.sin(tau * 4.7 * secs + 1.2) \
        + 0.05 * math.sin(tau * 1.3 * secs + 0.4)
    hue = 0.5 + 0.5 * math.sin(tau * 2.3 * secs + 0.7)
    color = (0.80 + 0.20 * hue, 0.86 + 0.06 * math.sin(tau * 3.7 * secs), 1.0 - 0.28 * hue)  # warm <-> blue
    jx = cv.w * 0.004 * math.sin(tau * 2.9 * secs) + cv.w * 0.002 * math.sin(tau * 4.3 * secs + 2.0)
    jy = cv.w * 0.003 * math.sin(tau * 3.3 * secs + 0.9)
    cx, cy = cv.w * p.get('x', 0.5) + jx, cv.h * p.get('y', 0.38) + jy
    cv.glow(img, cx, cy, cv.w * p.get('halo', 0.17), color, 0.6 * flick)
    cv.glow(img, cx, cy, cv.w * 0.035, (1.0, 1.0, 1.0), 1.8 * flick)
    # Thin diffraction cross of the bright point (optics), scaled with the flicker.
    dx, dy = np.abs(cv.xx - cx), np.abs(cv.yy - cy)
    streak = np.exp(-(dy / (cv.w * 0.004)) ** 2) * np.exp(-dx / (cv.w * 0.08)) \
        + np.exp(-(dx / (cv.w * 0.004)) ** 2) * np.exp(-dy / (cv.w * 0.08))
    img += np.array(color, np.float32) * (0.5 * flick * streak)[..., None]


TEMPLATES = {'lit_sphere': t_lit_sphere, 'orbit_top': t_orbit_top, 'eclipse': t_eclipse, 'lineup': t_lineup,
             'phase_view': t_phase_view, 'signal_fronts': t_signal_fronts, 'star_scintillation': t_star_scintillation}


# Mirroring swaps left/right. For phase views (and orbit insets) that would turn a waxing Moon into a waning
# one, so it is only allowed where handedness carries no meaning.
MIRROR_SAFE = {'lit_sphere', 'eclipse', 'signal_fronts', 'star_scintillation'}


def validate(spec: dict) -> None:
    if spec.get('template') not in TEMPLATES:
        raise ValueError(f"Bilinmeyen prosedurel sablon: {spec.get('template')}")
    p = spec.get('params', {})
    if p.get('mirror') and (spec['template'] not in MIRROR_SAFE or p.get('inset') or p.get('orbit_inset')):
        raise ValueError(f"{spec['template']}: ayna cevirme bu sablonda evre yonunu bozar.")


def vary(spec: dict, level: int) -> dict:
    """Bounded composition change for a near-duplicate scene; geometry stays physically consistent."""
    out = json.loads(json.dumps(spec))
    p = out.setdefault('params', {})
    if level <= 0:
        return out
    if out['template'] in MIRROR_SAFE and not (p.get('inset') or p.get('orbit_inset')):
        p['mirror'] = not p.get('mirror', False)
    if out['template'] == 'orbit_top':
        p['roll_offset'] = p.get('roll_offset', 0) + 120 * level  # whole system rotated: light rotates with it
    if out['template'] in ('lit_sphere', 'phase_view'):
        p['radius'] = round(p.get('radius', 0.34 if out['template'] == 'lit_sphere' else 0.32) * (1 + 0.2 * level), 3)
    palettes = list(PALETTES)
    out['palette'] = palettes[(palettes.index(out.get('palette', 'indigo')) + level) % len(palettes)]
    p['variation'] = level
    return out


def render_frames(spec: dict, params: dict, seed: int):
    validate(spec)
    template = TEMPLATES[spec['template']]
    p = dict(spec.get('params', {}))
    w, h, n = int(params['width']), int(params['height']), int(params['frames'])
    ss = max(1, min(int(params.get('supersample', 1)), 3))  # anti-aliasing: render ss x larger, box-downsample
    DETAIL['enabled'] = bool(params.get('surface_detail'))
    STYLE['v2'] = params.get('space_style') == 'v2'
    if STYLE['v2']:
        DETAIL['enabled'] = True
    try:
        cv = Canvas(w * ss, h * ss, spec.get('palette', 'indigo'), seed, scale=ss)
        for i in range(n):
            t = i / max(n - 1, 1)
            img = cv.frame(t)
            template(cv, img, t, p)
            if p.get('mirror'):
                img = img[:, ::-1]
            if ss > 1:
                img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
            img = 1 - np.exp(-1.6 * np.clip(img, 0, None))  # soft tone mapping, no clipping
            if STYLE['v2']:  # gentle filmic S-curve + cool shadows / warm highlights (one grade for all v2 scenes)
                img = np.clip(img, 0, 1)
                img = img * img * (3 - 2 * img) * 0.35 + img * 0.65
                lum = img.mean(axis=2, keepdims=True)
                img = img + (1 - lum) * np.array((-0.006, 0.0, 0.012), np.float32) + lum * np.array((0.012, 0.004, -0.010), np.float32)
            yield (np.clip(img, 0, 1) ** (1 / 1.1) * 255 + 0.5).astype(np.uint8)
    finally:
        DETAIL['enabled'] = False
        STYLE['v2'] = False


def render(spec: dict, out: Path, params: dict, seed: int = 0) -> dict:
    validate(spec)
    w, h, fps = int(params['width']), int(params['height']), float(params['fps'])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:g}',
           '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in render_frames(spec, params, seed):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors='replace')
        if proc.wait() != 0:
            raise RuntimeError('ffmpeg kodlama hatasi: ' + err[:300])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stderr:
            proc.stderr.close()
    return {'template': spec['template'], 'frames': int(params['frames']), 'output': str(out)}


def main():
    parser = argparse.ArgumentParser(description='Prosedurel sahne onizlemesi (CPU, VRAM kullanmaz)')
    parser.add_argument('--spec', required=True, help='JSON: {"template": ..., "palette": ..., "params": {...}}')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=81)
    parser.add_argument('--fps', type=float, default=16)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f'Cikti zaten var (uzerine yazilmaz): {args.out}')
    print(render(json.loads(args.spec), args.out, {'width': 576, 'height': 1024, 'frames': args.frames, 'fps': args.fps}))


if __name__ == '__main__':
    main()
