"""
A small picture of every scene for the gallery: drawn here from a few thousand points, in the colours that the scene itself has.
Not what a simulation computes, but what one remembers of it.
"""
import functools
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np

from particle_mesh.physics.scene_table import SCENES
from particle_mesh.render.palettes import DIVERGING, PALETTES

GROUND = np.array((10, 12, 17), np.float32)         # kit.tokens.FIELD
ASPECT = 16.0 / 9.0
TURN = 2.0 * math.pi
CHARGES = DIVERGING.ramp[225], DIVERGING.ramp[30]      # of more plus, and of more minus
# (n, 2) points, y up, from the middle: 1 is the upper edge and ASPECT the right one. Two of them: one for each charge
Cloud = np.ndarray | tuple[np.ndarray, np.ndarray]


def _polar(r, angle, x=0.0, y=0.0):
    return np.stack((x + r * np.cos(angle), y + r * np.sin(angle)), axis=1)


def _turned(points, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return points @ np.array(((c, s), (-s, c)))


def _disk(rng, n, radius, x=0.0, y=0.0, power=0.5):
    """power: 0.5 is even, more of it is denser in the middle."""
    return _polar(radius * rng.random(n) ** power, TURN * rng.random(n), x, y)


def _arms(rng, n, radius, x=0.0, y=0.0, turns=0.75, width=0.16, arms=2, start=0.0):
    """Trailing arms around a core."""
    r = rng.random(n) ** 0.75
    angle = start + TURN * (rng.integers(arms, size=n) / arms + turns * np.sqrt(r)) + width * rng.normal(size=n) / (0.25 + r)
    return _polar(radius * r, angle, x, y)


def _two_disks(rng):
    """Turning, each with an arm that the other one has torn out."""
    t = 1.9 * rng.random(4200) ** 0.8
    arm = _polar(0.52 * t, 2.3 + 3.6 * np.sqrt(t) + 0.13 * rng.normal(size=4200))
    half = np.concatenate((arm, _arms(rng, 3600, 0.52, turns=0.573, start=2.3, width=0.2), _disk(rng, 3800, 0.5, power=0.75)))
    half = half * (1.15, 0.85) + (-0.52, 0.12)
    return np.concatenate((half, -half))


def _rectangle(rng):
    """Strands between what has begun to fall together."""
    row, column = np.mgrid[0:5, 0:9]
    knots = np.stack((column.ravel() - 4.0, row.ravel() - 2.0), axis=1) * 0.34 + rng.uniform(-0.13, 0.13, (45, 2))
    even = np.stack((rng.uniform(-1.25, 1.25, 18_000), rng.uniform(-0.66, 0.66, 18_000)), axis=1)
    nearest = np.partition(np.hypot(*(even[:, None] - knots[None]).transpose(2, 0, 1)), 1, axis=1)
    return even[rng.random(len(even)) < 0.09 + np.exp(-((nearest[:, 1] - nearest[:, 0]) / 0.045) ** 2)]


def _spiral(rng):
    galaxy = np.concatenate((_arms(rng, 8000, 1.0, turns=1.1, width=0.15), _disk(rng, 7000, 0.95, power=0.85)))
    return _turned(galaxy * (1.35, 0.72), 14.0)


def _collapse(rng):
    """Clumps that fall inwards, and what they leave behind them."""
    parts = [_disk(rng, 2200, 0.34, power=1.1)]
    for angle, r, size in zip(np.arange(9) * 0.7 + 0.2, rng.uniform(0.62, 0.95, 9), rng.uniform(0.07, 0.13, 9), strict=True):
        middle = np.array((1.45 * r * math.cos(angle), 0.85 * r * math.sin(angle)))
        parts.append(_disk(rng, 800, size, *middle, power=0.9))
        t = rng.random(300)[:, None]
        parts.append(middle * (1.0 - 0.8 * t) + 0.03 * rng.normal(size=(300, 2)))
    return np.concatenate(parts)


def _ring(rng):
    """Waves on it, and arms that lead to the core."""
    angle = TURN * rng.random(8000)
    wave = 0.72 + 0.05 * np.sin(7.0 * angle) + 0.035 * rng.normal(size=8000)
    t, which = rng.random(2500), rng.integers(7, size=2500)
    arms = _polar(0.68 - 0.42 * t, TURN * which / 7 + 1.5 * t + 0.05 * rng.normal(size=2500))
    return np.concatenate((_polar(wave, angle), arms, _disk(rng, 1500, 0.16, power=0.9))) * (1.25, 1.0)


def _star_cloud(rng):
    r = np.sqrt(1.0 / (1.0 - 0.93 * rng.random(30_000)) - 1.0) * 0.26
    return _polar(r, TURN * rng.random(30_000)) * (1.12, 0.95)


def _charges(rng):
    return tuple(_turned(_arms(rng, 6000, 0.95, turns=0.8, width=0.13, start=start) * (1.3, 0.85), 8.0)
                 for start in (0.0, math.pi / 2.0))


def _plasma(rng):
    """Bunches in two streams against each other."""
    def stream(phase, lean):
        x = rng.uniform(-ASPECT, ASPECT, 9000)
        keep = rng.random(9000) < 0.18 + 0.82 * (0.5 + 0.5 * np.sin(5.0 * x + phase)) ** 3
        x = x[keep]
        y = lean * 0.22 * np.sin(2.5 * x + phase) + 0.26 * rng.normal(size=len(x))
        return np.stack((x, y), axis=1)
    return stream(0.0, 1.0), stream(math.pi, -1.0)


def _lattice(across, down, spacing):
    row, column = np.mgrid[0:down, 0:across]
    x = (column + 0.5 * (row % 2) - across / 2.0) * spacing
    return np.stack((x.ravel(), ((row - (down - 1) / 2.0) * spacing * math.sqrt(0.75)).ravel()), axis=1)


def _crystal(rng):
    """Single atoms: a block, and a droplet on its way."""
    block = _lattice(13, 13, 0.118) + (0.55, 0.0)
    drop = _turned(_lattice(8, 8, 0.118), 17.0)
    return np.concatenate((block, drop[np.linalg.norm(drop, axis=1) < 0.36] + (-1.0, 0.16)))


def _melt(rng):
    """The further to the right, the less is in its place."""
    block = _lattice(20, 11, 0.118)
    heat = np.clip((block[:, 0] + 0.15) / 1.1, 0.0, 1.0)[:, None] ** 1.5
    return block + heat * ((0.45, 0.0) + 0.3 * rng.normal(size=block.shape)) - (0.3, 0.0)


def _springs(rng):
    """A round blob that sticks to a square one and dents it, and a small one that comes down on them."""
    disk = _lattice(17, 19, 0.085)
    disk = disk[np.linalg.norm(disk, axis=1) < 0.6] * (0.92, 1.05) + (-0.6, -0.1)
    row, column = np.mgrid[0:12, 0:12]
    square = np.stack((column.ravel() - 5.5, row.ravel() - 5.5), axis=1) * 0.085
    square = _turned(square, 17.0) + (0.58, 0.02)
    way = square - (-0.6, -0.1)
    far = np.linalg.norm(way, axis=1)
    square += way * (np.maximum(0.74 - far, 0.0) / far)[:, None] * 0.8
    ball = _lattice(6, 6, 0.085)
    return np.concatenate((disk, square, ball[np.linalg.norm(ball, axis=1) < 0.2] + (0.05, 0.78)))


def _rain(rng):
    """A jet on a star, and the splash on both sides."""
    star = _disk(rng, 9000, 0.52, 0.0, -0.4, power=0.62)
    jet = np.stack((0.07 * rng.normal(size=2600), rng.uniform(0.1, 1.05, 2600)), axis=1)
    t, side = rng.random(3000), rng.choice((-1.0, 1.0), 3000)
    splash = np.stack((side * (0.1 + 0.95 * t), 0.16 + 0.55 * t - 0.72 * t * t), axis=1) + \
        0.04 * (1.0 + 1.5 * t[:, None]) * rng.normal(size=(3000, 2))
    return np.concatenate((star, jet, splash))


DRAWINGS: Mapping[str, Callable[[np.random.Generator], Cloud]] = MappingProxyType({
    "two_disks": _two_disks, "rectangle": _rectangle, "spiral": _spiral, "collapse": _collapse, "ring": _ring,
    "star_cloud": _star_cloud, "charges": _charges, "plasma": _plasma, "crystal": _crystal, "melt": _melt, "springs": _springs,
    "rain": _rain})
# Single atoms, and how hot each is, 0 to 1, by its place
ATOMS = {"crystal": lambda x, y: np.where(x < -0.4, 0.85, 0.3), "melt": lambda x, y: np.clip(0.25 + 0.55 * (x + 0.4), 0.25, 0.95),
         "springs": lambda x, y: np.where((y > 0.56) & (x < 0.3), 0.95, np.clip(0.75 - 0.5 * np.abs(x), 0.3, 0.75))}
# How large each is drawn, in heights of the picture, if not like the atoms of a crystal
SIZES = {"springs": 0.034}


def _counted(points, width, height):
    """How many points are in each pixel, smoothed a little. The first row is the upper one."""
    scale = height / 2.0
    rows, columns = height / 2.0 - points[:, 1] * scale, width / 2.0 + points[:, 0] * scale
    counts, _, _ = np.histogram2d(rows, columns, (height + 2, width + 2), ((-1, height + 1), (-1, width + 1)))
    counts = counts[:-2] + 2.0 * counts[1:-1] + counts[2:]
    return (counts[:, :-2] + 2.0 * counts[:, 1:-1] + counts[:, 2:]) / 16.0


def _light(counts):
    """0 to 1."""
    top = np.quantile(counts[counts > 0.0], 0.985)
    return np.minimum(np.log1p(6.0 * counts / top) / math.log(7.0), 1.0)


def _atoms(points, heat, size, ramp, width, height):
    """Each as a round dot."""
    scale = height / 2.0
    radius, reach = size * scale, math.ceil(size * scale + 1.0)
    picture = np.broadcast_to(GROUND, (height, width, 3)).copy()
    for (px, py), hot in zip(points, heat, strict=True):
        cx, cy = width / 2.0 + px * scale, height / 2.0 - py * scale
        left, top = max(int(cx) - reach, 0), max(int(cy) - reach, 0)
        part = picture[top:int(cy) + reach + 1, left:int(cx) + reach + 1]
        y, x = np.ogrid[top:top + part.shape[0], left:left + part.shape[1]]
        cover = np.clip(radius + 0.5 - np.hypot(x + 0.5 - cx, y + 0.5 - cy), 0.0, 1.0)
        part += cover[..., None] * (ramp[round(255 * float(hot))] - part)
    return picture


@functools.lru_cache(64)
def picture(key: str, width: int, height: int) -> np.ndarray:
    """(height, width, 3) uint8: the picture of a scene, a key of SCENES."""
    spec = SCENES[key]
    ramp = next(palette for palette in PALETTES if palette.name == (spec.palette or "Ember")).ramp.astype(np.float32)
    cloud = DRAWINGS[key](np.random.default_rng(3))
    if key in ATOMS:
        out = _atoms(cloud, ATOMS[key](*cloud.T), SIZES.get(key, 0.046), ramp, width, height)
    elif isinstance(cloud, tuple):
        light = [_light(_counted(points, width, height))[..., None] for points in cloud]
        out = GROUND + sum(part * (np.array(color, np.float32) - GROUND) for part, color in zip(light, CHARGES, strict=True))
    else:
        light = _light(_counted(cloud, width, height))
        weight = np.clip(light / 0.3, 0.0, 1.0)[..., None]
        out = GROUND + weight * (ramp[(255 * light).astype(int)] - GROUND)
    return out.clip(0.0, 255.0).round().astype(np.uint8)
