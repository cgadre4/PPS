"""
What the gallery puts behind the UI and how it lays the UI over it, in NumPy: two galaxies passing each other, colour
ramps, blurred glass under the cards. In the application the simulator does all of this on the GPU.
"""
import math

import numpy as np
from PIL import Image

from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.painter import intersect, round_rect_mask
from particle_mesh.ui.kit.ui import Ui

BACKGROUND = (6, 7, 11)
_KNOTS = {
    "Ember": ("0b0415", "4a0c4b", "a11a3c", "e2622a", "f9b244", "fff6d9"),
    "Nebula": ("0a0620", "33197a", "8a2ba8", "e2558f", "f9a486", "fff1e6"),
    "Dusk": ("070b22", "1d3b7c", "6a4fa8", "d8688f", "f6b36c", "fff3d6"),
    "Ice": ("060a1c", "123a78", "1b77b8", "4fb8dc", "aee6ee", "f8feff"),
    "Aurora": ("05101a", "0a3f4c", "0f7a5c", "4fb84c", "c9dc5c", "fdf8d2"),
    "Silver": ("0a0b0f", "33363e", "666a74", "9b9fa9", "cfd2d8", "fcfcfd"),
}


def ramps(n: int = 256) -> dict[str, np.ndarray]:
    """Six sample colour maps, dark to bright, (n, 3) uint8 each."""
    out = {}
    for name, knots in _KNOTS.items():
        colors = np.array([[int(k[i:i + 2], 16) for i in (0, 2, 4)] for k in knots], float)
        at = np.linspace(0, len(knots) - 1, n)
        channels = [np.interp(at, np.arange(len(knots)), channel) for channel in colors.T]
        out[name] = (np.stack(channels, 1) + .5).astype(np.uint8)
    return out


def _disk(rng: np.random.Generator, n: int, centre: np.ndarray, drift: np.ndarray, spin: int,
          size: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities of n particles on circular orbits round one of the two centres."""
    r = size * np.sqrt(rng.uniform(.004, 1, n)) ** 1.35
    a = rng.uniform(0, 2 * math.pi, n)
    around = np.stack((np.cos(a), np.sin(a)), 1)
    speed = np.sqrt(r * r / (r * r + .0025) ** 1.5)
    across = np.stack((-around[:, 1], around[:, 0]), 1) * spin
    wobble = rng.normal(0, .035, (n, 2))
    return (centre + around * r[:, None]).astype(np.float32), \
        (drift + across * speed[:, None] + wobble).astype(np.float32)


def encounter(particles: int = 900_000, steps: int = 137) -> np.ndarray:
    """Positions after two disks have passed each other. Only their centres attract (Toomre and Toomre, 1972)."""
    rng = np.random.default_rng(7)
    centres = np.array([[-.72, -.30], [.72, .30]], np.float32)
    drifts = np.array([[.60, -.13], [-.60, .13]], np.float32)
    halves = [_disk(rng, particles // 2, centres[i], drifts[i], 1, .50) for i in range(2)]
    pos, vel = (np.concatenate(parts) for parts in zip(*halves, strict=True))
    dt = .0105
    for _ in range(steps):
        pull = np.zeros_like(pos)
        for i in range(2):
            d = centres[i] - pos
            pull += d * ((d * d).sum(1) + .0025)[:, None] ** -1.5
        d = centres[1] - centres[0]
        push = d * (float(d @ d) + .02) ** -1.5
        drifts = drifts + dt * np.stack((push, -push))
        vel += dt * pull
        pos += dt * vel
        centres = centres + dt * drifts
    return np.stack((pos @ np.float32([.8, -.6]), pos @ np.float32([.6, .8])), 1)     # turned to fill a wide window


def canvas(width: int, height: int, positions: np.ndarray, ramp: np.ndarray, zoom: float = .40) -> np.ndarray:
    """(height, width, 3) uint8: how many particles are in each pixel, on a logarithmic scale."""
    w, h = width // 2, height // 2
    x, y = positions[:, 0] * zoom * h + w * .45, positions[:, 1] * zoom * h + h * .5
    counts = np.histogram2d(y, x, (h, w), ((0, h), (0, w)))[0].astype(np.float32)
    soft = np.asarray(Image.fromarray(counts).resize((w // 3, h // 3), Image.Resampling.BOX)
                      .resize((w, h), Image.Resampling.BICUBIC)).clip(0)
    level = np.log1p(3 * (.35 * counts + .65 * soft)) / math.log1p(3 * float(np.quantile(soft[soft > .05], .995)))
    index = (level.clip(0, 1) * (len(ramp) - 1)).astype(np.uint8)
    picture = ramp[index] * np.minimum(level * 6, 1)[..., None] + np.array(BACKGROUND) * (1 - np.minimum(level * 6, 1))[
        ..., None]
    image = Image.fromarray(picture.astype(np.uint8))
    return np.asarray(image.resize((width, height), Image.Resampling.BICUBIC)).copy()


def lay_over(picture: np.ndarray, ui: Ui, dirty: list[Dirty], glass: bool = True) -> np.ndarray:
    """The picture with the UI on it. dirty: the first list of a Ui, which holds all of every layer."""
    out = picture.astype(np.float32)
    height, width = out.shape[:2]
    if glass:
        small = Image.fromarray(picture).resize((width // 16, height // 16), Image.Resampling.BOX)
        blurred = np.asarray(small.resize((width // 48, height // 48), Image.Resampling.BICUBIC)
                             .resize((width, height), Image.Resampling.BICUBIC), np.float32)
        for panel in ui.panels:
            if panel.visible and (part := intersect(panel.box, (0, 0, width, height))):
                x0, y0, x1, y1 = part
                mask = round_rect_mask(*panel.size, panel.radius * ui.scale)[:y1 - y0, :x1 - x0, None] / 255
                out[y0:y1, x0:x1] += (blurred[y0:y1, x0:x1] - out[y0:y1, x0:x1]) * mask
    for _, x, y, pixels in dirty:
        h, w = pixels.shape[:2]
        below = out[y:y + h, x:x + w]
        below[...] = pixels[..., :3] + below * (1 - pixels[..., 3:] / 255)
    return (out + .5).clip(0, 255).astype(np.uint8)
