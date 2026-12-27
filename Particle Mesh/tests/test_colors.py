"""How values become the colours of the potential view."""
import torch

from particle_mesh.render.colormap import colorize
from support import DEVICE


def test_values_become_colours_by_their_logarithm():
    grey = torch.arange(256.0, device=DEVICE)[:, None].expand(256, 3)
    values = torch.tensor([0.0, 1.0, 10.0, 100.0, 1e3, 1e5], device=DEVICE)
    red = colorize(values, grey, 1.0, 3.0) & 0xFF
    assert red.tolist() == [0, 0, 1, 128, 255, 255]         # log10(value + 0.1), and nothing for nothing
