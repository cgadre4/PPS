"""The mesh and picture sizes everything else is built from."""
import dataclasses

import pytest

from particle_mesh.geometry import PHYSICS_MULTIPLIERS, GridSpec, ViewSpec


def test_grid_sizes():
    grid = GridSpec(2048, 1024, 4.0)
    assert (grid.world_w, grid.world_h) == (8192.0, 4096.0)
    assert isinstance(grid.world_w, float) and isinstance(GridSpec(8, 8, 1).world_w, float)
    assert grid.isolated_size == 4096 == GridSpec(1024, 2048, 4.0).isolated_size


@pytest.mark.parametrize("multiplier", [1, 2, 4, 8])
def test_coarsening_keeps_the_world(multiplier):
    grid = GridSpec(8192, 4096, 1.0)
    coarse = grid.coarsened(multiplier)
    assert coarse == GridSpec(8192 // multiplier, 4096 // multiplier, float(multiplier))
    assert (coarse.world_w, coarse.world_h) == (grid.world_w, grid.world_h)
    assert coarse.isolated_size == grid.isolated_size // multiplier


@pytest.mark.parametrize("width,height,multiplier", [(100, 96, 8), (96, 100, 8), (64, 64, 3), (64, 64, 0), (64, 64, -2)])
def test_a_mesh_that_does_not_divide_cannot_be_coarsened(width, height, multiplier):
    with pytest.raises(ValueError, match="cannot be coarsened"):
        GridSpec(width, height, 1.0).coarsened(multiplier)


def test_the_multipliers_a_mesh_offers():
    assert GridSpec(8192, 8192, 1.0).multipliers() == PHYSICS_MULTIPLIERS == (1, 2, 4, 8)
    assert GridSpec(8192, 100, 1.0).multipliers() == (1, 2, 4) and GridSpec(63, 64, 1.0).multipliers() == (1,)


def test_view_sizes():
    assert (ViewSpec(3840, 2160).width, ViewSpec(3840, 2160).height) == (3840, 2160)
    halved = ViewSpec(641, 360, 2)
    assert (halved.width, halved.height) == (320, 180) and isinstance(halved.width, int)


def test_specs_are_values():
    """Equal and hashable by content, so they can be compared and used in cache keys; nobody can change one."""
    assert GridSpec(8, 8, 1.0) == GridSpec(8, 8, 1.0) and len({ViewSpec(8, 8), ViewSpec(8, 8, 1)}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        GridSpec(8, 8, 1.0).width = 4
