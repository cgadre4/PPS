"""
The sizes of the physics mesh and of the picture. Bottom layer, standard library only.
"""
from dataclasses import dataclass

# How much larger than configured the cells can be made: those of the physics mesh and those of the picture
PHYSICS_MULTIPLIERS = (1, 2, 4, 8)
RENDER_MULTIPLIERS = (1, 2, 4)


@dataclass(frozen=True)
class GridSpec:
    """The physics mesh: width x height cells of cell_size world units, with one corner at the world's origin."""
    width: int
    height: int
    cell_size: float

    @property
    def world_w(self) -> float:
        return float(self.width * self.cell_size)

    @property
    def world_h(self) -> float:
        return float(self.height * self.cell_size)

    @property
    def isolated_size(self) -> int:
        """Side S of the zero-padded square FFT that solves the open mesh: twice the longer side, so that every pair
        offset inside the mesh maps to a unique kernel cell."""
        return 2 * max(self.width, self.height)

    def coarsened(self, multiplier: int) -> "GridSpec":
        """The same world with cells `multiplier` times as large. ValueError unless both sides divide evenly."""
        if multiplier < 1 or self.width % multiplier or self.height % multiplier:
            raise ValueError(f"a {self.width} x {self.height} mesh cannot be coarsened by {multiplier}")
        return GridSpec(self.width // multiplier, self.height // multiplier, self.cell_size * multiplier)

    def multipliers(self) -> tuple[int, ...]:
        """Those of PHYSICS_MULTIPLIERS that this mesh can be coarsened by."""
        return tuple(m for m in PHYSICS_MULTIPLIERS if self.width % m == self.height % m == 0)


@dataclass(frozen=True)
class ViewSpec:
    """The picture: the window in screen pixels and the size of a render cell in screen pixels."""
    screen_w: int
    screen_h: int
    cell: int = 1

    @property
    def width(self) -> int:
        """In render cells, like height. Screen pixels that do not fill a cell are left out."""
        return self.screen_w // self.cell

    @property
    def height(self) -> int:
        return self.screen_h // self.cell
