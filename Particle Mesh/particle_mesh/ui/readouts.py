"""
What the program tells the user all the time, as one table: how large the scene is, how fast it runs, and what holds a
parameter back. How it is shown is up to whoever shows it.
"""
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

from particle_mesh.number_text import format_number
from particle_mesh.physics.lattice import place_area, place_count
from particle_mesh.physics.registry import FINE_ATOMS
from particle_mesh.physics.strokes import disk_limit
from particle_mesh.ui import brush
from particle_mesh.ui.session import Session

# The measured speed is mentioned if it differs from the one that is set by more than this part
NOTEWORTHY = 0.05


class Readout(NamedTuple):
    key: str
    label: str
    help: str
    text: Callable[[Session], str]                  # "": there is nothing to say, leave the row out
    level: Callable[[Session], str] = lambda session: "info"        # "info" | "warning"
    group: str = "Now"                              # "Now" | "Limits", whose texts are whole sentences
    every: float = 0.25                             # seconds between two readings
    detail: bool = True                             # belongs into a list of all of them; else another row says more


# ---------------------------------------------------------------------- what the rows say

def _particles(session):
    engine = session.engine
    return f"{engine.live_count:,} of {engine.capacity():,}"


def _frame_rate(session):
    cap = session.controls.fps_cap
    return f"{session.fps:.1f} FPS ({f'at most {cap:g}' if cap else 'no limit'})" if session.fps else ""


def _time_step(session):
    scale = session.param("time_scale")
    return f"1/{session.settings.fps_target:g} s" + (f" x {scale:.3g}" if scale != 1.0 else "")


def _time_scale(session):
    wanted, measured = session.param("time_scale"), session.speed
    differs = measured > 0.0 and abs(measured - wanted) > NOTEWORTHY * wanted       # 0: paused, or not known yet
    return f"{wanted:.3g}x" + (f", {measured:.2g}x at this frame rate" if differs else "")


def _mesh(session):
    engine, grid = session.engine, session.engine.grid
    if not engine.shows_field:
        return ""
    return f"{grid.width} x {grid.height}, cell {grid.cell_size:g} (x{engine.physics_multiplier})"


def _picture(session):
    picture = session.renderer.picture
    return f"{picture.width} x {picture.height} (x{picture.cell})"


def _crowding(session):
    engine = session.engine
    divided = engine.live_count and engine.potential.crowded and engine.crowding.value >= 2
    return f"Too crowded: force divided by {engine.crowding.value}. Erase some" if divided else ""


def _coarse_atoms(session):
    engine = session.engine
    if not engine.potential.crowded or not engine.solver.has_field:
        return ""
    needed = FINE_ATOMS * engine.grid.cell_size
    if engine.sigma >= needed:
        return ""
    larger = needed <= session.settings.param("sigma").high
    return f"Coarse mesh heats atoms: {f'size {needed:g} or more' if larger else 'use smaller cells'}"


def _sound_speed(session):
    engine = session.engine
    if not engine.has_gas:
        return ""
    used, wanted = engine.solver.sound_speed
    limited = engine.pressure.active and used < wanted
    return f"Limited by the time step: {used:.0f} of {wanted:.0f} units/s" if limited else ""


def _slower_time(session):
    """Springs that cannot be followed in a whole step (engine.step_length)."""
    wanted = session.param("time_scale")
    got = session.step_dt * session.settings.fps_target
    return f"Time runs at most {got:.2g}x with these springs" if got < 0.999 * wanted else ""


def _full_box(session):
    """Walls that stop before they are where they were sent (physics.box.Box.least)."""
    engine = session.engine
    least = engine.box.least(engine) if engine.walls else 0.0
    return f"Full: it gets no smaller than {least:.0f} units" if least > engine.box_size else ""


def _places(session):
    """Of a lattice that a stamp covers."""
    engine = session.engine
    return place_count(brush.shape(session), session.controls.radius / session.camera.zoom, engine.editor.crystal_spacing,
                       engine.editor.lays_squares)


def stamp(session: Session) -> str:
    """What the brush adds, if that is not what its density says."""
    engine = session.engine
    if not engine.potential.lattice:
        limit = disk_limit(engine)
        return f"N-body: a stamp has at most {limit:,} particles" if limit is not None else ""
    places = format_number(_places(session))
    return f"A stamp is a {f'blob of about {places} particles' if engine.potential.near else f'crystal of about {places}'}"


def brush_count(session: Session) -> str:
    """How many particles a click adds, if there is room for them."""
    count = _places(session) if session.engine.potential.lattice else brush.count(session)
    return f"{format_number(count)} particle{'s' * (count != 1)}"


def picture_size(session: Session) -> tuple[int, int] | None:
    """How large the picture would be on the screen, in pixels. None: there is none."""
    pictures = session.pictures
    return pictures.size(session.param("picture_size"), session.free_area()) if pictures.image else None


def picture_count(session: Session) -> str:
    """About how many particles the picture stands for."""
    engine, size, density = session.engine, picture_size(session), session.param("spawn_density")
    if engine.potential.lattice:            # a place for each
        density = 1.0 / place_area(engine.editor.crystal_spacing * session.camera.zoom, engine.editor.lays_squares)
    return f"about {format_number(session.pictures.count(size, density), 2)} particles" if size else ""


def zoom(session: Session) -> str:
    """How large the world is on the screen."""
    zoom = session.camera.zoom
    return f"{zoom * 100.0:.3g}%" if zoom < 10.0 else f"{zoom:.3g}x" if zoom < 100.0 else f"{zoom:.0f}x"


def measured_speed(session: Session) -> str:
    """How fast the time really goes, in a word."""
    if session.playback.paused:
        return "Paused"
    return f"now {session.speed:.2g}x" if session.speed else ""


def _warning(session):
    return "warning"


READOUTS: tuple[Readout, ...] = (
    Readout("count", "Particles", "How many there are", lambda s: format_number(s.engine.live_count), detail=False),
    Readout("room", "Room", "How many particles there is memory for", lambda s: f"of {format_number(s.engine.capacity())}",
            detail=False),
    Readout("particles", "Particles", "How many there are, and how many there is room for", _particles),
    Readout("solver", "Solver", "Particle mesh: forces from a grid, for millions of particles. Exact forces: between all "
            "pairs, for some thousands", lambda s: s.engine.solver.label),
    Readout("frame_rate", "Frame rate", "Frames per second, over the last half second", _frame_rate),
    Readout("frame_time", "Frame", "How long a frame takes, waiting for the frame rate limit included",
            lambda s: f"{1000.0 / s.fps:.1f} ms" if s.fps else ""),
    Readout("time_step", "Time per frame", "Every frame simulates the same time, so time runs faster with more frames per "
            "second", _time_step),
    Readout("time_scale", "Time scale", "What is set, and what comes of it if that is something else", _time_scale),
    Readout("sim_time", "Time", "Simulated since the start of the scene", lambda s: f"{s.engine.sim_time:.2f} s", every=0.1),
    Readout("mesh", "Physics mesh", "Cells of the grid that the forces come from. More of them resolve finer structures",
            _mesh),
    Readout("picture", "Picture", "In pixels, before it is enlarged to the screen", _picture),
    Readout("energy", "Energy", "Its change since the last edit, in percent of what is in the motion. It should stay the same. "
            "If something adds or takes energy, that is named instead",
            lambda s: s.conservation.energy_text if s.engine.live_count else ""),
    Readout("momentum", "Momentum", "The same for the sum of all momenta",
            lambda s: s.conservation.momentum_text if s.engine.live_count else ""),
    Readout("left", "Left the world", "Particles that have left it since the last edit. Nothing comes back from there",
            lambda s: f"{s.conservation.left:,}" if s.conservation.latest is not None else ""),
    Readout("crowding", "Force", "Many particles share one place. With the full force they would fly apart", _crowding,
            _warning, "Limits"),
    Readout("atoms", "Atoms", "The mesh does not resolve atoms of fewer than 20 cells, and heats them. Larger atoms help, or "
            "smaller cells", _coarse_atoms, _warning, "Limits"),
    Readout("step", "Time step", "The force changes the fastest velocities too much within one step, so the energy grows. A "
            "lower time scale helps, or a weaker force", lambda s: s.step_guard.too_large, _warning, "Limits"),
    Readout("springs", "Time scale", "These springs need steps that are shorter than a frame. Softer, less damped or less "
            "sticky ones let the time run faster, and so do slower particles", _slower_time, _warning, "Limits"),
    Readout("box", "Box", "Springs can only be pressed together to half of their area", _full_box, _warning, "Limits"),
    Readout("sound_speed", "Gas", "A stiffer gas would need smaller time steps", _sound_speed, _warning, "Limits"),
    Readout("stamp", "Brush", "What a click adds, if that is not what the density says", stamp, group="Limits"),
)
BY_KEY: Mapping[str, Readout] = MappingProxyType({readout.key: readout for readout in READOUTS})
# Which of them are shown inside a section of the settings, as warnings
NOTES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "force": ("crowding", "atoms", "step", "springs"), "gas": ("sound_speed",), "boundary": ("box",)})


class Readings:
    """The texts of the table, each read again only after its time: nobody can follow numbers that change in every frame."""

    def __init__(self, session: Session):
        self._session = session
        self._now = 0.0
        self._texts: dict[str, tuple[str, float]] = {}      # and when to read them again

    def refresh(self, now: float) -> None:
        """Once per frame. now: seconds."""
        self._now = now

    def text(self, key: str) -> str:
        """Of a row of READOUTS."""
        text, until = self._texts.get(key, ("", -math.inf))
        if self._now >= until:
            readout = BY_KEY[key]
            text = readout.text(self._session)
            # All rows on the same beat, or two that belong together would be of different times
            self._texts[key] = text, (math.floor(self._now / readout.every) + 1) * readout.every
        return text
