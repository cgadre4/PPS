"""
What the brush puts down, as its settings, the tool and the force allow. For the tools, their rings and what is said about them.
"""
from particle_mesh.number_text import format_number
from particle_mesh.physics.emitters import SHAPES, Shape
from particle_mesh.physics.strokes import disk_limit
from particle_mesh.ui.session import Session

# A nozzle is so many brush radii wide, on each side
MOUTH = 0.35


def pours(session: Session) -> bool:
    """Whether a throw is a stream."""
    return session.controls.throw == "stream" and not session.engine.potential.lattice


def has_nozzle(session: Session) -> bool:
    """Whether the present tool pours."""
    return session.controls.tool == "throw" and pours(session)


def no_shape(session: Session, key: str = "") -> str:
    """Why there is no choice of a shape, or why this one, a key of SHAPES, is none. "": there is one."""
    if session.engine.potential.near:
        return "A blob is equally dense everywhere: a cloud would be a disk" if key == "cloud" else ""
    if session.engine.potential.lattice:
        return f"{session.engine.potential.label} atoms are laid as a round piece of crystal"
    return "A stream comes out of a nozzle" if has_nozzle(session) else ""


def shape(session: Session) -> Shape:
    """Of a stamp."""
    chosen = session.controls.shape
    return SHAPES["disk" if no_shape(session, chosen) else chosen]


def pin_mass(session: Session) -> float:
    """Of the next pin, in particles. In a scene without any it is measured by those that it began with."""
    engine, charge = session.engine, session.controls.brush_charge
    mass = max(1.0, session.controls.pin_mass / 100.0 * (engine.live_count or engine.scene.count))
    negative = charge == "-" or charge == "mixed" and len(engine.pins) % 2 == 1
    return -mass if engine.potential.uses_charge and negative else mass


def pin_note(session: Session) -> str:
    """What such a pin comes to."""
    mass = round(abs(pin_mass(session)))
    return f"It acts like {format_number(mass)} particle{'s' * (mass != 1)}"


def count(session: Session) -> int:
    """Particles in a stamp, as many as its density says, if it is not a crystal."""
    controls, limit = session.controls, disk_limit(session.engine)
    asked = max(1, int(shape(session).area * controls.radius ** 2 * controls.spawn_density))
    return asked if limit is None else min(asked, limit)
