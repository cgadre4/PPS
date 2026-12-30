"""
What the brush puts down, as its settings, the tool and the force allow. For the tools, their rings and what is said about them.
"""
from particle_mesh.physics.emitters import SHAPES, Shape
from particle_mesh.physics.strokes import disk_limit
from particle_mesh.ui.session import Session

# A nozzle is so many brush radii wide, on each side
MOUTH = 0.35


def pours(session: Session) -> bool:
    """Whether a throw is a stream."""
    return session.controls.throw == "stream" and not session.engine.potential.crowded


def has_nozzle(session: Session) -> bool:
    """Whether the present tool pours."""
    return session.controls.tool == "throw" and pours(session)


def no_shape(session: Session) -> str:
    """Why there is no choice of a shape. "": there is one."""
    if session.engine.potential.crowded:
        return f"{session.engine.potential.label} atoms are laid as a round piece of crystal"
    return "A stream comes out of a nozzle" if has_nozzle(session) else ""


def shape(session: Session) -> Shape:
    """Of a stamp."""
    return SHAPES["disk" if no_shape(session) else session.controls.shape]


def count(session: Session) -> int:
    """Particles in a stamp, as many as its density says, if it is not a crystal."""
    controls, limit = session.controls, disk_limit(session.engine)
    asked = max(1, int(shape(session).area * controls.radius ** 2 * controls.spawn_density))
    return asked if limit is None else min(asked, limit)
