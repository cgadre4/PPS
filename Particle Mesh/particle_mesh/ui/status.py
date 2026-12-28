"""
What the program tells the user all the time, in sentences: how fast it is, and what holds a parameter back. "" if there is
nothing to say. How they are shown is up to the panel (ui.panel).
"""
from particle_mesh.physics.spawner import crystal_count
from particle_mesh.physics.strokes import disk_limit
from particle_mesh.ui.session import Session


def cap_name(cap: float) -> str:
    """A frame rate cap (Session.fps_caps) as the user reads it."""
    return f"{cap:g}" if cap else "off"


def frame_rate(session: Session) -> str:
    cap = session.controls.fps_cap
    return f"FPS: {session.fps:.1f} ({f'at most {cap:g}' if cap else 'no cap'})"


def crowding(session: Session) -> str:
    """Whether the forces are weaker than set, because many particles share a place."""
    engine = session.engine
    divided = engine.potential.crowded and engine.crowding.value >= 2
    return f"Dense scene: force divided by {engine.crowding.value}" if divided else ""


def sound_speed(session: Session) -> str:
    """Whether the gas is softer than set."""
    engine = session.engine
    used, wanted = engine.solver.sound_speed
    limited = engine.pressure.active and used < wanted
    return f"Limited by the time step: {used:.0f} of {wanted:.0f} units/s" if limited else ""


def stamp(session: Session) -> str:
    """What the brush adds, if that is not what its density says."""
    engine = session.engine
    if not engine.potential.crowded:
        limit = disk_limit(engine)
        return f"N-body: a disk is at most {limit:,} particles" if limit is not None else ""
    places = crystal_count(session.controls.radius / session.camera.zoom, engine.crystal_spacing)
    return f"A stamp is a crystal of about {places} (whatever the density)"
