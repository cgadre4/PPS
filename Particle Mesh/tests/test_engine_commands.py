"""Engine commands used by the GUI panel, and the N-body startup cap the engine now applies itself."""
import pytest

from particle_mesh.physics.registry import POTENTIALS
from support import TEST_SETTINGS, WORLD_H, WORLD_W


@pytest.mark.parametrize("kind", [key for key, potential in POTENTIALS.items() if not potential.uses_charge])
def test_set_potential_resets_masses_to_one(make_engine, kind):
    eng = make_engine(500)
    eng.set_potential("coulomb")
    eng.set_potential(kind)
    assert eng.potential_type == kind
    assert bool((eng.masses[:500] == 1).all())


def test_set_potential_coulomb_randomises_charges(make_engine):
    eng = make_engine(2000)
    eng.set_potential("coulomb")
    m = eng.masses[:2000]
    assert bool(((m == 1) | (m == -1)).all())
    assert 0 < int((m == -1).sum()) < 2000
    assert int(eng.masses[2000:].abs().sum()) == 0      # beyond the live prefix untouched


def test_set_potential_rebuilds_kernel(make_engine):
    eng = make_engine(100)
    before = eng.solver.kernel_version
    eng.set_potential("coulomb")
    assert eng.solver.kernel_version == before + 1
    assert eng.solver._field_dirty


def test_set_potential_rejects_unknown(make_engine):
    eng = make_engine(10)
    with pytest.raises(ValueError):
        eng.set_potential("magnetism")
    assert eng.potential_type == "gravity"


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_set_param(make_engine, solver):
    eng = make_engine(10, solver)
    spec = TEST_SETTINGS.param("gravity_range")
    assert eng.set_param("gravity_range", 300) == 300.0 == eng.gravity_range
    assert type(eng.gravity_range) is float
    assert eng.set_param("gravity_range", 1e9) == spec.high and eng.force_params.force_range == float("inf")
    assert eng.set_param("friction", -1.0) == 0.0 == eng.friction
    for key, value in (("brush_radius", 100.0), ("no_such", 1.0), ("gravity", float("nan")), ("gravity", float("inf"))):
        with pytest.raises(ValueError):
            eng.set_param(key, value)
    assert eng.G == eng.settings.param("gravity").default == {"pm": 0.64, "nbody": 64.0}[solver]


def test_pressure_model(make_engine):
    eng = make_engine(10)
    for model in ("isothermal", "polytropic", "none"):
        eng.set_pressure_model(model)
        assert eng.pressure_model == model
    with pytest.raises(ValueError):
        eng.set_pressure_model("steam")


def test_unknown_solver_is_an_error(make_engine):
    """It used to be accepted, and then no step did anything. The settings refuse it now."""
    with pytest.raises(ValueError, match="solver: must be one of"):
        make_engine(10, "tree")


def test_nbody_starts_with_a_count_of_its_own(make_engine):
    """The configured start is a million particles, which N-body cannot hold. It must leave room to paint."""
    assert make_engine(50, "nbody", nbody_initial_particles=70).num_active == 70
    engine = make_engine(50, "nbody", nbody_initial_particles=700, nbody_max_particles=300)     # at most as many as fit
    assert engine.num_active == 300 == engine.capacity()
    assert TEST_SETTINGS.nbody_initial_particles < TEST_SETTINGS.nbody_max_particles / 2


def test_pm_has_no_cap(make_engine):
    n = TEST_SETTINGS.nbody_max_particles + 1
    eng = make_engine(n, "pm")
    assert eng.num_active == n and eng.solver.key == "pm"


def test_erasing_does_not_grow_the_constant_cache(make_engine):
    """The erase brush runs every frame at a new position; it must not leave a cached device constant per call."""
    from particle_mesh.runtime import device as D
    eng = make_engine(1000)
    eng.editor.remove_particles(WORLD_W / 2, WORLD_H / 2, 1.0)
    before = len(D._CONSTS)
    for i in range(50):
        eng.editor.remove_particles(WORLD_W / 2 + 0.37 * i, WORLD_H / 2, 1.0)
    assert len(D._CONSTS) == before
