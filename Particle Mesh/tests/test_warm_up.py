"""No first use of anything stalls a frame: warm_up() has compiled every kernel that the app can launch."""
import importlib
import itertools
import pkgutil

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from particle_mesh import kernels as K
from particle_mesh.kernels import taichi_launch
from particle_mesh.kernels.interface import SUMS
from particle_mesh.kernels.taichi_near import GROUP
from particle_mesh.physics.snapshots import snapshot
from particle_mesh.physics.strokes import Stroke
from particle_mesh.physics.warm_up import steps
from particle_mesh.render import footprint
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.ggui_window import join
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.view_state import ViewState
from support import DEVICE, FIELD_FORCES, add_disk, make_session

pytestmark = [pytest.mark.machine,
              pytest.mark.skipif(DEVICE.type != "cuda" or not K.make_backend(DEVICE).fused,
                                 reason="elsewhere other kernels are used, or none")]

# Every Taichi kernel of the package, with the values its template arguments can take. A new kernel needs an entry here
# and in a warm_up().
# When springs are chosen: a start is a second shorter without them
NEAR_KERNELS = {"load_kernel": [()], "group_kernel": [(count,) for count in range(1, GROUP + 1)], "store_kernel": [()]}
PM_KERNELS = {
    "advance_local_kernel": list(itertools.product((True, False), (True, False))),
    "deposit_kernel": [()],
    "deposit_local_kernel": [()],
    "hold_kernel": [()],
    "mark_occupied_kernel": [()],
    "measure_kernel": [()],
    "orbit_kernel": [(indexed, gas) for indexed in (True, False) for gas in (True, False)],
    "park_disk_kernel": [(True,), (False,)],
    "smooth_kernel": [(True,), (False,)],
    "sort_keys_kernel": [()],
    "splat_view_kernel": [()],
    "splat_sums_kernel": [(what,) for what in range(len(SUMS))],
    "tidy_disk_kernel": [()],
    "column_conv": [()],                # these two on the 8192 mesh only
    "inverse_rows": [()],
}
NBODY_KERNELS = {"nbody_accel_kernel": [(row.taichi_kind, row.uses_charge, screened) for row in FIELD_FORCES.values()
                                        for screened in (True, False)], "mark_occupied_kernel": [()],
                 "hold_kernel": [()], "splat_view_kernel": [()], "splat_sums_kernel": PM_KERNELS["splat_sums_kernel"]}
NOT_ON_CUDA = {"advance_kernel"}
ON_REQUEST = {"column_conv_4096"}        # solver.prepare_faster()


def taichi_kernels():
    """name -> kernel, for every @ti.kernel in the kernel modules."""
    found = {}
    for module in pkgutil.iter_modules(K.__path__):
        if module.name.startswith("taichi_"):
            members = vars(importlib.import_module(f"{K.__name__}.{module.name}"))
            found |= {name: value for name, value in members.items() if hasattr(value, "_is_wrapped_kernel")}
    return found


@pytest.fixture
def compiled(monkeypatch):
    """What taichi_launch has compiled since the start of the test: a set of (kernel, templates)."""
    monkeypatch.setattr(taichi_launch, "_COMPILED", set())
    return lambda: taichi_launch._COMPILED


def test_every_kernel_is_known():
    assert set(taichi_kernels()) == {*PM_KERNELS, *NBODY_KERNELS, *NEAR_KERNELS, *NOT_ON_CUDA, *ON_REQUEST}


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_warm_up_compiles_every_kernel(make_machine_engine, compiled, solver):
    eng = make_machine_engine(100, solver)
    eng.warm_up()
    expected = dict(PM_KERNELS if solver == "pm" else NBODY_KERNELS)
    if solver == "pm" and eng.solver.convolution.name != "taichi":
        del expected["column_conv"], expected["inverse_rows"]
    kernels = taichi_kernels()
    assert compiled() == {(kernels[name], templates) for name, all_of_them in expected.items()
                          for templates in all_of_them}
    eng.set_physics_multiplier(2)       # the tiles of another mesh need no other variant
    assert len(compiled()) == sum(map(len, expected.values()))


@pytest.mark.parametrize("solver,gas", [("pm", "none"), ("pm", "isothermal"), ("nbody", "none")])
def test_the_first_part_is_enough_for_the_first_frames(make_machine_engine, compiled, solver, gas):
    """The rest comes while they run, a part per frame, and what one of them needs sooner is not compiled again."""
    eng = make_machine_engine(0, solver)
    if gas != "none":
        eng.set_pressure_model(gas)
    window = SimulationCamera(eng.settings.width, eng.settings.height, eng.universe_w, eng.universe_h).window(
        eng.settings.width, eng.settings.height, 1)
    parts = steps(eng)
    next(parts)
    done = set(compiled())
    if solver == "pm" and eng.solver.convolution.name == "taichi":
        loaded = {kernel.__name__ for kernel, _ in done}
        assert {"column_conv", "inverse_rows"} <= loaded, "0.7 s, which the first frames would show"
    eng.precompute_kernel()
    add_disk(eng, eng.universe_w / 2, eng.universe_h / 2, 100.0, count=2000)
    for _ in range(3):
        if eng.step(1e-3, window) is None:
            eng.kernels.splat_view(eng.pos, eng.num_active, window)
    late = {kernel.__name__ for kernel, _ in compiled() - done}
    assert late <= ({"splat_view_kernel"} if solver == "nbody" else set())
    names = list(parts)
    assert len(names) == len(set(names)) < 40 and all(names)
    before = set(compiled())
    eng.warm_up()
    assert compiled() == before


def test_the_views_are_as_they_were_after_a_part(make_machine_engine):
    """The parts come between frames: the range of the potential on the screen and its grid must not begin anew."""
    eng = make_machine_engine(2000)
    camera = SimulationCamera(eng.settings.width, eng.settings.height, eng.universe_w, eng.universe_h)
    renderer, colors = MeshRenderer(eng.kernels, eng.settings, overlap=True), Palettes(eng.device).get(0)
    view = ViewState(show_potential=True)
    eng.precompute_kernel()
    eng.step(1e-3)
    renderer._image(eng, camera, colors, view)
    kept = renderer._potential, renderer._arrows, renderer._view_grid, renderer.scale, renderer._potential.scale
    list(renderer.warm_up(eng, camera, colors, view))
    now = renderer._potential, renderer._arrows, renderer._view_grid, renderer.scale, renderer._potential.scale
    assert all(a is b for a, b in zip(kept, now, strict=True))


def test_nothing_is_left_to_compile_for_a_frame(make_machine_engine, compiled):
    eng = make_machine_engine(2000)
    settings = eng.settings
    camera = SimulationCamera(settings.width, settings.height, eng.universe_w, eng.universe_h)
    renderer = MeshRenderer(eng.kernels, settings, overlap=True)
    colors = Palettes(eng.device).get(0)
    eng.warm_up()
    eng.precompute_kernel()
    before = eng.pos[:2000].clone()
    list(renderer.warm_up(eng, camera, colors, ViewState()))
    assert eng.num_active == 2000 and torch.equal(eng.pos[:2000], before) and eng.step_count == 0
    while not eng.prepare_potential("springs"):
        pass
    done = set(compiled())
    eng.sorting.interval = 1
    for potential, gas in (("gravity", "none"), ("coulomb", "isothermal"), ("lennard_jones", "polytropic"), ("springs", "none")):
        eng.set_potential(potential)
        eng.set_pressure_model(gas)
        for window in (renderer.window(camera), None):
            add_disk(eng, eng.universe_w / 2, eng.universe_h / 2, 100.0, count=100, vel_mult=1.0)
            eng.step(1e-3, window)
            eng.editor.remove_particles(eng.universe_w / 2, eng.universe_h / 2, 50.0)
            eng.kernels.splat_view(eng.pos, eng.num_active, renderer.window(camera))
            for what in SUMS:
                eng.kernels.splat_sums(eng.particles, renderer.window(camera), what)
    assert compiled() == done


@pytest.mark.parametrize("scene", [False, True])
@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_springs_are_compiled_when_they_are_chosen(make_machine_engine, compiled, solver, scene):
    """A part per frame, while the scene goes on and a message says so, also for the scene that has them. The start does it if it
    is with springs."""
    eng = make_machine_engine(2000, solver)
    session, kernels = make_session(eng, palettes=Palettes(eng.device)), taichi_kernels()
    expected = {(kernels[name], templates) for name, all_of_them in NEAR_KERNELS.items() for templates in all_of_them}
    session.load_scene("springs") if scene else session.set_potential("springs")
    texts = [notice.text for notice in session.notices.showing]
    assert eng.potential_type == "gravity" and "Getting ready: springs" in texts
    sizes = []
    while eng.potential_type == "gravity":
        sizes.append(len(compiled() & expected))
        session.pending.look()
        assert len(sizes) < 20
    assert sizes[:5] == [0, 1, 2, 3, 4] and expected <= compiled()
    assert "Getting ready: springs" not in [notice.text for notice in session.notices.showing]
    assert eng.scene.key == ("springs" if scene else "rectangle")
    taichi_launch._COMPILED.clear()
    other = make_machine_engine(0, solver)
    other.set_potential("springs")
    other.warm_up()
    assert expected <= compiled()


class Operations(TorchDispatchMode):
    """Collects the names of the torch operations that run."""

    def __init__(self):
        super().__init__()
        self.names = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.add(str(func))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_the_first_stroke_has_no_operations_of_its_own(make_machine_engine, solver):
    """Nor has the first change to charges. The first stroke of a session took 10 ms longer than the others."""
    eng = make_machine_engine(3000, solver)
    centre = eng.universe_w / 2, eng.universe_h / 2
    with Operations() as warmed:
        eng.warm_up()
        eng.precompute_kernel()
        for _ in range(3):
            eng.step(1e-3)
        snapshot(eng)                                  # before every edit
    late = {}
    for potential in ("gravity", "coulomb"):
        for even in (False, True):
            eng.uniform_spawn = even
            with Operations() as used:
                eng.set_potential(potential)
                stroke = Stroke(eng, 100.0, 200, vel_mult=1.0, charge="mixed")
                stroke.begin(*centre)
                for _ in range(3):
                    eng.step(1e-3)
                    stroke.spray(centre[0] + 60.0, centre[1], 0.3)
                stroke.end()
                eng.step(1e-3)
            late |= {name: (potential, even) for name in used.names - warmed.names}
    late.pop("aten._local_scalar_dense.default", None)      # a count that has arrived is read, on the host
    assert not late


def test_no_view_has_operations_of_its_own(make_machine_engine):
    """torch loads the code of an operation when it is first used, so warm_up has to have used all of them, although it
    runs before there is a field to show."""
    eng = make_machine_engine(3000)
    settings = eng.settings
    camera = SimulationCamera(settings.width, settings.height, eng.universe_w, eng.universe_h)
    renderer = MeshRenderer(eng.kernels, settings, overlap=True, shader=True, indexed=True, glass=True)
    colors = Palettes(eng.device).get(0)
    footprint._weights.cache_clear()                    # from other tests
    with Operations() as warmed:
        eng.warm_up()
        list(renderer.warm_up(eng, camera, colors, ViewState()))
        assert renderer._potential.scale is None and renderer._arrows.range.values is None   # nothing of it is left
        assert renderer._view_grid is None
        renderer._image(eng, camera, colors, ViewState())           # what the first frame shows
    late = {}
    for potential, gas in (("gravity", "none"), ("coulomb", "isothermal")):
        eng.set_potential(potential)
        eng.set_pressure_model(gas)
        eng.step(1e-3)
        for view, zoom in ((ViewState(show_potential=True), 1.0), (ViewState(show_potential=True), camera.min_zoom),
                           (ViewState(), 1.0),                              # the other two: as with many particles
                           (ViewState(dot_size=0.0), 1.0), (ViewState(color_by="spread", dot_size=0.0), 1.0)):
            camera.zoom_around_mouse(settings.width / 2, settings.height / 2, zoom / camera.zoom)
            with Operations() as used:
                for _ in range(6):                      # in one of them the ranges are measured again
                    image = renderer._image(eng, camera, colors, view)
                    join(image, renderer._glass.picture(image, None, object()))
                    assert renderer._arrows.vertices(eng, renderer.window(camera)) is not None
            assert not view.show_potential or renderer.legend.quantity == "Potential"
            late |= {name: (potential, view.show_potential) for name in used.names - warmed.names}
    assert not late
