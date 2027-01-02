"""Nothing a frame does may wait for the GPU: with overlapped presentation (render.frame_presenter) a single wait costs
the whole overlap. Work is queued on the GPU, then the call has to return while that work still runs."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.interface import ToolForce
from particle_mesh.physics.conservation import Conservation
from particle_mesh.physics.emitters import SHAPES, Stream
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.physics.history import History
from particle_mesh.physics.kernel_build import STAGES
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.snapshots import snapshot
from particle_mesh.physics.step_guard import StepGuard
from particle_mesh.physics.strokes import Stroke, pour
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.compose import UiPlane
from particle_mesh.render.follow import EVERY
from particle_mesh.render.legend import LegendRamp
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.ring import Ring
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.runtime.device import host_buffer
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.ui.kit.events import PointerState
from particle_mesh.ui.store import PIECE, ROW
from particle_mesh.view_state import ViewState
from support import DEVICE, add_disk, make_session

# With the machine's settings: the field solve of the 8192 mesh is not the one of the smaller meshes
pytestmark = [pytest.mark.machine,
              pytest.mark.skipif(DEVICE.type != "cuda" or not K.make_backend(DEVICE).fused,
                                 reason="frames overlap on CUDA with the fused kernels only")]
LOAD_MS = 20.0, 80.0            # at least, and at most to begin with


@pytest.fixture(scope="module")
def queue_work():
    """A function that queues about so many ms of GPU work, and returns an event that completes with it."""
    a = torch.rand((4000, 4000), device=DEVICE)
    out = torch.empty_like(a)
    torch.mm(a, a, out=out)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(10):
        torch.mm(a, a, out=out)
    end.record()
    end.synchronize()
    each = start.elapsed_time(end) / 10

    def queue(ms=LOAD_MS[1]):
        for _ in range(max(1, round(ms / each))):
            torch.mm(a, a, out=out)
        event = torch.cuda.Event()
        event.record()
        return event
    return queue


def _load_for(seconds):
    """So many ms of work that a call which takes this long by itself ends well before it."""
    return min(max(LOAD_MS[0], 6e3 * seconds), LOAD_MS[1])


def waits(call, queue_work):
    """Whether call() waits for the GPU. A stalled CPU looks the same, so only three waits out of three count. The GPU is kept
    busy for several times as long as the call takes by itself, and each time twice as long: a call that waits always takes longer
    than that, one that a busy computer slows down does not."""
    for _ in range(2):              # compile kernels and fill caches first
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
    load = _load_for(time.perf_counter() - start)
    for _ in range(3):
        torch.cuda.synchronize()
        event = queue_work(load)
        call()
        if not event.query():
            return False
        load *= 2.0
    return True


class Scene:
    """An engine with a renderer and a camera, and the things that can happen in a frame."""

    def __init__(self, eng):
        self.eng = eng
        eng.precompute_kernel()
        self.camera = SimulationCamera(eng.settings.width, eng.settings.height, eng.universe_w, eng.universe_h)
        self.renderer = MR.MeshRenderer(eng.kernels, eng.settings, overlap=True, shader=True, indexed=True, glass=True)
        self.palettes = Palettes(eng.device)
        self.palette = 0
        self.view = ViewState.from_settings(eng.settings)
        self.centre = eng.universe_w / 2, eng.universe_h / 2
        self.zoom_in = False
        self.interface = None

    def step(self):
        return self.eng.step(1e-3, self.renderer.window(self.camera))

    def draw(self):
        """Everything of a density frame up to GGUI's hand-off, which has to wait for the frame before."""
        colors = self.palettes.get(self.palette)
        image = self.renderer._image(self.eng, self.camera, colors, self.view, self.step())
        look = self.renderer._look(self.eng, colors, self.view)
        self.renderer._submit(image, None, self.interface, self.renderer.window(self.camera), look)

    def draw_with_torch(self):
        """The interface too: a card that has changed, a layer, the brush."""
        if self.renderer.shader:
            self.renderer = MR.MeshRenderer(self.eng.kernels, self.eng.settings, overlap=True)
            self.interface = UiPlane(self.camera.width, self.camera.height, self.eng.device)
        self.draw_with_an_interface()

    def draw_with_tiles(self):
        """The same with the interface in the shader of the window."""
        if self.interface is None:
            self.interface = UiTiles(self.camera.width, self.camera.height, 1.0)
            screen = np.zeros((self.camera.height, self.camera.width, 4), np.uint8)
            self.interface.put(SimpleNamespace(x=0, y=0, pixels=screen))
        self.draw_with_an_interface()

    def draw_with_the_cards(self):
        """The real ones, over glass: a slider moves, sections and cards come and go, there is something to tell, and a
        button is lighting up."""
        if not hasattr(self, "app_ui"):
            session = make_session(self.eng, camera=self.camera, renderer=self.renderer, palettes=self.palettes)
            self.app_ui, self.now = AppUi(session), 0.0
            self.interface = UiTiles(self.camera.width, self.camera.height, self.app_ui.ui.scale)
        controls, notices = self.app_ui.session.controls, self.app_ui.session.notices
        controls.radius += 1.0
        controls.ui_open = not controls.ui_open
        notices.say("There is something to tell")
        self.now += 1.0
        button = self.app_ui.ui.find("more") if self.app_ui.ui.cards.is_open else self.app_ui.ui.find("toggle_panel")
        self.app_ui.pointer(PointerState(*button.centre(), time=self.now), True)
        self.app_ui.draw(self.interface, self.now)
        self.now += 0.02
        self.app_ui.pointer(PointerState(0.0, 0.0, time=self.now), True)
        self.app_ui.draw(self.interface, self.now)
        self.draw()

    def draw_with_cards_of_another_size(self):
        """Those that take the place of the ones on the screen: another texture. They have been painted before that."""
        self.draw_with_the_cards()
        if not hasattr(self, "others"):
            self.app_ui.session.controls.ui_scale = 1.2
            app_ui = AppUi(self.app_ui.session, before=self.app_ui)
            self.others = app_ui, UiTiles(self.camera.width, self.camera.height, app_ui.ui.scale)
            while not app_ui.complete:
                app_ui.draw(self.others[1], self.now)
        (self.app_ui, self.interface), self.others = self.others, (self.app_ui, self.interface)
        self.interface.make_room()
        self.app_ui.begin()
        self.draw_with_the_cards()

    def draw_with_an_interface(self):
        self.shade = 255 - getattr(self, "shade", 128)
        part = SimpleNamespace(x=100, y=100, pixels=np.full((300, 200, 4), self.shade, np.uint8), of=(100, 100, 300, 400))
        self.interface.put(part)
        self.interface.show("menu", part)
        self.interface.dim(0.5)
        self.interface.ring(Ring((500.0, 600.0), 200.0, (122, 184, 255)))
        self.draw()

    def save_the_scene(self):
        """The frame in which a save begins: the copy on the device, and the first piece to the host."""
        if not hasattr(self, "session"):
            self.session = make_session(self.eng, camera=self.camera, renderer=self.renderer, palettes=self.palettes)
            self.session.store._buffers = [host_buffer((PIECE * ROW,), torch.uint8) for _ in range(2)]      # by the thread
            self.eng.settle()
        self.session.store._begin(self.session, "never written.npz", 1e12)
        self.session.store._next(self.session)
        self.step()

    def zoom(self):
        self.zoom_in = not self.zoom_in
        self.camera.zoom_around_mouse(self.camera.width / 3, self.camera.height / 3, 2.0 if self.zoom_in else 1.0 / 1.9)

    def zoom_and_draw(self):
        self.zoom()
        self.draw()

    def zoom_deeper_and_draw(self):
        """Dots of another size in every frame."""
        self.camera.zoom_around_mouse(self.camera.width / 3, self.camera.height / 3, 1.3 if self.camera.zoom > 7.0 else 8.0)
        self.draw()

    def draw_without_dots(self):
        self.view.dot_size = 0.0
        self.draw()

    def change_palette_and_draw(self):
        self.palette = self.palettes.cycle(self.palette)
        self.draw()

    def measure_the_exposure(self):
        """In one of these frames a measurement begins, in another it is collected."""
        for _ in range(EVERY + 1):
            self.renderer._density_image(self.step(), self.eng, self.camera, self.palettes.get(0), self.view)

    def draw_a_new_scene(self):
        """The exposure jumps to the next measurement."""
        self.eng.clear()
        add_disk(self.eng, *self.centre, 200.0, count=2000)
        self.draw()

    def drag_the_exposure(self):
        """Another colour table in every frame."""
        self.view.exposure = (self.view.exposure + 0.1) % 2.0
        self.view.contrast = 1.0 + self.view.exposure / 10.0
        self.draw()

    def drag_the_exposure_zoomed_out(self):
        """And one that averages. Without dots, as in a scene of many particles."""
        self.view.dot_size = 0.0
        if self.camera.zoom == 1.0:
            self.camera.zoom_around_mouse(100.0, 100.0, 0.7)
        self.drag_the_exposure()

    def measure_density_and_speed(self):
        self._measure_modes("density", "speed")

    def measure_direction_and_spread(self):
        self._measure_modes("direction", "spread")

    def _measure_modes(self, *keys):
        """In dots and without: each mode begins a scale of its own, follows it and keeps it. Not more of them at once: a CPU that
        is 1,000 calls ahead of the GPU waits for it, whatever they are."""
        self.view.dot_size = 0.0 if self.zoom_in else 6.0
        self.zoom_in = not self.zoom_in
        for key in keys:
            self.measure(key)

    def measure(self, mode):
        self.view.color_by = mode
        for _ in range(EVERY + 1):
            self.renderer._density_image(self.step(), self.eng, self.camera, self.palettes.get(0), self.view)

    def draw_charges(self):
        if self.eng.potential_type != "coulomb":
            self.eng.set_potential("coulomb")
        self.draw()

    def draw_a_crowd_of_charges(self):
        """With means over neighbourhoods, as in a scene of many. Also the frame in which their scale is measured."""
        self.view.dot_size = 0.0
        if self.eng.potential_type != "coulomb":
            self.eng.set_potential("coulomb")
        self.measure("charge")

    def fit_and_draw_the_edge(self):
        self.eng.particles.extent()
        self.camera.zoom_around_mouse(0.0, 0.0, 1e-9)
        self.draw()

    def zoom_with_arrows(self):
        self.zoom()
        self.renderer._arrows.vertices(self.eng, self.renderer.window(self.camera))

    def cover_the_arrows(self):
        """A card appears or goes, and the legend asks for its colours, as it does with every new palette."""
        self.covered = not getattr(self, "covered", False)
        self.renderer.set_covered([(100.0, 100.0, 400.0, 300.0)] if self.covered else [])
        self.palette = self.palettes.cycle(self.palette)
        self.draw()
        self.ramp = getattr(self, "ramp", None) or LegendRamp()
        self.ramp.poll(self.renderer.scale)
        self.renderer._arrows.vertices(self.eng, self.renderer.window(self.camera))

    def measure_the_forces(self):
        """In the frames of a measurement of what the arrows show, with a uniform field."""
        self.eng.uniform_gravity_mag = 50.0
        for _ in range(EVERY + 1):
            self.step()
            self.renderer._arrows.vertices(self.eng, self.renderer.window(self.camera))

    def zoom_the_potential(self):
        self.zoom()
        self.renderer._potential_image(self.eng, self.camera, self.palettes.get(0), self.view)

    def measure_the_potential(self):
        """In dots of a frame: its range is measured, collected and followed."""
        for _ in range(EVERY + 1):
            self.eng.step(1e-3)
            self.renderer._potential_image(self.eng, self.camera, self.palettes.get(0), self.view)

    def paint(self):
        add_disk(self.eng, *self.centre, 200.0, count=2000, vel_mult=1.0)
        self.step()

    def refresh(self):
        """A frame while paused: a painted disk gets its speeds, and the arrows follow a slider of the forces."""
        add_disk(self.eng, *self.centre, 200.0, count=2000, vel_mult=1.0)
        self.eng.softening_length += 0.01
        self.eng.refresh(1e-3, need_field=True)
        window = self.renderer.window(self.camera)
        counts = self.eng.kernels.splat_view(self.eng.pos, self.eng.num_active, window)
        self.renderer._density_image(counts, self.eng, self.camera, self.palettes.get(0), self.view)
        self.renderer._arrows.vertices(self.eng, self.renderer.window(self.camera))

    def refresh_with_pressure(self):
        self.eng.set_pressure_model("isothermal")
        self.eng.sound_speed *= 0.98
        self.eng.refresh(1e-3, need_field=True)

    def add_a_picture(self):
        """Two pieces of one. The second finds that the first is still being read, and leaves it at that."""
        points = np.full((50_000, 2), 4000.0, np.float32)
        for _ in range(2):
            self.eng.editor.add_points(points)
        self.step()

    def edit_and_undo(self):
        """The first frame of a click, and undoing it. Restoring asks for a sort, which must not wait either."""
        self.history = getattr(self, "history", None) or History(self.eng, 2 ** 30)
        self.eng.sorting.interval = 50
        self.history.record("paint")
        self.paint()
        self.history.undo()
        self.step()

    def paint_charges(self):
        if self.eng.potential_type != "coulomb":
            self.eng.set_potential("coulomb")
        add_disk(self.eng, *self.centre, 200.0, count=2000, vel_mult=1.0, charge="mixed")
        self.step()

    def sort_while_the_gpu_is_behind(self):
        """Three steps, a sort due in every one. Whatever was under way, one of them finishes or begins a sort and the last
        one finds a sort that the GPU has not even started."""
        self.eng.sorting.interval = 1
        for _ in range(3):
            self.step()

    def draw_while_sorting(self):
        self.eng.sorting.interval = 1
        self.draw()

    def spray(self, radius=200.0, seconds=0.1):
        """A frame of a drag."""
        if not hasattr(self, "stroke"):
            self.stroke, self.dragged = Stroke(self.eng, radius, 20000, vel_mult=1.0), 0.0
            self.stroke.begin(self.centre[0] - 500.0, self.centre[1])
        self.dragged += 50.0
        self.stroke.spray(self.centre[0] - 500.0 + self.dragged, self.centre[1], seconds)
        self.step()

    def spray_while_sorting(self):
        """The slots of the stroke are corrected by every sort."""
        self.eng.sorting.interval = 1
        for _ in range(3):
            self.spray()

    def spray_over_the_edge(self):
        self.centre = 500.0, self.centre[1]
        self.spray()

    def erase(self):
        self.eng.editor.remove_particles(*self.centre, 100.0)
        self.step()

    def lennard_jones(self):
        if self.eng.potential_type != "lennard_jones":
            self.eng.set_potential("lennard_jones")
        self.step()

    def warm_atoms(self):
        """Kept at a temperature, also while a hand holds some of them."""
        self.eng.set_param("temperature", 1.0)
        self.lennard_jones()
        self.hold((False,))

    def drag_a_mass(self):
        """New blobs in every frame, a small one and one that is partly beyond the edge."""
        steps = self.eng.step_count
        self.eng.pins.items = Pin(*self.centre, 1e4 + steps), Pin(10.0, 10.0, 1e6 * 2.0 ** (steps % 7))
        self.step()

    def follow_what_is_conserved(self):
        """All frames of a measurement, and a look at the length of the step."""
        self.watch = getattr(self, "watch", None) or (Conservation(), StepGuard())
        for _ in range(8):
            self.now = getattr(self, "now", 0.0) + 0.2
            self.step()
            self.watch[0].update(self.eng, self.now)
            self.watch[1].update(self.eng)
        self.watch[1]._next = 0

    def look_at_pins(self):
        """A new one in every frame, alone and among the arrows."""
        for arrows in False, True:
            self.eng.pins.items = Pin(*self.centre, 1e4), Pin(self.centre[0] + 1.0 + self.eng.step_count % 50, 900.0, -1e4)
            self.view.show_field = arrows
            self.draw()
        self.view.show_field = False
        self.eng.pins.clear()

    def throw(self):
        """The frame in which each of the shapes flies off, one of them partly beyond the edge."""
        for k, shape in enumerate(SHAPES.values()):
            stroke = Stroke(self.eng, 200.0, 2000, 1.0, shape=shape, angle=0.5, drift=(50.0, 20.0 * k))
            stroke.begin(self.centre[0] if k else 100.0, self.centre[1])
            stroke.end()
        self.step()

    def pour(self):
        """Frames of a stream, one of them over the edge."""
        for mouth in self.centre, (20.0, self.centre[1]):
            pour(self.eng, Stream(2e5, 300.0, 1.0, 0.2, 100.0), mouth, 0.01)
            self.step()

    def stir(self):
        speed = self.eng.potential.speed_scale(self.eng.force_params, self.eng.num_active)
        self.eng.tool_force = FORCE_TOOLS["stir"].make(*self.centre, 300.0, (100.0, 0.0), 1.0, speed)
        self.step()

    def hold(self, ways=(False, True, None)):
        """The press, three frames of carrying and the release, first as they were, then at rest, and then thrown (None)."""
        hand = self.eng.hand
        for at_rest in ways:
            hand.take(self.eng, *self.centre, 300.0)
            for i in range(3):
                hand.carry(self.eng, self.centre[0] + 20.0 * (i + 1), self.centre[1])
                self.step()
            hand.let_go(self.eng, at_rest=bool(at_rest), velocity=(50.0, 0.0) if at_rest is None else None)
            self.step()
        self.draw()

    def springs(self):
        """A blob under a tool, one more on it, and a part that is erased, while the order of all is being looked for."""
        self.eng.set_potential("springs")
        self.eng.sorting.interval = 1
        add_disk(self.eng, self.centre[0] + 900.0 + self.eng.step_count % 50, self.centre[1], 60.0)
        self.stir()
        self.erase()
        self.draw()

    def paint_a_blob(self):
        """A drag: one body that stands still meanwhile, beside another that is in the way."""
        self.eng.set_potential("springs")
        if not hasattr(self, "stroke"):
            add_disk(self.eng, *self.centre, 100.0)
        self.spray(60.0)
        self.draw()

    def hold_springs(self):
        self.eng.set_potential("springs")
        self.hold()

    def sort_while_holding(self):
        """The mark travels with the particles."""
        self.eng.sorting.interval = 1
        self.hold((False,))

    def draw_with_walls(self):
        """They come in, to another place in every frame, and the matter is looked for again and again."""
        self.eng.walls = True
        self.eng.set_param("box_size", 3000.0 - self.eng.step_count % 50)
        for _ in range(3):
            self.step()
            self.eng.box._rests = True
        self.draw()

    def paint_with_walls_and_a_gas(self):
        """Across a wall, while they move."""
        self.eng.walls = True
        self.eng.set_pressure_model("isothermal")
        self.eng.set_param("box_size", 3000.0 - self.eng.step_count % 50)
        add_disk(self.eng, *self.eng.particles.bounds[:2], 200.0, count=2000, vel_mult=1.0)
        self.step()

    def paint_over_the_edge(self):
        add_disk(self.eng, 10.0, self.centre[1], 200.0, count=2000, vel_mult=1.0)
        self.step()

    def lennard_jones_stroke(self):
        """A drag: every frame offers places that are new, some of them taken by the particles of the scene."""
        self.lennard_jones()
        self.spray(150.0, 1.0)
        self.eng.editor.end_erasing()
        self.step()

    def drag_softening_with_pressure(self):
        self.eng.set_pressure_model("isothermal")
        self.eng.softening_length += 0.01
        self.eng.solver._smooth_key = None       # as if that were a new smoothing length every time
        self.step()


@pytest.mark.parametrize("action", ["step", "draw", "draw_with_tiles", "draw_with_torch", "draw_with_the_cards",
                                    "draw_with_cards_of_another_size",
                                    "zoom_and_draw", "zoom_deeper_and_draw",
                                    "fit_and_draw_the_edge", "draw_without_dots", "change_palette_and_draw",
                                    "zoom_with_arrows", "cover_the_arrows", "measure_the_forces",
                                    "zoom_the_potential", "measure_the_potential",
                                    "measure_the_exposure", "draw_a_new_scene",
                                    "drag_the_exposure", "drag_the_exposure_zoomed_out",
                                    "measure_density_and_speed",
                                    "measure_direction_and_spread", "draw_charges", "draw_a_crowd_of_charges",
                                    "paint", "paint_charges", "erase",
                                    "sort_while_the_gpu_is_behind", "draw_while_sorting",
                                    "lennard_jones", "lennard_jones_stroke", "warm_atoms", "paint_over_the_edge",
                                    "drag_softening_with_pressure", "refresh", "refresh_with_pressure",
                                    "edit_and_undo", "add_a_picture", "spray", "spray_while_sorting", "spray_over_the_edge",
                                    "stir", "throw", "pour", "save_the_scene",
                                    "look_at_pins", "drag_a_mass", "follow_what_is_conserved",
                                    "hold", "sort_while_holding", "springs", "paint_a_blob", "hold_springs",
                                    "draw_with_walls", "paint_with_walls_and_a_gas"])
def test_frames_never_wait_for_the_gpu(make_machine_engine, queue_work, action):
    assert not waits(getattr(Scene(make_machine_engine(20000)), action), queue_work)


def test_no_stage_of_a_kernel_build_waits(make_machine_engine, queue_work):
    """The steps of a drag take turns with the stages (physics.kernel_build)."""
    scene = Scene(make_machine_engine(20000))
    longest = 0.0
    for i in range(2 * STAGES):         # the first of each stage may compile
        torch.cuda.synchronize()
        start = time.perf_counter()
        scene.drag_softening_with_pressure()
        longest = max(longest, time.perf_counter() - start) if i >= STAGES else 0.0
    version, waited = scene.eng.solver.kernel_version, []
    for _ in range(2 * STAGES):
        torch.cuda.synchronize()
        event = queue_work(_load_for(longest))
        scene.drag_softening_with_pressure()
        waited.append(event.query())
    assert scene.eng.solver.kernel_version == version + 2
    assert not any(all(waited[stage::STAGES]) for stage in range(STAGES)), waited


def test_another_force_does_not_wait(make_machine_engine, queue_work):
    """Neither the stages of its kernel nor the frame in which it starts to act."""
    eng, waited, longest = Scene(make_machine_engine(20000)).eng, [], 0.0

    def change(kind):
        if eng.prepare_potential(kind):
            snapshot(eng)
            eng.set_potential(kind)
    for kind in ("coulomb", "gravity"):
        for _ in range(STAGES):
            torch.cuda.synchronize()
            start = time.perf_counter()
            change(kind)
            longest = max(longest, time.perf_counter() - start)
    for kind in ("coulomb", "gravity"):
        for _ in range(STAGES):
            torch.cuda.synchronize()
            event = queue_work(_load_for(longest))
            change(kind)
            waited.append(event.query())
        assert eng.potential_type == kind
    assert not any(all(waited[stage::STAGES]) for stage in range(STAGES)), waited


@pytest.mark.parametrize("potential", ["gravity", "lennard_jones"])
def test_an_nbody_step_does_not_wait(make_machine_engine, queue_work, potential):
    """As long as no particle leaves the mesh. That is counted, too."""
    eng = make_machine_engine(5000, "nbody")
    eng.set_potential(potential)
    assert not waits(lambda: eng.step(1e-4), queue_work)
    if potential == "gravity":
        eng.pins.items = Pin(eng.universe_w / 2, eng.universe_h / 2, 1e4), Pin(eng.universe_w / 3, eng.universe_h / 2, 1.0)
    eng.tool_force = ToolForce(eng.universe_w / 2, eng.universe_h / 2, 500.0, 1.0, 1.0, 1.0, 10.0, 10.0)

    def step():
        eng.pins.scale(1.0001)          # as if a slider were dragged
        eng.step(1e-4)
    assert not waits(step, queue_work)
    assert eng.num_active == 5000


def test_what_is_conserved_among_few_bodies_does_not_wait(make_machine_engine, queue_work):
    scene = Scene(make_machine_engine(2000, "nbody"))
    for _ in range(40):
        scene.follow_what_is_conserved()
    assert scene.watch[0].latest is not None
    assert not waits(scene.follow_what_is_conserved, queue_work)


def test_a_picture_of_few_bodies_does_not_wait(make_machine_engine, queue_work):
    """It has fewer shades, see color_modes.few_shades."""
    scene = Scene(make_machine_engine(5000, "nbody"))
    assert scene.renderer._numbers and not waits(scene.draw, queue_work)


def test_the_check_notices_a_wait(queue_work):
    x = torch.zeros(3, device=DEVICE)
    assert waits(lambda: x.sum().item(), queue_work)
