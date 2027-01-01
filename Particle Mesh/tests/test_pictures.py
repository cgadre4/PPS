"""Pictures that become particles: the thread that reads them (ui/image_loader.py), and what a session does with what comes of
it (ui/pictures.py, the tool of ui/tools.py)."""
import math
import threading
import time

import numpy as np
import pytest
import torch
from PIL import Image

from fakes import CTRL, LMB, RMB, SCENE, Hands
from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.physics import editor
from particle_mesh.physics.spawner import Lattice
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.ui import commands, image_loader
from particle_mesh.ui.dialogs import NO_DIALOGS
from particle_mesh.ui.image_loader import Failed, ImageError, ImageLoader, Placement, Points, SourceImage, points_of, read_image
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.readouts import picture_count, picture_size
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_disk, choose_force, depths, make_session

WHITE = np.ones((40, 80), np.float32)
SOON = 5.0                      # seconds within which a thread has to answer


def picture(brightness=WHITE, name="white.png"):
    return SourceImage(name, f"C:/x/{name}", brightness, float(brightness.mean()))


def wait_for(answer):
    """Asks again and again, as the frames do."""
    end = time.perf_counter() + SOON
    while not (result := answer()):
        assert time.perf_counter() < end, "nothing came"
        time.sleep(0.0002)
    return result


# ---- files

def test_a_file_becomes_its_brightness(tmp_path, monkeypatch):
    pixels = np.zeros((60, 90, 3), np.uint8)
    pixels[:, :45] = 30, 60, 90
    turned = Image.Exif()
    turned[0x0112] = 3                                                      # it was taken upside down
    Image.fromarray(pixels).save(tmp_path / "a.png")
    Image.fromarray(pixels).save(tmp_path / "b.jpg", quality=100, exif=turned)
    image = read_image(str(tmp_path / "a.png"))
    assert image.name == "a.png" and image.brightness.shape == (60, 90) and image.brightness.dtype == np.float32
    assert image.brightness[:, :45] == pytest.approx(60 / 255) and not image.brightness[:, 45:].any()
    assert image.mean == pytest.approx(30 / 255)
    monkeypatch.setattr(image_loader, "LONGEST", 45)
    image = read_image(str(tmp_path / "b.jpg"))
    assert image.brightness.shape == (30, 45)
    assert image.brightness[:, 25:] == pytest.approx(60 / 255, abs=0.02) and image.brightness[:, :20].max() < 0.02


RAMP = np.linspace(0.0, 1.0, 8 * 250).reshape(8, 250)          # over several bands of rows once it lies on its side


@pytest.mark.parametrize("name,pixels", [
    ("8.png", (RAMP.T * 255).round().astype(np.uint8)), ("16.png", (RAMP.T * 65535).round().astype(np.uint16)),
    ("16.tif", (RAMP.T * 65535).round().astype(np.uint16)), ("32.tif", (RAMP.T * 1e6).astype(np.int32) - 400_000),
    ("float.tif", RAMP.T.astype(np.float32) * 0.01)])
def test_grey_pictures_of_any_depth(tmp_path, name, pixels):
    Image.fromarray(pixels).save(tmp_path / name)
    image = read_image(str(tmp_path / name))
    assert image.brightness == pytest.approx(RAMP.T, abs=0.003) and 0.0 <= image.brightness.min() <= image.brightness.max() <= 1.0


def test_numbers_that_are_none(tmp_path):
    """Pictures of telescopes have gaps. One without any contrast shows nothing."""
    pixels = np.full((20, 30), 5.0, np.float32)
    Image.fromarray(pixels).save(tmp_path / "even.tif")
    assert read_image(str(tmp_path / "even.tif")).mean == 0.0
    pixels[:, :10], pixels[:10, 20:], pixels[10:, 20:] = np.nan, np.inf, 9.0
    Image.fromarray(pixels).save(tmp_path / "gaps.tif")
    brightness = read_image(str(tmp_path / "gaps.tif")).brightness
    assert not brightness[:, :18].any() and brightness[:, 22:] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_what_is_transparent_is_empty(tmp_path, monkeypatch, mode):
    """Whatever colour it has: here all of the picture is white."""
    pixels = np.full((250, 90, 4), 255, np.uint8)
    pixels[:, :30, 3], pixels[:, 30:60, 3] = 0, 128
    picture = Image.fromarray(pixels)
    if mode == "P":
        picture = Image.fromarray(np.where(pixels[..., 3] == 0, 1, 2).astype(np.uint8), "L").convert("P")
        picture.putpalette([255] * 9)
        picture.info["transparency"] = 1
    else:
        picture = picture.convert(mode)
    picture.save(tmp_path / "a.png")
    monkeypatch.setattr(image_loader, "LONGEST", 125)
    brightness = read_image(str(tmp_path / "a.png")).brightness
    assert brightness.shape == (125, 45)
    assert not brightness[:, :13].any() and brightness[:, 32:] == pytest.approx(1.0)
    assert brightness[:, 17:28] == pytest.approx(1.0 if mode == "P" else 0.5, abs=0.01)


def test_a_broken_file_says_why(tmp_path):
    (tmp_path / "text.png").write_text("no picture")
    Image.fromarray(np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)).save(tmp_path / "whole.png")
    (tmp_path / "cut.png").write_bytes((tmp_path / "whole.png").read_bytes()[:3000])
    for name, reason in (("text.png", "not a picture"), ("missing.png", "No such file"), ("cut.png", "truncated")):
        with pytest.raises(ImageError, match=reason):
            read_image(str(tmp_path / name))


# ---- points

def placement(**changes):
    values = {"centre": (WORLD_W / 2, WORLD_H / 2), "size": (400, 200), "zoom": 1.0, "density": 0.5,
              "bounds": (0.0, 0.0, WORLD_W, WORLD_H), "seed": 1}
    return Placement(**{**values, **changes})


@pytest.mark.parametrize("zoom", [0.5, 4.0])
def test_the_points_fill_the_place_of_the_picture(zoom):
    points = points_of(picture(), placement(zoom=zoom))
    assert points.dtype == np.float32 and len(points) == pytest.approx(400 * 200 * 0.5, rel=0.02)
    x, y = ((points - (WORLD_W / 2, WORLD_H / 2)) * zoom).T
    for along, half in (x, 200), (y, 100):
        assert along.min() == pytest.approx(-half, abs=1) and along.max() == pytest.approx(half, abs=1)
    assert np.array_equal(points, points_of(picture(), placement(zoom=zoom)))           # the same seed


def test_only_what_is_on_the_mesh():
    points = points_of(picture(), placement(centre=(0.0, WORLD_H), density=2.0))
    assert len(points) == pytest.approx(200 * 100 * 2, rel=0.01)
    assert points.min() >= 0.0 and points[:, 0].max() < 200.5 and points[:, 1].max() < WORLD_H
    assert points[:, 1].min() == pytest.approx(WORLD_H - 100.0, abs=1.0)
    assert points_of(picture(), placement(centre=(-1e5, 0.0))).shape == (0, 2)


def test_only_what_is_within_the_walls():
    left, bottom, right, top = bounds = WORLD_W / 2 - 50.0, WORLD_H / 2 - 20.0, WORLD_W / 2 + 60.0, WORLD_H / 2 + 30.0
    points = points_of(picture(), placement(bounds=bounds, density=2.0))
    assert len(points) == pytest.approx(110 * 50 * 2, rel=0.01)
    assert (points >= (left, bottom)).all() and (points < (right, top)).all()
    lattice = Lattice(WORLD_W, WORLD_H, 10.0)
    x, y = lattice.middles(points_of(picture(), placement(bounds=bounds, lattice=lattice)).T)
    assert len(x) == pytest.approx(110 * 50 / (math.sqrt(0.75) * 10.0 ** 2), rel=0.15)
    assert x.min() >= left and x.max() < right and y.min() >= bottom and y.max() < top


def test_more_where_it_is_brighter_and_any_part_shows_all_of_it():
    """Up is up, and an edge does not become darker than black."""
    brightness = np.zeros((30, 30), np.float32)
    brightness[:15] = 1.0
    brightness[15:, :15] = 0.25
    points = points_of(picture(brightness), placement(size=(300, 300), density=1.0))
    for part in points, points[:len(points) // 10]:
        right, above = part[:, 0] > WORLD_W / 2, part[:, 1] > WORLD_H / 2
        share = np.mean(above), np.mean(~above & ~right), np.mean(~above & right)
        assert share == pytest.approx((8 / 9, 1 / 9, 0.0), abs=0.02)


@pytest.mark.parametrize("zoom", [0.5, 4.0])
def test_atoms_take_places_of_a_crystal(zoom):
    """The same as those of the brush. White: all of them, whatever the density. Darker: fewer."""
    lattice, size = Lattice(WORLD_W, WORLD_H, 20.0), (int(1000 * zoom), int(500 * zoom))
    sites = points_of(picture(), placement(size=size, zoom=zoom, lattice=lattice))
    x, y = lattice.middles(sites.T)
    assert len({*map(tuple, sites)}) == len(sites) == pytest.approx(1000 * 500 / (math.sqrt(0.75) * 20.0 ** 2), rel=0.05)
    assert abs(x - WORLD_W / 2).max() <= 500.0 and abs(y - WORLD_H / 2).max() <= 250.0
    brush = {*map(tuple, lattice.take(WORLD_W / 2, WORLD_H / 2, 200.0).T)}
    assert brush <= {*map(tuple, sites)}
    grey = np.zeros((30, 60), np.float32)
    grey[:15] = 0.5                         # the upper half
    some = points_of(picture(grey), placement(size=size, zoom=zoom, lattice=lattice))
    assert len(some) == pytest.approx(len(sites) / 4, rel=0.15) and lattice.middles(some.T)[1].min() > WORLD_H / 2 - 20.0
    beside = points_of(picture(), placement(centre=(-1e5, 0.0), lattice=lattice))
    assert beside.shape == (0, 2)


# ---- the thread

class SlowLoader:
    """An ImageLoader whose jobs wait until go() lets the next one end."""

    def __init__(self, dialogs=NO_DIALOGS):
        self._go = threading.Semaphore(0)
        self.loader = ImageLoader(dialogs, self._slow(self.read), self._slow(self.make))
        self.asked = []             # of a placement: whether it was still wanted

    def _slow(self, work):
        def later(*arguments):
            assert self._go.acquire(timeout=SOON)
            return work(*arguments)
        return later

    def go(self, jobs=1):
        self._go.release(jobs)

    def read(self, path):
        if "broken" in path:
            raise ImageError("cut off")
        if "odd" in path:
            raise ValueError("something else")
        return picture(name=path)

    def make(self, image, placement, wanted):
        self.asked.append(wanted())
        return np.zeros((3, 2), np.float32)


def test_nobody_waits_for_the_thread():
    slow = SlowLoader()
    loader = slow.loader
    assert loader.poll() is None and not loader.place(placement())           # there is no picture yet
    loader.open("C:/x/a.png")
    assert (loader.opening, loader.placing) == ("a.png", False)
    assert [loader.poll() for _ in range(100)] == [None] * 100
    slow.go()
    assert wait_for(loader.poll).name == "C:/x/a.png" and loader.opening is None
    assert loader.place(placement()) and not loader.place(placement()) and loader.placing
    loader.open("b.png")                                                    # is read after that
    slow.go(2)
    assert isinstance(wait_for(loader.poll), Points) and not loader.placing
    assert wait_for(loader.poll).name == "b.png"


def test_what_is_not_wanted_any_more_never_arrives():
    slow = SlowLoader()
    loader = slow.loader
    for path in "a.png", "b.png":
        loader.open(path)
    slow.go(2)
    assert wait_for(loader.poll).name == "b.png"                            # the newest choice
    loader.place(placement())
    loader.cancel()
    assert not loader.placing and loader.place(placement(seed=2))
    slow.go(2)
    assert isinstance(wait_for(loader.poll), Points) and loader.poll() is None and slow.asked[-1]


def test_a_failure_is_an_answer():
    slow = SlowLoader()
    for path, reason in ("broken.png", "cut off"), ("odd.png", "ValueError: something else"):
        slow.loader.open(path)
        slow.go()
        assert wait_for(slow.loader.poll) == Failed(path, reason) and slow.loader.opening is None


def test_the_dialog():
    answers, owners = [None, "C:/x/c.png"], []
    slow = SlowLoader(NO_DIALOGS._replace(open=lambda owner, *_: (owners.append(owner), answers.pop(0))[1]))
    loader = slow.loader
    loader.owner = 77
    loader.open(None)
    assert loader.opening in ("", None)
    wait_for(lambda: loader.poll() or loader.opening is None)               # closed without a choice
    loader.open(None)
    loader.open(None)                                                       # it is open already
    slow.go()
    assert wait_for(loader.poll).name == "C:/x/c.png" and owners == [77, 77]


# ---- in a session

@pytest.fixture
def place(make_engine, monkeypatch):
    """A session with the tool in hand and a white picture, whose points come 1000 at a time."""
    monkeypatch.setattr(editor, "PIECE", 1000)

    class Place:
        def __init__(self, n=100, zoom=1.0, multiplier=1, brightness=WHITE, **options):
            self.engine = engine = make_engine(n, **options)
            self.session = make_session(engine, renderer=MeshRenderer(engine.kernels, TEST_SETTINGS),
                                        pictures=Pictures(scan=lambda folder: []))
            self.session.renderer.set_render_multiplier(multiplier)
            self.session.camera.go_to(WORLD_W / 2, WORLD_H / 2, zoom, 0.0)
            self.pictures, self.camera = self.session.pictures, self.session.camera
            if brightness is not None:
                self.pictures.image = self.pictures.loader._image = picture(brightness)
            self.session.set_param("picture_size", 10.0)
            commands.run(self.session, "tool.picture")
            self.hands = Hands(self.session)
            self.session.free_area = lambda: (0.0, 0.0, float(self.camera.width), float(self.camera.height))
            self.frame((), (0.4, 0.4))
            self.frame((), SCENE)

        def frame(self, held=(), cursor=None):
            self.hands.frame(held, cursor)

        def click(self):
            self.frame({LMB})
            self.frame()

        def until(self, count):
            """Frames until there are so many particles."""
            wait_for(lambda: (self.frame(), self.engine.num_active >= count)[1])
            assert self.engine.num_active == count

        def arrive(self):
            wait_for(lambda: (self.frame(), self.pictures.placement is None)[1])

        def said(self):
            return self.session.notices.current.text
    return Place


@pytest.mark.parametrize("multiplier", RENDER_MULTIPLIERS)
@pytest.mark.parametrize("zoom", [0.7, 5.0])
def test_it_lands_where_its_outline_was(place, zoom, multiplier):
    p = place(0, zoom, multiplier)
    p.frame((), (0.35, 0.6))
    ring, camera = p.hands.canvas.ring, p.camera
    p.click()
    p.arrive()
    window = p.session.renderer.window(camera)
    lit = p.engine.kernels.splat_view(p.engine.pos, p.engine.num_active, window).nonzero().cpu().numpy() * multiplier
    height = 0.1 * camera.height
    assert (ring.radius, ring.half_height) == pytest.approx((height, height / 2), abs=1.0)
    for along, middle, half in ((0, ring.centre[0], ring.radius), (1, camera.height - ring.centre[1], ring.half_height)):
        assert lit[:, along].min() == pytest.approx(middle - half, abs=1 + multiplier)
        assert lit[:, along].max() == pytest.approx(middle + half, abs=1 + multiplier)
    assert ring.centre == pytest.approx((0.35 * camera.width, 0.4 * camera.height))


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_atoms_never_lie_on_each_other(place, solver):
    """Neither on those of the picture nor on those that are there already."""
    p = place(0, solver=solver)
    choose_force(p.session, "lennard_jones")
    p.session.set_param("sigma", 10.0)
    p.click()
    p.arrive()
    engine = p.engine
    engine.settle()
    first = engine.live_count
    said = p.said()
    assert first > 50 and f"{first} places of a crystal" in said
    assert float(picture_count(p.session).split()[1]) == pytest.approx(first, rel=0.15)
    p.click()                               # once more at the same place: there is no room
    p.arrive()
    engine.settle()
    assert engine.live_count < 1.05 * first
    pos = engine.pos[:engine.num_active]
    apart = torch.cdist(pos, pos).fill_diagonal_(torch.inf).min(dim=1).values
    assert float(apart.min()) > 0.75 * engine.sigma


def test_the_outline_stays_where_the_press_was(place):
    p = place()
    canvas = p.hands.canvas
    centre, size = canvas.ring.centre, canvas.ring.radius
    p.frame({LMB})
    p.frame((), (0.3, 0.3))
    assert canvas.ring.centre == pytest.approx(centre) and p.pictures.status == "Placing white.png..."
    p.camera.pan(100.0, 0.0)
    p.frame((), (0.05, 0.5))                                                # over the panel
    assert canvas.ring.centre == pytest.approx((centre[0] + 100.0, centre[1])) and canvas.ring.radius == pytest.approx(size)
    p.arrive()
    p.frame((), (0.3, 0.3))
    assert canvas.ring.centre[0] == pytest.approx(0.3 * p.camera.width) and p.pictures.status == ""


def test_a_drag_sizes_the_picture(place):
    p = place()
    assert picture_size(p.session) == (2 * round(0.1 * p.camera.height), round(0.1 * p.camera.height))
    p.frame({CTRL, RMB})
    p.frame({CTRL, RMB}, (SCENE[0], SCENE[1] + 0.1))
    size = p.session.param("picture_size")
    assert 14.0 < size < 18.0 and p.hands.canvas.tag[0] == f"{size:.3g} %, {picture_count(p.session)}"
    p.session.set_param("picture_size", 100.0)
    left, _, right, _ = p.session.free_area()
    assert picture_size(p.session)[0] == round(right - left)                # as wide as there is room for, and no wider


def test_one_undo_for_all_of_it(place):
    p = place()
    p.click()
    p.until(100 + 1000)                                                     # one piece per frame
    p.until(100 + 2000)
    p.arrive()
    count = p.engine.num_active
    assert count > 10_000 and depths(p.session.history) == (1, 0) and "particles" in p.said()
    p.session.undo()
    assert p.engine.num_active == 100 and p.said().startswith("Undone: picture")
    p.session.redo()
    assert p.engine.num_active == count


@pytest.mark.parametrize("button,tool", [(LMB, "paint"), (RMB, "erase")])
def test_a_picture_waits_for_the_end_of_a_stroke(place, button, tool):
    """Each of the two is one undo, whichever has begun first."""
    p = place()
    p.click()
    commands.run(p.session, "tool.paint")
    p.frame({button}, (0.6, 0.6))
    wait_for(lambda: (p.frame({button}), p.pictures._points is not None)[1])
    for i in range(20):
        p.frame({button}, (0.6 + i / 200, 0.6))
    assert p.pictures.placement is not None and depths(p.session.history) == (1, 0)
    p.frame()
    p.arrive()
    count = p.engine.live_count
    assert depths(p.session.history) == (2, 0)
    p.session.undo()
    assert p.said().startswith("Undone: picture") and p.engine.live_count != count
    p.session.undo()
    assert p.said().startswith(f"Undone: {tool}") and p.engine.num_active == 100
    commands.run(p.session, "tool.picture")
    p.click()
    commands.run(p.session, "tool.paint")
    p.frame({LMB})
    p.session.undo()                                                        # it is only taken back
    assert p.said() == "Picture cancelled" and p.pictures.placement is None


def test_a_second_press_has_to_wait(place):
    p = place()
    p.click()
    p.click()
    assert p.said() == "Still placing white.png"
    p.arrive()
    p.click()
    p.arrive()
    assert depths(p.session.history) == (2, 0)


@pytest.mark.parametrize("command", ["undo", "cancel", "clear", "restart", "scene.rectangle"])
def test_taken_back_before_it_arrives(place, command):
    p = place()
    p.session.record("paint")
    p.click()
    commands.run(p.session, command)
    if command in ("undo", "cancel"):                                       # that is all that they do
        assert p.said() == "Picture cancelled" and depths(p.session.history) == (1, 0)
    count = p.engine.num_active
    time.sleep(0.02)
    for _ in range(5):
        p.frame()
    assert p.pictures.placement is None and p.engine.num_active == count


def test_a_picture_that_turns(place):
    """About its middle, and each particle as fast as the weight of all of it asks for: also those that came first."""
    p = place(0)
    commands.run(p.session, "start_turning")
    p.click()
    centre = torch.tensor(p.pictures.placement.centre, device=DEVICE)
    wait_for(lambda: (p.frame(), p.engine.step(1e-6), p.pictures.placement is None)[2])
    engine, count = p.engine, p.engine.num_active
    engine.step(1e-6)
    assert count > 10_000 and not engine.orbits.strokes             # all of it is over
    away = engine.pos[:count] - centre
    spin = (away[:, 1] * engine.vel[:count, 0] - away[:, 0] * engine.vel[:count, 1]) / away.norm(dim=1)      # clockwise
    assert float((spin > 0.0).float().mean()) > 0.95
    first, last = float(spin[:1000].median()), float(spin[count - 1000:].median())
    assert first == pytest.approx(last, rel=0.1) and first > 0.0


def test_a_picture_turns_only_where_that_means_something(place):
    p = place(0)
    commands.run(p.session, "start_turning")
    p.session.set_potential("lennard_jones")
    p.session.finish_change()
    assert not commands.COMMANDS["start_turning"].enabled(p.session)
    p.click()
    p.arrive()
    assert p.engine.num_active > 0 and not p.engine.orbits.strokes


def test_undo_while_it_arrives(place):
    p = place()
    p.click()
    p.until(1100)
    commands.run(p.session, "cancel")                                       # Esc is too late
    assert p.said() != "Picture cancelled"
    commands.run(p.session, "undo")
    for _ in range(5):
        p.frame()
    assert p.engine.num_active == 100 and depths(p.session.history) == (0, 1)


def test_another_edit_while_it_arrives(place):
    """The rest of the picture comes before it, so that each of the two has a level of its own."""
    p = place()
    p.click()
    p.until(1100)
    p.session.record("paint")
    count = p.engine.num_active
    assert count > 10_000 and p.pictures.placement is None
    add_disk(p.engine, 4000.0, 4000.0, 50.0, 10)
    p.session.undo()
    assert p.engine.num_active == count
    p.session.undo()
    assert p.engine.num_active == 100


def test_what_does_not_fit_is_left_out(place):
    p = place(solver="nbody", nbody_max_particles=2600)
    p.click()
    p.arrive()
    assert p.engine.num_active == 2600 and p.said().startswith("white.png: 2500 of ") and "thinned out" in p.said()
    y = p.engine.pos[100:2600, 1]
    assert float(y.max() - y.min()) > 0.09 * p.camera.height                # all of it, not its first rows
    p.click()
    assert p.pictures.placement is None and p.said() == "Full: 2,600 of 2,600. Erase or clear to add more"


def test_a_dark_picture_is_no_edit(place):
    p = place(brightness=np.zeros((10, 10), np.float32))
    p.click()
    p.arrive()
    assert p.said() == "white.png: no particles. It is too dark, or beside the mesh" and depths(p.session.history) == (0, 0)


def test_from_a_click_to_a_picture(place, tmp_path):
    """Without one, a click asks for it. A file that cannot be read leaves the one before."""
    Image.fromarray(np.full((20, 20, 3), 200, np.uint8)).save(tmp_path / "grey.png")
    answers = [str(tmp_path / "grey.png"), None]
    p = place(brightness=None)
    p.pictures.loader = ImageLoader(NO_DIALOGS._replace(open=lambda *_: answers.pop(0)))
    assert p.hands.canvas.ring is None and p.pictures.title == "No picture" and "click" in p.pictures.status
    p.frame({LMB})
    assert p.pictures.loader.opening is None                                # the button is still down
    p.frame()
    wait_for(lambda: (p.frame(), p.pictures.image)[1])
    assert p.pictures.title == "grey.png" and p.hands.canvas.ring is not None and p.engine.num_active == 100
    commands.run(p.session, "image.browse")                                 # and closed without a choice
    wait_for(lambda: (p.frame(), p.pictures.loader.opening is None)[1])
    assert p.pictures.title == "grey.png" and p.pictures.status == ""
    p.pictures.choose(str(tmp_path / "missing.png"))
    p.click()
    assert p.pictures.placement is None                                     # the next one has not come yet
    wait_for(lambda: (p.frame(), p.pictures.loader.opening is None)[1])
    assert p.said() == "missing.png cannot be read: No such file or directory" and p.pictures.status == p.said()
    p.click()
    assert p.pictures.placement is not None
    p.arrive()


def test_the_pictures_on_offer(tmp_path, monkeypatch):
    for name in ("b.png", "a.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    pictures = Pictures()
    assert [name for _, name in pictures.offered()] == ["a.jpg", "b.png"]
    monkeypatch.chdir(tmp_path.parent)                                      # the dialog has changed it
    pictures.image = picture()
    assert [name for _, name in pictures.offered()] == ["white.png", "a.jpg", "b.png"]
    pictures.image = picture()._replace(name="b.png", path=str(tmp_path / "b.png"))
    assert [name for _, name in pictures.offered()] == ["a.jpg", "b.png"]
