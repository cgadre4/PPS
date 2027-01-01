"""How the cards get to the window over several frames (ui/paint_schedule.py, ui/kit/handover.py): never a part of a card, and
at 4K every frame of a change is one mixture of the old picture and the new one."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.ui import paint_schedule
from particle_mesh.ui.kit.cards import TURNS
from particle_mesh.ui.kit.handover import Handover
from particle_mesh.ui.paint_schedule import BUDGET, LEAST, ROOM, PaintSchedule
from test_screens import engines, interface  # noqa: F401  the fixtures

SIZE = 3840, 2160


def test_the_budget_of_a_frame(monkeypatch):
    clock = SimpleNamespace(now=5.0)
    monkeypatch.setattr(paint_schedule, "perf_counter", lambda: clock.now)
    schedule = PaintSchedule()
    schedule.begin()
    assert schedule.budget == pytest.approx(BUDGET)
    clock.now += BUDGET / 4
    assert schedule.budget == pytest.approx(0.75 * BUDGET)
    schedule.spent(BUDGET / 2)                  # a click before the next frame
    schedule.begin()
    assert schedule.budget == pytest.approx(BUDGET / 2)
    clock.now += 1.0
    assert schedule.budget == LEAST
    schedule.begin()
    assert schedule.budget == pytest.approx(BUDGET), "the click counts once"


def test_everything_is_looked_at_for_a_while_after_the_user_has_done_something():
    schedule = PaintSchedule()
    def frames(count):
        return [(schedule.resting, schedule.next_turn()) for _ in range(count)]
    assert [resting for resting, _ in frames(3 * TURNS)] == [False] * TURNS + [True] * 2 * TURNS
    schedule.wake()
    seen = frames(4 * TURNS)
    assert [resting for resting, _ in seen] == [False] * 2 * TURNS + [True] * 2 * TURNS
    assert sum(turn for _, turn in seen) == 4


def random_boxes(rng, count, w, h):
    for _ in range(count):
        x, y = int(rng.integers(0, w - 1)), int(rng.integers(0, h - 1))
        yield x, y, int(rng.integers(x + 1, min(x + 90, w) + 1)), int(rng.integers(y + 1, min(y + 90, h) + 1))


def test_whoever_shows_the_pieces_as_told_never_has_a_part_of_a_group():
    """Changes at random, of which some are new layouts. Each group shows an image as it was at one moment, in its whole place,
    although other changes go on, and in the end all of it is there."""
    rng = np.random.default_rng(3)
    w, h = 211, 157
    image = np.zeros((h, w, 4), np.uint8)
    handover, shown, kept, groups, largest = Handover(image), image.copy(), [], 0, 0
    moments = []                                # the image after each frame

    def take(room, ready=True):
        nonlocal groups, largest
        pieces = handover.take(room, ready)
        largest = max(largest, sum(p.pixels[..., 0].size for p in pieces))
        for piece in pieces:
            x0, y0, x1, y1 = piece.box
            assert piece.pixels.shape == (y1 - y0, x1 - x0, 4)
            if not piece.together:
                assert not any(max(x0, a) < min(x1, c) and max(y0, b) < min(y1, d) for (a, b, c, d), *_ in kept)
                shown[y0:y1, x0:x1] = piece.pixels
                continue
            kept.append(piece)
            if piece.last:
                groups += 1
                assert any(all(np.array_equal(moment[b:d, a:c], p.pixels) for p in kept for a, b, c, d in [p.box])
                           for moment in moments), "a group of two moments"
                for (a, b, c, d), pixels, *_ in kept:
                    shown[b:d, a:c] = pixels
                kept.clear()
        return pieces
    take(math.inf)
    assert handover.told and largest == w * h
    largest = 0
    for k in range(300):
        for box in random_boxes(rng, int(rng.integers(0, 3)), w, h):
            image[box[1]:box[3], box[0]:box[2]] = rng.integers(0, 256, 4)
            handover.add(box, laid=rng.random() < 0.2)
        moments.append(image.copy())
        del moments[:-60]
        take(3000.0, ready=k % 3 > 0)
    for _ in range(200):
        moments.append(image.copy())
        take(3000.0)
        if handover.told:
            break
    assert handover.told and np.array_equal(shown, image) and groups > 20 and largest <= 3000 + 8 * w and not take(3000.0)


def test_the_first_round_comes_from_the_top_down():
    image = np.arange(200 * 100 * 4).reshape(200, 100, 4).astype(np.uint8)
    handover, shown = Handover(image), np.zeros((200, 100, 4), np.uint8)
    rounds = 0
    while not handover.told:
        for (x0, y0, x1, y1), pixels, together, *_ in handover.take(2500.0, ready=True):
            assert pixels[..., 0].size <= 2500 and not together and not shown[y0:y1].any()
            shown[y0:y1, x0:x1] = pixels
        rounds += 1
    assert rounds == 9 and np.array_equal(shown, image)
    handover.start_again()
    assert not handover.told and len(handover.take(math.inf, ready=True)) == 1


class Canvas(UiPlane):
    """The cards over a plain picture, a quarter of the size for the eye of the test."""

    def __init__(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(*SIZE, device)
        self._back = torch.full(SIZE, 0xFF505050 - (1 << 32), dtype=torch.int32, device=device)
        self.switched = []

    def switch(self, eases):
        self.switched.append(eases)
        super().switch(eases)

    def show(self, layer, dirty):
        if layer == "bare":                     # no messages, no menu
            super().show(layer, dirty)

    def frame(self, without):
        """without: the middles of the two buttons that hide and show the cards. What they say changes in the moment in which
        they are pressed."""
        seen = blend(self._back, self)[1::4, 1::4].contiguous()
        seen = seen.view(torch.uint8).view(*seen.shape, 4)[..., :3].float()
        for x, y in without:
            x, y = int(x) // 4, int(SIZE[1] - y) // 4
            seen[x - 12:x + 12, y - 12:y + 12] = 0.0
        return seen


def share(seen, old, new):
    """How much of the new picture the frame holds, looked up where the two differ most, and how far it is then from a mixture of
    the two anywhere."""
    way = new - old
    if not way.any():
        return 1.0, float((seen - new).abs().max())
    at = way.abs().view(-1).argmax()
    part = float(((seen - old).view(-1)[at] / way.view(-1)[at]).clamp(0.0, 1.0))
    return part, float((seen - torch.lerp(old, new, part)).abs().max())


@pytest.mark.parametrize("motion", [True, False])
def test_every_frame_of_a_change_is_one_mixture(interface, motion):  # noqa: F811
    """Hide, show, fold, another tool, another force: on a 4K screen, of which a frame can only take a part."""
    ui = interface("pm", SIZE)
    for thing in (ui.ui, ui.ui.cards, ui.ui.cards._fade, ui.ui.cards._before, ui.ui.cards.bare, ui.ui.cards.bare._fade):
        thing.moves = motion
    session, canvas = ui.session, Canvas()
    session.engine.sim_time = 0.0
    session.notices.withdraw = session.notices.say = lambda *a, **k: None

    def draw():
        ui.clock.now += 0.02
        ui._frames.clear()                      # the curve of the frame times would move by itself
        ui._time = None
        ui.draw(canvas, ui.clock.now)
    def settled():
        cards = ui.ui.cards
        return ui.ui.complete and cards.told and cards.opacity == cards.is_open and not cards.before
    def force():
        session.engine.set_potential("lennard_jones")
    for _ in range(40):
        draw()
    buttons = [found.centre() for panel in (*ui.ui.panels, *ui.ui.cards.bare.panels)
               if (found := panel.get("toggle_settings") or panel.get("toggle_panel"))]
    assert len(buttons) == 2
    assert ROOM < 352 * 700 * ui.ui.scale ** 2, "the settings do not fit into one frame"
    for name, change, layouts in (("hide", lambda: setattr(session.controls, "ui_open", False), 0),
                                  ("show", lambda: setattr(session.controls, "ui_open", True), 0),
                                  ("fold", lambda: ui.inspector.toggle("force"), 1),
                                  ("tool", lambda: setattr(session.controls, "tool", "throw"), 1),
                                  ("force", force, 1)):
        old, frames = canvas.frame(buttons), []
        canvas.switched.clear()
        change()
        while len(frames) < 200 and (not settled() or len(frames) < 12):        # a busy computer needs more of them
            draw()
            frames.append(canvas.frame(buttons))
        new = frames[-1]
        assert settled() and len(canvas.switched) >= layouts and (new != old).any()
        if name in ("hide", "show", "fold"):
            parts = [share(seen, old, new) for seen in frames]
            assert max(off for _, off in parts) <= 2.0, (name, parts)
            shares = [part for part, _ in parts]
            assert shares == sorted(shares) and (len({s for s in shares if 0.02 < s < 0.98}) >= 3) == motion, (name, shares)
        else:                                   # several cards, perhaps one after the other
            for card in (ui.inspector, ui.options.bar):
                x0, y0, x1, y1 = (v // 4 for v in card.box)
                crop = slice(x0 + 8, x1 - 8), slice(SIZE[1] // 4 - y1 + 8, SIZE[1] // 4 - y0 - 8)
                off = max(share(seen[crop], old[crop], new[crop])[1] for seen in frames)
                assert off <= 2.0, (name, card.name, off)
