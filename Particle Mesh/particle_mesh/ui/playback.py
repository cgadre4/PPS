"""
Pause and single steps.
"""
# The time scales that the slower and faster commands go through
SPEEDS = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 10.0)


class Playback:
    """Whether the simulation runs. The app asks once per frame."""

    def __init__(self):
        self.paused = False
        self.steps_due = 0          # single steps asked for and not done yet

    def toggle(self) -> None:
        self.paused = not self.paused
        self.steps_due = 0

    def single_step(self) -> None:
        self.paused = True
        self.steps_due += 1

    @property
    def steps_now(self) -> bool:
        """Whether this frame is going to simulate."""
        return not self.paused or self.steps_due > 0

    def steps_this_frame(self) -> int:
        """0 or 1: how often to call engine.step in this frame."""
        steps = int(self.steps_now)
        self.steps_due = max(self.steps_due - 1, 0)
        return steps


def next_speed(speed: float, faster: bool) -> float | None:
    """The next entry of SPEEDS above or below a time scale, None beyond the ends. However often you go up and then
    down, you pass exactly 1."""
    if faster:
        return next((entry for entry in SPEEDS if entry > speed), None)
    return next((entry for entry in reversed(SPEEDS) if entry < speed), None)
