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

    def steps_this_frame(self) -> int:
        """0 or 1: how often to call engine.step in this frame."""
        if not self.paused:
            return 1
        if self.steps_due == 0:
            return 0
        self.steps_due -= 1
        return 1


def next_speed(speed: float, faster: bool) -> float | None:
    """The next entry of SPEEDS above or below a time scale, None beyond the ends. However often you go up and then
    down, you pass exactly 1."""
    if faster:
        return next((entry for entry in SPEEDS if entry > speed), None)
    return next((entry for entry in reversed(SPEEDS) if entry < speed), None)
