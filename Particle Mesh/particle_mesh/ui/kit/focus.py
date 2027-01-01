"""Where the keys lead to on a card: which of its widgets can have the focus, and which one comes next."""
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget

WAYS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def stops(panel: Panel) -> list[Widget]:
    """The widgets that the keys can lead to."""
    return [widget for widget in panel.widgets if widget.interactive and widget.enabled()]


def next_towards(panel: Panel, widget: Widget | None, dx: int, dy: int) -> Widget | None:
    """The nearest one that way, rather straight on than aside. From nowhere: the one that is chosen, or the first."""
    widgets = stops(panel)
    if widget is None:
        return next((w for w in widgets if w.chosen), widgets[0] if widgets else None)

    def way(other: Widget) -> tuple[float, float]:
        x, y = (a - b for a, b in zip(other.rect.centre, widget.rect.centre, strict=True))
        return x * dx + y * dy, abs(x * dy) + abs(y * dx)
    ahead = [(along + 2.0 * aside, i) for i, (along, aside) in enumerate(map(way, widgets)) if along > 1.0]
    return widgets[min(ahead)[1]] if ahead else None
