"""How large the user interface is in a window. It knows no card and no widget: the commands ask it, too."""
from particle_mesh.ui.kit.tokens import ui_scale

# In logical pixels. All cards still fit into a window of this size; for a smaller one everything is made smaller
SMALLEST = 1096, 616


def fitting_scale(width: int, height: int, factor: float = 1.0) -> float:
    """Device pixels per logical pixel for a window of this size. factor: how much larger than usual the user wants it."""
    return min(ui_scale(height, factor), width / SMALLEST[0], height / SMALLEST[1])
