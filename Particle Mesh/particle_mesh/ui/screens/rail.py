"""The tools, at the left edge."""
from collections.abc import Mapping

from particle_mesh.ui.kit.layout import Column, Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.buttons import ToolButton
from particle_mesh.ui.screens.layout import RAIL, Places
from particle_mesh.ui.screens.parts import Parts
from particle_mesh.ui.tools import Tool

PAD, GAP = 8, 4


def rail(parts: Parts, places: Places, tools: Mapping[str, Tool]) -> Panel:
    side = RAIL - 2 * PAD
    column = Column(Rect(PAD, PAD, side, 0), GAP)
    buttons = [ToolButton(action.id, column.take(side), action) for action in parts.options(f"tool.{key}" for key in tools)]
    return Panel("tools", places.rail(column.y - GAP + PAD), buttons, color=parts.color)
