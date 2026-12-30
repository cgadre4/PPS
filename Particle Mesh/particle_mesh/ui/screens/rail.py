"""The tools, at the left edge: one column of them, or two in a low window. A line lies between two groups."""
import itertools
from collections.abc import Mapping

from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import ToolButton
from particle_mesh.ui.kit.widgets.readouts import Divider
from particle_mesh.ui.screens.layout import TOOL, TOOL_GAP, TOOL_LINE, TOOL_PAD, Places
from particle_mesh.ui.screens.parts import Parts
from particle_mesh.ui.tools import Tool


def rail(parts: Parts, places: Places, tools: Mapping[str, Tool]) -> Panel:
    groups = [[f"tool.{tool.key}" for tool in group] for _, group in itertools.groupby(tools.values(), lambda tool: tool.group)]
    columns, step = places.rail_columns(len(tools), len(groups)), TOOL + TOOL_GAP
    width, y = 2 * TOOL_PAD + columns * step - TOOL_GAP, TOOL_PAD
    widgets: list[Widget] = []
    for group in groups:
        if widgets:
            widgets.append(Divider(f"{group[0]}.line", Rect(TOOL_PAD, y + (TOOL_LINE - TOOL_GAP) // 2, width - 2 * TOOL_PAD, 1)))
            y += TOOL_LINE
        for index, action in enumerate(parts.options(group)):
            place = Rect(TOOL_PAD + index % columns * step, y + index // columns * step, TOOL, TOOL)
            widgets.append(ToolButton(action.id, place, action))
        y += -(-len(group) // columns) * step
    return Panel("tools", places.rail(width, y - TOOL_GAP + TOOL_PAD), widgets, color=parts.color)
