"""
The window, with a fragment shader of our own for images: it also shows pictures of numbers (colormap.Indexed), two 16-bit
ones per texel with their colours in the last rows of the same image. At 4K that is 17 MB instead of the 33 of a picture in
colour, and GGUI copies every image twice on the CPU.

GGUI reads its shaders from the package folder that Python gives it, so the window gets a copy of that folder with one other
shader. All this is only for the version of Taichi that it was made for: with another shader than the known one the window
is an ordinary ti.ui.Window.
"""
import atexit
import functools
import hashlib
import math
import os
import shutil
import struct
import tempfile

import numpy as np
import taichi as ti
import torch
from taichi._lib import core as ti_core
from taichi.lang.impl import default_cfg, get_runtime
from taichi.ui.utils import check_ggui_availability

from particle_mesh.render.colormap import MAX_COLORS, Indexed

SHADER = os.path.join("shaders", "SetImage_vk_frag.spv")
FONT = os.path.join("assets", "Go-Regular.ttf")
# The SHA-256 of Taichi 1.7.4's shader, which ours takes the place of: it has the same inputs
KNOWN = "21c1524893e01545c56f1d3bc49f2a23777e1720ad4f9ee0dfc899f936194243"


class Window(ti.ui.Window):
    """ti.ui.Window, and takes_indexed: whether it can show the images that join() makes."""

    def __init__(self, name: str, res: tuple[int, int], vsync: bool = False, show_window: bool = True,
                 fps_limit: int = 1000, pos: tuple[int, int] = (100, 100)):
        package = _package()
        self.takes_indexed = package is not None
        if package is None:
            super().__init__(name, res, vsync, show_window, fps_limit, pos)
            return
        # What ti.ui.Window does, with another folder
        check_ggui_availability()
        self.window = ti_core.PyWindow(get_runtime().prog, name, res, pos, vsync, show_window, fps_limit, package,
                                       default_cfg().arch)


@functools.cache
def _package():
    """A folder like Taichi's own, with our shader. None: not possible here."""
    taichi = os.path.dirname(ti.__file__)
    try:
        with open(os.path.join(taichi, SHADER), "rb") as file:
            if hashlib.sha256(file.read()).hexdigest() != KNOWN:
                return None
        folder = tempfile.mkdtemp(prefix="particle_mesh_")
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
        shutil.copytree(os.path.join(taichi, "shaders"), os.path.join(folder, "shaders"))
        os.mkdir(os.path.join(folder, "assets"))
        shutil.copy(os.path.join(taichi, FONT), os.path.join(folder, FONT))
        with open(os.path.join(folder, SHADER), "wb") as file:
            file.write(shader())
    except OSError:
        return None
    return folder


# ---------------------------------------------------------------------- images of numbers

def color_rows(half: int) -> int:
    """How many rows of an image that is `half` texels high the colours of 65,536 numbers take. The shader has it too."""
    return 0xFFFF // half + 1


def join(picture: Indexed) -> torch.Tensor:
    """The image for a picture of numbers, (w + color_rows(h / 2), h / 2) int32, on its device. The height of the picture has
    to be even. Its very last texel is 0, transparent, which no other image has: so the shader knows it."""
    w, h = picture.index.shape
    image = torch.empty((w + color_rows(h // 2), h // 2), dtype=torch.int32, device=picture.index.device)
    image[:w].view(torch.int16).copy_(picture.index)        # keeps the lower 16 bits
    colors = image[w:].view(-1)
    colors[:len(picture.colors)] = picture.colors
    if picture.marks is not None:
        colors[MAX_COLORS:MAX_COLORS + len(picture.marks)] = picture.marks
    colors[-1:].zero_()
    return image


def numbers(image: np.ndarray, height: int) -> np.ndarray:
    """The numbers in an image that join() has made (uint32, on the host), as a (w, height) uint16 view."""
    return image[:len(image) - color_rows(height // 2)].view(np.uint16)


# ---------------------------------------------------------------------- the shader

def shader() -> bytes:
    """
    SPIR-V 1.0 of this GLSL. There is no compiler for it among our packages, so it is put together by hand.

        layout(binding = 0) uniform sampler2D image;        // (y, x), because Taichi's images are [x, y]
        layout(binding = 1) uniform UBO { vec2 lower, upper; float x_factor, y_factor; int is_transposed; } ubo;
        layout(location = 0) in vec2 uv;
        layout(location = 0) out vec4 color;

        void main() {
            ivec2 size = textureSize(image, 0);
            if (texelFetch(image, size - 1, 0).a > 0.5) {   // an ordinary picture: as Taichi's own shader draws it
                color = textureLod(image, clamp(uv * vec2(ubo.x_factor, ubo.y_factor), ubo.lower, ubo.upper).yx, 0.0);
                return;
            }
            int width = size.y - (65535 / size.x + 1);
            ivec2 cell = ivec2(uv * vec2(width, 2 * size.x));
            uint pair = packUnorm4x8(texelFetch(image, ivec2(cell.y >> 1, cell.x), 0));
            int number = int((pair >> ((cell.y & 1) << 4)) & 65535u);
            color = texelFetch(image, ivec2(number % size.x, width + number / size.x), 0);
        }
    """
    code = _Code()
    op, const = code.op, code.const
    op("Capability", 1)                                     # Shader
    op("Capability", 50)                                    # ImageQuery
    op("ExtInstImport", "glsl", _text("GLSL.std.450"))
    op("MemoryModel", 0, 1)
    op("EntryPoint", 4, "main", _text("main"), "uv", "color")
    op("ExecutionMode", "main", 7)                          # OriginUpperLeft
    for name in ("uv", "color"):
        op("Decorate", name, 30, 0)                         # Location
    for member, offset in enumerate((0, 8, 16, 20, 24)):
        op("MemberDecorate", "UBO", member, 35, offset)
    op("Decorate", "UBO", 2)                                # Block
    for name, binding in (("image", 0), ("ubo", 1)):
        op("Decorate", name, 34, 0)                         # DescriptorSet
        op("Decorate", name, 33, binding)

    op("TypeVoid", "void")
    op("TypeFunction", "function", "void")
    op("TypeBool", "bool")
    op("TypeFloat", "float", 32)
    op("TypeInt", "int", 32, 1)
    op("TypeInt", "uint", 32, 0)
    op("TypeVector", "vec2", "float", 2)
    op("TypeVector", "vec4", "float", 4)
    op("TypeVector", "ivec2", "int", 2)
    op("TypeStruct", "UBO", "vec2", "vec2", "float", "float", "int")
    op("TypeImage", "texture", "float", 1, 0, 0, 0, 1, 0)
    op("TypeSampledImage", "sampler2D", "texture")
    for pointer, storage, kind in (("in vec2", 1, "vec2"), ("out vec4", 3, "vec4"), ("uniform UBO", 2, "UBO"),
                                   ("uniform vec2", 2, "vec2"), ("uniform float", 2, "float"),
                                   ("uniform sampler2D", 0, "sampler2D")):
        op("TypePointer", pointer, storage, kind)
    for name, pointer, storage in (("uv", "in vec2", 1), ("color", "out vec4", 3), ("ubo", "uniform UBO", 2),
                                   ("image", "uniform sampler2D", 0)):
        op("Variable", pointer, name, storage)
    for value in (0, 1, 2, 3, 4, 0xFFFF):
        const("int", value)
    const("uint", 0xFFFF)
    const("float", 0.0)
    const("float", 0.5)
    op("ConstantComposite", "ivec2", "one", "int 1", "int 1")

    op("Function", "void", "main", 0, "function")
    op("Label", "start")
    op("Load", "vec2", "at", "uv")
    op("Load", "sampler2D", "sampler", "image")
    op("Image", "texture", "texels", "sampler")
    op("ImageQuerySizeLod", "ivec2", "size", "texels", "int 0")
    op("ISub", "ivec2", "last", "size", "one")
    op("ImageFetch", "vec4", "mark", "texels", "last", 2, "int 0")
    op("CompositeExtract", "float", "alpha", "mark", 3)
    op("FOrdGreaterThan", "bool", "opaque", "alpha", "float 0.5")
    op("SelectionMerge", "end", 0)
    op("BranchConditional", "opaque", "ordinary", "indexed")

    op("Label", "ordinary")
    for name, member in (("lower", 0), ("upper", 1)):
        op("AccessChain", "uniform vec2", f"its {name}", "ubo", f"int {member}")
        op("Load", "vec2", name, f"its {name}")
    for name, member in (("x factor", 2), ("y factor", 3)):
        op("AccessChain", "uniform float", f"its {name}", "ubo", f"int {member}")
        op("Load", "float", name, f"its {name}")
    op("CompositeConstruct", "vec2", "factors", "x factor", "y factor")
    op("FMul", "vec2", "scaled", "at", "factors")
    op("ExtInst", "vec2", "inside", "glsl", 43, "scaled", "lower", "upper")         # FClamp
    op("VectorShuffle", "vec2", "turned", "inside", "inside", 1, 0)
    op("ImageSampleExplicitLod", "vec4", "sampled", "sampler", "turned", 2, "float 0.0")
    op("Store", "color", "sampled")
    op("Branch", "end")

    op("Label", "indexed")
    op("CompositeExtract", "int", "half", "size", 0)
    op("CompositeExtract", "int", "length", "size", 1)
    op("SDiv", "int", "full rows", "int 65535", "half")
    op("IAdd", "int", "rows", "full rows", "int 1")
    op("ISub", "int", "width", "length", "rows")
    op("IMul", "int", "height", "half", "int 2")
    op("CompositeConstruct", "ivec2", "cells", "width", "height")
    op("ConvertSToF", "vec2", "cells as float", "cells")
    op("FMul", "vec2", "place", "at", "cells as float")
    op("ConvertFToS", "ivec2", "cell", "place")
    op("CompositeExtract", "int", "x", "cell", 0)
    op("CompositeExtract", "int", "y", "cell", 1)
    op("ShiftRightArithmetic", "int", "y of pair", "y", "int 1")
    op("CompositeConstruct", "ivec2", "pair at", "y of pair", "x")
    op("ImageFetch", "vec4", "pair as color", "texels", "pair at", 2, "int 0")
    op("ExtInst", "uint", "pair", "glsl", 55, "pair as color")                      # PackUnorm4x8
    op("BitwiseAnd", "int", "upper one", "y", "int 1")
    op("ShiftLeftLogical", "int", "shift", "upper one", "int 4")
    op("ShiftRightLogical", "uint", "shifted", "pair", "shift")
    op("BitwiseAnd", "uint", "bits", "shifted", "uint 65535")
    op("Bitcast", "int", "number", "bits")
    op("SRem", "int", "color y", "number", "half")
    op("SDiv", "int", "color row", "number", "half")
    op("IAdd", "int", "color x", "width", "color row")
    op("CompositeConstruct", "ivec2", "color at", "color y", "color x")
    op("ImageFetch", "vec4", "looked up", "texels", "color at", 2, "int 0")
    op("Store", "color", "looked up")
    op("Branch", "end")

    op("Label", "end")
    op("Return")
    op("FunctionEnd")
    return code.module()


_OPCODES = {"ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15, "ExecutionMode": 16, "Capability": 17,
            "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23, "TypeImage": 25,
            "TypeSampledImage": 27, "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33, "Constant": 43,
            "ConstantComposite": 44, "Function": 54, "FunctionEnd": 56, "Variable": 59, "Load": 61, "Store": 62,
            "AccessChain": 65, "Decorate": 71, "MemberDecorate": 72, "VectorShuffle": 79, "CompositeConstruct": 80,
            "CompositeExtract": 81, "ImageSampleExplicitLod": 88, "ImageFetch": 95, "Image": 100, "ImageQuerySizeLod": 103,
            "ConvertFToS": 110, "ConvertSToF": 111, "Bitcast": 124, "IAdd": 128, "ISub": 130, "IMul": 132, "FMul": 133,
            "SDiv": 135, "SRem": 138, "FOrdGreaterThan": 186, "ShiftRightLogical": 194, "ShiftRightArithmetic": 195,
            "ShiftLeftLogical": 196, "BitwiseAnd": 199, "SelectionMerge": 247, "Label": 248, "Branch": 249,
            "BranchConditional": 250, "Return": 253}


def _text(text):
    """The words of a string: UTF-8 that ends with a zero."""
    data = text.encode() + b"\0"
    return np.frombuffer(data.ljust(math.ceil(len(data) / 4) * 4, b"\0"), dtype="<u4").tolist()


class _Code:
    """Puts SPIR-V together. In the operands, a string is the name of a result and a number stands for itself."""

    def __init__(self):
        self._ids, self._words = {}, []

    def op(self, name: str, *operands: str | int | list[int]) -> None:
        words = []
        for operand in operands:
            if isinstance(operand, str):
                words.append(self._ids.setdefault(operand, len(self._ids) + 1))
            else:
                words.extend(operand if isinstance(operand, list) else [operand])
        self._words += [len(words) + 1 << 16 | _OPCODES[name], *words]

    def const(self, kind: str, value: float) -> None:
        """A constant with the name "kind value"."""
        word, = struct.unpack("<I", struct.pack("<f" if kind == "float" else "<I", value))
        self.op("Constant", kind, f"{kind} {value}", word)

    def module(self) -> bytes:
        header = [0x07230203, 0x10000, 0, len(self._ids) + 1, 0]        # magic number, version 1.0, no tool, bound of the ids
        return np.array(header + self._words, dtype="<u4").tobytes()
