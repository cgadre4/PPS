"""
An assembler for SPIR-V, the form in which Vulkan takes its shaders. There is no compiler for them among our packages, so
render/window_shader.py writes its program with this: values with operators, and `with code.when(condition):`.
The numbers of the instructions and of GLSL's functions are from the SPIR-V specification and its "Extended Instructions for
GLSL".
"""
import contextlib
import math
import struct
from collections.abc import Iterator

import numpy as np

_OPCODES = {"ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15, "ExecutionMode": 16, "Capability": 17,
            "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22, "TypeVector": 23, "TypeImage": 25,
            "TypeSampledImage": 27, "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33, "Constant": 43,
            "Function": 54, "FunctionEnd": 56, "Variable": 59, "Load": 61, "Store": 62, "AccessChain": 65, "Decorate": 71,
            "MemberDecorate": 72, "VectorShuffle": 79, "CompositeConstruct": 80, "CompositeExtract": 81,
            "ImageSampleExplicitLod": 88, "ImageFetch": 95, "Image": 100, "ImageQuerySizeLod": 103, "ConvertFToS": 110,
            "ConvertSToF": 111, "Bitcast": 124, "IAdd": 128, "FAdd": 129, "ISub": 130, "FSub": 131, "IMul": 132, "FMul": 133,
            "SDiv": 135, "FDiv": 136, "SRem": 138, "VectorTimesScalar": 142, "LogicalAnd": 167, "INotEqual": 171,
            "ULessThan": 176, "FOrdGreaterThan": 186, "ShiftRightLogical": 194, "ShiftRightArithmetic": 195,
            "ShiftLeftLogical": 196, "BitwiseAnd": 199, "SelectionMerge": 247, "Label": 248, "Branch": 249,
            "BranchConditional": 250, "Return": 253}
_FUNCTIONS = {"roundEven": 2, "abs": 4, "sin": 13, "cos": 14, "atan2": 25, "least": 37, "min": 39, "max": 40, "clamp": 43,
              "packUnorm4x8": 55, "length": 66}         # min: of ints, least and max: of floats
_ELEMENT = {"vec2": "float", "vec4": "float", "ivec2": "int"}


def text(value: str) -> list[int]:
    """The words of a string: UTF-8 that ends with a zero."""
    data = value.encode() + b"\0"
    return np.frombuffer(data.ljust(math.ceil(len(data) / 4) * 4, b"\0"), dtype="<u4").tolist()


class Value:
    """The result of an instruction. Python's numbers beside it become constants of its type."""

    def __init__(self, code: "Code", name: str, kind: str):
        self.code, self.name, self.kind = code, name, kind
        self._element = _ELEMENT.get(kind, kind)

    def _with(self, integer: str, real: str, other: "Value | float") -> "Value":
        if not isinstance(other, Value):
            other = self.code.const(self._element, other)
        if self._element == "float" != self.kind and other.kind == "float":
            assert real == "FMul"
            return self.code.value("VectorTimesScalar", self.kind, self, other)
        return self.code.value(real if self._element == "float" else integer, self.kind, self, other)

    def __add__(self, other: "Value | float") -> "Value":
        return self._with("IAdd", "FAdd", other)

    def __sub__(self, other: "Value | float") -> "Value":
        return self._with("ISub", "FSub", other)

    def __rsub__(self, other: float) -> "Value":
        return self.code.const(self._element, other) - self

    def __mul__(self, other: "Value | float") -> "Value":
        return self._with("IMul", "FMul", other)

    def __truediv__(self, other: "Value | float") -> "Value":
        return self._with("SDiv", "FDiv", other)

    def __mod__(self, other: "Value | int") -> "Value":
        return self._with("SRem", "", other)

    def __and__(self, other: "Value | int") -> "Value":
        return self.code.value("LogicalAnd", "bool", self, other) if self.kind == "bool" else self._with("BitwiseAnd", "", other)

    def __rshift__(self, other: "Value | int") -> "Value":
        """Zeros come in from the left if it is a uint, the sign if it is an int."""
        return self._with("ShiftRightLogical" if self.kind == "uint" else "ShiftRightArithmetic", "", other)

    def __lshift__(self, other: "Value | int") -> "Value":
        return self._with("ShiftLeftLogical", "", other)

    def __gt__(self, other: float) -> "Value":
        assert self.kind == "float"
        return self.code.value("FOrdGreaterThan", "bool", self, self.code.const("float", other))

    def __getitem__(self, part: int) -> "Value":
        return self.code.value("CompositeExtract", self._element, self, part)

    def is_set(self) -> "Value":
        """Whether an integer is not 0."""
        return self.code.value("INotEqual", "bool", self, self.code.const(self.kind, 0))

    def within(self, count: "Value | int") -> "Value":
        """Whether 0 <= this < count, for integers: read without its sign, a negative one is larger than any count."""
        count = count if isinstance(count, Value) else self.code.const(self.kind, count)
        return self.code.value("ULessThan", "bool", self, count)

    def to_float(self) -> "Value":
        return self.code.value("ConvertSToF", {"int": "float", "ivec2": "vec2"}[self.kind], self)

    def to_int(self) -> "Value":
        """Towards zero."""
        return self.code.value("ConvertFToS", {"float": "int", "vec2": "ivec2"}[self.kind], self)

    def bits(self, kind: str) -> "Value":
        """The same bits as another type."""
        return self.code.value("Bitcast", kind, self)


class Variable:
    """A place in memory."""

    def __init__(self, code: "Code", name: str, kind: str):
        self._code, self.name, self._kind = code, name, kind

    def get(self) -> Value:
        return self._code.value("Load", self._kind, self.name)

    def set(self, value: Value) -> None:
        self._code.op("Store", self.name, value)


class Code:
    """Puts SPIR-V 1.0 together. In the operands, a string is the name of a result and a number stands for itself."""

    def __init__(self):
        self._ids: dict[str, int] = {}
        self._head: list[int] = []              # what comes before the function: types, constants, variables
        self._body: list[int] = []
        self._constants: set[str] = set()
        self._count = 0

    def op(self, name: str, *operands: "str | Value | int | list[int]") -> None:
        """One instruction, its operands in the order of the specification: the type of the result, the result, the rest."""
        self._add(self._body if self._body or name == "Function" else self._head, name, operands)

    def _add(self, target, name, operands):
        words = []
        for operand in operands:
            if isinstance(operand, Value):
                operand = operand.name
            if isinstance(operand, str):
                words.append(self._ids.setdefault(operand, len(self._ids) + 1))
            else:
                words.extend(operand if isinstance(operand, list) else [operand])
        target += [len(words) + 1 << 16 | _OPCODES[name], *words]

    def _new(self, what):
        self._count += 1
        return f"{what} {self._count}"

    def const(self, kind: str, number: float) -> Value:
        """A constant, made when it is first asked for. Its type has to be there."""
        name = f"{kind} {number}"
        if name not in self._constants:
            self._constants.add(name)
            word, = struct.unpack("<I", struct.pack({"float": "<f", "int": "<i", "uint": "<I"}[kind], number))
            self._add(self._head, "Constant", (kind, name, word))
        return Value(self, name, kind)

    def value(self, name: str, kind: str, *operands: "str | Value | int") -> Value:
        """An instruction with a result of this type."""
        result = self._new("value")
        self.op(name, kind, result, *operands)
        return Value(self, result, kind)

    def call(self, function: str, kind: str, *arguments: "Value | float") -> Value:
        """A function of GLSL. Numbers become constants of the result's type."""
        given = (a if isinstance(a, Value) else self.const(kind, a) for a in arguments)
        return self.value("ExtInst", kind, "glsl", _FUNCTIONS[function], *given)

    def join(self, kind: str, *parts: "Value | float") -> Value:
        """A vector of these."""
        given = (part if isinstance(part, Value) else self.const(_ELEMENT[kind], part) for part in parts)
        return self.value("CompositeConstruct", kind, *given)

    @contextlib.contextmanager
    def when(self, condition: Value, otherwise: bool = False) -> Iterator[None]:
        """What is written inside runs only if the condition holds. otherwise: only if it does not."""
        inside, after = self._new("inside"), self._new("after")
        self.op("SelectionMerge", after, 0)
        self.op("BranchConditional", condition, *((after, inside) if otherwise else (inside, after)))
        self.op("Label", inside)
        yield
        self.op("Branch", after)
        self.op("Label", after)

    def module(self) -> bytes:
        header = [0x07230203, 0x10000, 0, len(self._ids) + 1, 0]        # magic number, version 1.0, no tool, bound of the ids
        return np.array(header + self._head + self._body, dtype="<u4").tobytes()
