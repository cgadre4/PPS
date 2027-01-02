"""
Shorter texts of where a line of a kernel is. Taichi 1.7.4 writes one for every statement and every expression that it turns into
a kernel, in case that one fails: the file, the line and the function, and then the source code, cut and underlined, which takes
longer than the rest of the text and most of the time that Python spends on a kernel. Here only the first line is written, and
that is enough to find the place. What a kernel does, and its file in Taichi's cache, stay the same.

$PPS_TAICHI_TEXTS=long leaves Taichi as it is, and so does any other version of it.
"""
import os
from typing import Any

import taichi as ti
from taichi.lang.ast import ast_transformer_utils

VERSION = 1, 7, 4
SWITCH = "PPS_TAICHI_TEXTS"


def _where(self: Any, node: Any) -> str:
    """ASTTransformerContext.get_pos_info without the source code."""
    return f'File "{self.file}", line {node.lineno + self.lineno_offset}, in {self.func.func.__name__}:\n'


def shorten() -> bool:
    """Call it before the first kernel is compiled. Returns whether the texts are the short ones now."""
    context = getattr(ast_transformer_utils, "ASTTransformerContext", None)
    if ti.__version__ != VERSION or not hasattr(context, "get_pos_info") or os.environ.get(SWITCH) == "long":
        return False
    context.get_pos_info = _where
    return True
