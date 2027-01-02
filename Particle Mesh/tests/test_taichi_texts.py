"""What Taichi says about a kernel that is wrong (runtime.taichi_texts): less than it used to, but still where."""
import importlib.util
from types import SimpleNamespace

import pytest
import taichi as ti
from taichi.lang.ast import ast_transformer_utils

from particle_mesh.runtime import taichi_texts


@ti.kernel
def faulty(n: ti.i32):
    for i in range(n):
        print(i + nobody_knows_this)            # noqa: F821


LINE = faulty.__wrapped__.__code__.co_firstlineno + 3


def test_a_faulty_kernel_names_its_place():
    with pytest.raises(ti.TaichiCompilationError) as error:
        faulty(1)
    text = str(error.value)
    assert f'test_taichi_texts.py", line {LINE}, in faulty:\n' in text and "nobody_knows_this" in text


def test_it_is_the_first_line_of_what_taichi_would_say(monkeypatch):
    spec = importlib.util.spec_from_file_location("untouched", ast_transformer_utils.__file__)
    untouched = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(untouched)
    context = SimpleNamespace(file="a.py", lineno_offset=40, func=SimpleNamespace(func=faulty), src=["    x = y"], indent=4)
    node = SimpleNamespace(lineno=1, end_lineno=1, col_offset=0, end_col_offset=5)
    long = untouched.ASTTransformerContext.get_pos_info(context, node)
    assert taichi_texts._where(context, node) == long.splitlines(keepends=True)[0] != long


@pytest.mark.parametrize("version,switch,short", [((1, 7, 4), None, True), ((1, 7, 4), "long", False), ((1, 8, 0), None, False)])
def test_when_it_leaves_taichi_alone(monkeypatch, version, switch, short):
    context = type("Context", (), {"get_pos_info": None})
    monkeypatch.setattr(ast_transformer_utils, "ASTTransformerContext", context)
    monkeypatch.setattr(ti, "__version__", version)
    monkeypatch.delenv(taichi_texts.SWITCH, raising=False)
    if switch:
        monkeypatch.setenv(taichi_texts.SWITCH, switch)
    assert taichi_texts.shorten() == short == (context.get_pos_info is taichi_texts._where)
    monkeypatch.delattr(ast_transformer_utils, "ASTTransformerContext")
    assert not taichi_texts.shorten()
