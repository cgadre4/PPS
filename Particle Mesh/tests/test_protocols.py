"""The interfaces are kept: whoever is behind one has all of its members, with the same arguments, and the views read no more of
a field solver than the interface promises."""
import ast
import dataclasses
import inspect

import pytest

from particle_mesh.kernels import TaichiBackend, TorchBackend
from particle_mesh.kernels.convolution import Convolution, TaichiConvolution, TaichiConvolution4096, TorchConvolution
from particle_mesh.kernels.interface import FusedKernels, ParticleKernels
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.pm_solver import ParticleMeshSolver
from particle_mesh.physics.solver import FieldSolver, Solver
from support import TEST_SETTINGS, make_engine
from test_layering import MODULES

SMALL = dataclasses.replace(TEST_SETTINGS, grid_w=128, grid_h=128, max_particles=1000, initial_particles=10,
                            nbody_initial_particles=10)
PAIRS = [(TaichiBackend, FusedKernels), (TorchBackend, ParticleKernels), (ParticleMeshSolver, FieldSolver),
         (DirectNBodySolver, Solver), (TorchConvolution, Convolution), (TaichiConvolution, Convolution),
         (TaichiConvolution4096, Convolution)]


def _name(cls):
    return cls.__name__


def _methods(protocol):
    return {name: member for cls in protocol.__mro__ for name, member in vars(cls).items()
            if inspect.isfunction(member) and not name.startswith("_")}


def _values(protocol):
    return {name for cls in protocol.__mro__ for name in inspect.get_annotations(cls) if not name.startswith("_")}


def _arguments(function):
    """(name, kind, default) of each."""
    return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]


@pytest.mark.parametrize("has,wants", PAIRS, ids=_name)
def test_every_method_is_there_with_the_same_arguments(has, wants):
    methods = _methods(wants)
    assert methods
    for name, method in methods.items():
        assert callable(getattr(has, name, None)), f"{has.__name__} has no {name}"
        assert _arguments(getattr(has, name)) == _arguments(method), f"{has.__name__}.{name}"


@pytest.mark.parametrize("solver,wants", [("pm", FieldSolver), ("nbody", Solver)])
def test_every_value_is_there(solver, wants):
    engine = make_engine(10, solver, SMALL)
    assert _values(wants)
    assert not [name for name in _values(wants) if not hasattr(engine.solver, name)]
    assert engine.solver.has_field == (wants is FieldSolver)


@pytest.mark.parametrize("has,wants", [pair for pair in PAIRS if pair[1] not in (FieldSolver, Solver)], ids=_name)
def test_every_constant_is_there(has, wants):
    assert _values(wants) and all(hasattr(has, name) for name in _values(wants))


def _is_field(node):
    return isinstance(node, ast.Attribute) and node.attr == "field" and ast.unparse(node.value).endswith("engine")


def _reads(tree):
    """(line, name) of everything that is read from engine.field, also under another name."""
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        fields = {argument.arg for argument in function.args.args if argument.arg == "solver"}      # it was handed on
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                target, value = node.targets[0], node.value
                both = isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple)
                pairs = zip(target.elts, value.elts, strict=True) if both else [(target, value)]
                fields |= {name.id for name, what in pairs if isinstance(name, ast.Name) and _is_field(what)}
        for node in ast.walk(function):
            if isinstance(node, ast.Attribute) and (_is_field(node.value) or getattr(node.value, "id", None) in fields):
                yield node.lineno, node.attr


def test_the_views_read_only_what_a_field_solver_promises():
    promised, read = _values(FieldSolver) | set(_methods(FieldSolver)), set()
    for module, path in MODULES:
        if module.startswith(("particle_mesh.render", "particle_mesh.ui", "particle_mesh.physics.conservation",
                              "particle_mesh.physics.measurement")):
            with open(path, encoding="utf-8") as file:
                tree = ast.parse(file.read())
            for line, name in _reads(tree):
                assert name in promised, f"{module}, line {line}: engine.field.{name} is not in FieldSolver"
                read.add(name)
    assert len(read) >= 3, read             # it has found them
