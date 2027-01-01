"""
Architecture rules for the particle_mesh package, checked statically (AST) so a violation fails fast:
- a module imports only from its own layer or lower ones (LAYERS);
- only particle_mesh.kernels imports the Taichi kernel modules (taichi_*);
- in ui, only what draws the cards knows them and their widgets;
- only physics.solver and the settings know which solver a name stands for: the others ask it what it has;
- ti.init / ti.reset appear only in particle_mesh.runtime.bootstrap;
- no file of the package is longer than MOST_LINES, and the engine has no more than MOST_METHODS;
- public functions and methods have type hints, those that Taichi compiles excepted.
"""
import ast
import os

import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(PM_DIR, "particle_mesh")
# Lowest first. __main__ only starts the app
LAYERS = ("geometry", "monitor", "number_text", "params", "config_values", "settings",
          "view_state", "runtime", "kernels", "physics", "render", "ui", "app",
          "__main__")


def _package_modules():
    for root, _, files in os.walk(PKG_DIR):
        for f in files:
            if f.endswith(".py"):
                path = os.path.join(root, f)
                rel = os.path.relpath(path, PM_DIR)[:-3].replace(os.sep, ".")
                yield (rel[:-len(".__init__")] if rel.endswith(".__init__") else rel), path


MODULES = sorted(_package_modules())


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import: the layers are told by the full name"
            yield from (f"{node.module}.{a.name}" for a in node.names)


def _layer(module):
    """Position in LAYERS; the package itself, which holds nothing, is below everything."""
    parts = module.split(".")
    return LAYERS.index(parts[1]) if len(parts) > 1 else -1


@pytest.mark.parametrize("module,path", MODULES, ids=[m for m, _ in MODULES])
def test_layering(module, path):
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for name in _imports(tree):
        if name.split(".")[0] == "particle_mesh":
            assert _layer(name) <= _layer(module), f"{module} imports {name}, which is above it"
        if name.startswith("particle_mesh.kernels.taichi_"):
            assert module.startswith("particle_mesh.kernels"), f"{module} imports {name}"
    if module != "particle_mesh.runtime.bootstrap":
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("init", "reset") \
                    and isinstance(node.value, ast.Name) and node.value.id == "ti":
                pytest.fail(f"{module} calls ti.{node.attr} (only runtime.bootstrap may)")


@pytest.mark.parametrize("module,path", [row for row in MODULES if row[0].startswith("particle_mesh.ui.screens")],
                         ids=lambda value: value.rsplit(".", 1)[-1] if value.startswith("particle_mesh") else "")
def test_the_cards_know_only_the_tables(module, path):
    """What a card shows comes from a table or the session, never from what computes it."""
    for name in _imports(ast.parse(open(path, encoding="utf-8").read())):
        assert not name.startswith(("particle_mesh.kernels", "particle_mesh.runtime", "torch", "taichi")), name
        if name.startswith("particle_mesh.physics."):
            assert name.split(".")[2] in ("registry", "scene_table"), name


@pytest.mark.parametrize("module,path", [row for row in MODULES if row[0] not in ("particle_mesh.physics.solver",
                                                                                  "particle_mesh.settings")],
                         ids=lambda value: value if value.startswith("particle_mesh") else "")
def test_nobody_asks_which_solver_it_is(module, path):
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.Compare):
            compared = {part.value for part in ast.walk(node) if isinstance(part, ast.Constant)}
            assert not compared & {"pm", "nbody"}, f"{module}, line {node.lineno}: ask engine.solver what it has"
        assert getattr(node, "attr", getattr(node, "id", "")) != "solver_type", f"{module}, line {node.lineno}"


WIDGETS = "ui", "panel", "widgets", "popovers", "floating", "cards", "surface", "painter"     # of particle_mesh.ui.kit
DRAWS = "app_ui", "paint_schedule", "start_screen", "screens", "kit"                     # of particle_mesh.ui


@pytest.mark.parametrize("module,path", [row for row in MODULES if row[0].startswith("particle_mesh.ui.")
                                         and row[0].split(".")[2] not in DRAWS],
                         ids=lambda value: value.rsplit(".", 1)[-1] if value.startswith("particle_mesh") else "")
def test_the_tables_know_no_card(module, path):
    """Keys, commands and scripts work without any."""
    for name in _imports(ast.parse(open(path, encoding="utf-8").read())):
        parts = name.split(".")
        if parts[:2] == ["particle_mesh", "ui"]:
            assert parts[2] not in ("app_ui", "start_screen", "screens"), name
            assert parts[2] != "kit" or parts[3] not in WIDGETS, name


MOST_LINES, MOST_METHODS = 450, 40         # what is new goes into a module of its own


@pytest.mark.parametrize("module,path", MODULES, ids=[m for m, _ in MODULES])
def test_no_file_is_too_long(module, path):
    with open(path, encoding="utf-8") as file:
        assert sum(1 for _ in file) <= MOST_LINES


def test_the_engine_has_not_too_many_methods():
    with open(dict(MODULES)["particle_mesh.physics.engine"], encoding="utf-8") as file:
        tree = ast.parse(file.read())
    engine, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SimulationEngine"]
    assert 0 < sum(isinstance(node, ast.FunctionDef) for node in engine.body) <= MOST_METHODS


def _public_functions(body):
    for node in body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            yield from _public_functions(node.body)
        elif isinstance(node, ast.FunctionDef) and (node.name == "__init__" or not node.name.startswith("_")):
            if not any(ast.unparse(decorator).startswith("ti.") for decorator in node.decorator_list):
                yield node


@pytest.mark.parametrize("module,path", MODULES, ids=[m for m, _ in MODULES])
def test_public_functions_have_type_hints(module, path):
    missing = []
    for function in _public_functions(ast.parse(open(path, encoding="utf-8").read()).body):
        arguments = function.args.posonlyargs + function.args.args + function.args.kwonlyargs
        if any(a.annotation is None and a.arg not in ("self", "cls") for a in arguments) \
                or (function.returns is None and function.name != "__init__"):
            missing.append(f"{function.name} (line {function.lineno})")
    assert not missing, f"{module}: {', '.join(missing)}"


def test_init_taichi_is_idempotent():
    import taichi as ti

    from particle_mesh.runtime import bootstrap
    assert bootstrap.is_initialized()
    arch = ti.lang.impl.current_cfg().arch
    assert bootstrap.init_taichi() == arch
    assert bootstrap.init_taichi("cpu") == arch      # already initialised: the preference is ignored
