"""The fused Taichi particle pass (kernels.taichi_particles) against the torch backend's separate passes, on one random state:
gather, kick, drift, deposit for the next solve, splat, and parking of particles that leave the mesh."""
import math

import pytest
import taichi as ti
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights
from particle_mesh.kernels.interface import NO_FORCE, PARKED, PARKED_KEY, Gas, Push, ToolForce
from particle_mesh.kernels.taichi_grid import BLOCK
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.view_state import ViewWindow
from support import DEVICE

W, H, CS = 128, 96, 2.0
UW, UH = W * CS, H * CS
GRID = GridSpec(W, H, CS)
N = 20000
WINDOW = ViewWindow(30.3, 20.7, 0.85, 90, 70)          # zoomed and offset: part of the mesh, plus some of nothing
CPU = torch.device('cpu')
ON_CUDA = ti.lang.impl.current_cfg().arch == ti.cuda and DEVICE.type == 'cuda'

# (block-local deposit, device). Taichi takes CPU tensors on every arch; ti.simt needs CUDA
FUSED = [pytest.param(False, CPU, id="global-cpu"),
         pytest.param(False, DEVICE, id="global-gpu", marks=pytest.mark.skipif(not ON_CUDA, reason="needs CUDA")),
         pytest.param(True, DEVICE, id="block-local", marks=pytest.mark.skipif(not ON_CUDA, reason="needs CUDA"))]


def _state(edges=True):
    """Random particles, sped up so that they move about a cell, every edge's outer half cell included."""
    g = torch.Generator().manual_seed(1)
    pos = torch.rand(N, 2, generator=g) * torch.tensor([UW, UH])
    vel = torch.randn(N, 2, generator=g) * 3.0
    if edges:
        k = 200                                             # per edge: within half a cell, and 4 x 5 in the corners
        half = torch.rand(4, k, generator=g) * CS / 2
        pos[0 * k:1 * k, 0] = half[0]
        pos[1 * k:2 * k, 0] = UW - 1e-3 - half[1]
        pos[2 * k:3 * k, 1] = half[2]
        pos[3 * k:4 * k, 1] = UH - 1e-3 - half[3]
        for c in range(4):
            corner = torch.rand(5, 2, generator=g) * CS / 2
            pos[4 * k + 5 * c:4 * k + 5 * (c + 1)] = torch.where(
                torch.tensor([c % 2 == 0, c < 2]), corner, torch.tensor([UW, UH]) - 1e-3 - corner)
        vel[:4 * k + 20] = 0.0                              # they stay: only the field moves them
    mass = torch.randint(0, 2, (N,), dtype=torch.int8, generator=g) * 2 - 1
    phi = torch.zeros(H, 2 * W)
    phi[:, :W] = torch.randn(H, W, generator=g) * 0.2
    phi[:, W:] = float('nan')                               # the convolution's garbage columns must never be read
    rho = (torch.rand(H, W, generator=g) - 0.2).clamp_(min=0.0) * 2.0           # a fifth of the cells is empty
    return pos, vel, mass, phi, rho


# (cells of the mesh per cell of the density, sound speed^2, gamma, floor, reference, cap). Accelerations of the order of the
# field's; the cap acts in about half the cells
GASES = {"no gas": None, "isothermal": (1, 4.0, 1.0, 0.3), "polytropic": (1, 3.0, 1.4, 0.3, 0.5, 1.1),
         "coarse isothermal": (2, 4.0, 1.0, 0.3), "coarse polytropic": (4, 3.0, 1.4, 0.3, 0.5, 1.1)}


def _gas(rho, model, device=CPU):
    if GASES[model] is None:
        return None
    stride, *scalars = GASES[model]
    return Gas(rho[::stride, ::stride].contiguous().to(device), stride * CS, *scalars)


def _store(backend, device, pos, vel, mass, tile=8, sort=True):
    store = ParticleStore(len(pos) + 7, GRID, device, backend)
    store.tile, store.tiles_x, store.tiles_y = tile, math.ceil(W / tile), math.ceil(H / tile)
    if sort:                                                # tile order, as the engine keeps it (same for every backend)
        keys = K.TorchBackend().sort_keys(pos, len(pos), CS * tile, store.tiles_x, store.tiles_y)
        order = torch.argsort(keys, stable=True)
        pos, vel, mass = pos[order], vel[order], mass[order]
    store.append(pos.to(device), vel.to(device), mass.to(device))
    return store


def _reference(pos, vel, mass, phi, push, gas, tile=8, sort=True):
    """The same step through the torch backend on the CPU: moved store, density of the particles still on the mesh, and
    their splat counts."""
    backend = K.TorchBackend()
    store = _store(backend, CPU, pos, vel, mass, tile, sort)
    density = torch.zeros(H, 2 * W)
    backend.deposit(store.pos, store.masses, store.num_active, density, CS, W)
    assert backend.advance(store, phi, density, CS, push, gas, WINDOW) is None
    n = store.num_active
    inside = store.inside(store.pos[:n])
    left = store.pos[:n][inside]
    backend.deposit(left, store.masses[:n][inside], len(left), density, CS, W)
    return store, inside, density[:, :W], backend.splat_view(left, len(left), WINDOW).long()


def _assert_same_step(store, got, row_pad, reference):
    """A step of the fused pass (counts, density with 7.0 in the padding) against _reference."""
    ref, inside, density, counts = reference
    p, v = store.pos[:N].cpu(), store.vel[:N].cpu()
    # Same tolerances as the parity test of the separate passes (test_kernels)
    assert (v[inside] - ref.vel[:N][inside]).abs().max() < 1e-4
    assert (p[inside] - ref.pos[:N][inside]).abs().max() < 1e-3
    assert bool((p[~inside] == PARKED).all()) and not v[~inside].any()
    assert int(store.escaped) == int((~inside).sum())
    assert (row_pad[:, :W].cpu() - density).abs().max() < 1e-4
    assert bool((row_pad[:, W:] == 7.0).all())
    # A particle within rounding of a render-cell border may fall on either side
    assert got.shape == (90, 70) and int((got.cpu().long() - counts).abs().sum()) <= 4
    assert torch.equal(store.masses[:N].cpu(), ref.masses[:N])


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("tile", [8, 32])
@pytest.mark.parametrize("gas", GASES)
@pytest.mark.parametrize("use_charge", [False, True])
@pytest.mark.parametrize("sort", [True, False], ids=["sorted", "unsorted"])
def test_fused_pass_matches_the_torch_backend(block_local, device, tile, gas, use_charge, sort):
    pos, vel, mass, phi, rho = _state()
    push = Push(0.37, 0.9, use_charge, 1.6, (0.3, -0.2))
    reference = _reference(pos, vel, mass, phi, push, _gas(rho, gas), tile, sort)
    assert 0 < int((~reference[1]).sum()) < N // 4          # some particles do leave

    backend = K.TaichiBackend(block_local)
    store = _store(backend, device, pos, vel, mass, tile, sort)
    row_pad = torch.full((H, 2 * W), 7.0, device=device)    # the pass overwrites the mesh, never the padding
    got = backend.advance(store, phi.to(device), row_pad, CS, push, _gas(rho, gas, device), WINDOW)
    _assert_same_step(store, got, row_pad, reference)


# As strong as the field, over half of the mesh, or over a corner and the world beyond it
TOOLS = {"pull": ToolForce(120.0, 90.0, 60.0, pull=4.0), "whirl": ToolForce(120.0, 90.0, 60.0, pull=-1.0, turn=5.0),
         "drag": ToolForce(120.0, 90.0, 60.0, drag=3.0, vx=6.0, vy=-2.0),
         "all": ToolForce(-5.0, 190.0, 80.0, 3.0, 2.0, 1.5, 4.0, 1.0)}


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("gas", ["no gas", "isothermal"])
def test_a_tool_under_the_cursor(block_local, device, tool, gas):
    """Some particles leave the mesh because of it. Outside its radius nothing changes, to the last bit."""
    pos, vel, mass, phi, rho = _state()
    pos[5000:5100] = PARKED
    vel[5000:5100] = 0.0
    passes = []
    for force in (NO_FORCE, TOOLS[tool]):
        push = Push(0.37, 0.9, True, 1.6, (0.3, -0.2), force)
        store = _store(K.TaichiBackend(block_local), device, pos, vel, mass, sort=False)
        row_pad = torch.full((H, 2 * W), 7.0, device=device)
        got = store.kernels.advance(store, phi.to(device), row_pad, CS, push, _gas(rho, gas, device), WINDOW)
        passes.append(store.vel[:N].cpu())
    inside, density, counts = _reference(pos, vel, mass, phi, push, _gas(rho, gas), sort=False)[1:]
    left = pos[:, 0] == PARKED
    reference = _store(K.TorchBackend(), CPU, pos, vel, mass, sort=False)
    reference.kernels.advance(reference, phi, torch.zeros(H, 2 * W), CS, push, _gas(rho, gas))
    assert (passes[1][inside] - reference.vel[:N][inside]).abs().max() < 1e-4
    assert (row_pad[:, :W].cpu() - density).abs().max() < 1e-4 and int((got.cpu().long() - counts).abs().sum()) <= 4
    assert not passes[1][left].any()
    force = TOOLS[tool]
    far = (pos - torch.tensor([force.x, force.y])).norm(dim=1) > force.radius
    assert torch.equal(passes[0][far], passes[1][far]) and not torch.equal(passes[0], passes[1])


@pytest.mark.skipif(not ON_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("tile", [8, 32])
@pytest.mark.parametrize("case", ["together", "its middle leaves", "half the other way"])
def test_a_block_that_moves_far_takes_its_patch_along(case, tile):
    """By 40 cells in one step, which is further than the patch reaches."""
    pos, vel, mass, phi, _ = _state(edges=False)
    order = _store(K.TorchBackend(), CPU, pos, vel, mass, tile)
    pos, vel, mass = (t[:N].clone() for t in (order.pos, order.vel, order.masses))
    place = torch.arange(N) % BLOCK
    vel /= 3.0
    vel[:, 0] += 40.0 * CS
    if case == "its middle leaves":
        vel[place == BLOCK // 2] = torch.tensor([0.0, -2.0 * UH])
    elif case == "half the other way":
        vel[place % 2 == 1, 0] *= -1.0
    push = Push(1.0)
    reference = _reference(pos, vel, mass, phi, push, None, tile, sort=False)
    store = _store(K.TaichiBackend(True), DEVICE, pos, vel, mass, tile, sort=False)
    row_pad = torch.full((H, 2 * W), 7.0, device=DEVICE)
    got = store.kernels.advance(store, phi.to(DEVICE), row_pad, CS, push, None, WINDOW)
    _assert_same_step(store, got, row_pad, reference)


@pytest.mark.skipif(not ON_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("tile", [8, 32])
@pytest.mark.parametrize("sort", [True, False], ids=["sorted", "unsorted"])
def test_block_local_deposit_matches_the_global_one(tile, sort):
    """With particles at and beyond every edge, parked ones, and both signs of charge, into a row-padded buffer."""
    pos, vel, mass, _, _ = _state()
    pos[1000:1010] = torch.tensor([UW + 0.4, -0.3])
    pos[2000:2600] = PARKED
    store = _store(K.TaichiBackend(), DEVICE, pos, vel, mass, tile, sort)
    grids = [torch.full((H, 2 * W), 7.0, device=DEVICE) for _ in range(2)]
    for grid, block_local in zip(grids, (False, True), strict=True):
        K.TaichiBackend(block_local).deposit(store.pos, store.masses, N, grid, CS, W, tile)
    assert (grids[0] - grids[1]).abs().max() < 1e-4 and bool((grids[1][:, W:] == 7.0).all())
    live = pos[:, 0] >= 0
    live[1000:1010] = True
    assert float(grids[1][:, :W].double().sum()) == pytest.approx(float(mass[live].sum()), abs=1e-2)


@pytest.mark.parametrize("block_local,device", FUSED)
def test_force_is_not_halved_at_any_edge(block_local, device):
    """phi = -x - y has the same force everywhere, up to the last half cell of every edge."""
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    phi = torch.zeros(H, 2 * W)
    phi[:, :W] = -(x + y) / 2                               # prescaled by 1 / (2 dx), dx in cells
    points = [0.05, 0.4, 0.6, 1.4]
    xs = [p * CS for p in points] + [UW - p * CS for p in points] + [UW / 2]
    ys = [p * CS for p in points] + [UH - p * CS for p in points] + [UH / 2]
    pos = torch.tensor([[a, b] for a in xs for b in ys])
    store = _store(K.TaichiBackend(block_local), device, pos, torch.zeros_like(pos),
                   torch.ones(len(pos), dtype=torch.int8), sort=False)
    store.kernels.advance(store, phi.to(device), torch.zeros(H, 2 * W, device=device), CS, Push(1e-3))
    assert (store.vel[:len(pos)].cpu() / 1e-3 - 1.0).abs().max() < 1e-4


@pytest.mark.parametrize("device", {CPU, DEVICE if ON_CUDA else CPU}, ids=str)
@pytest.mark.parametrize("sigma,stride", [(1.0, 1), (10.0, 1), (5.0, 2), (10.0, 4)])
def test_smoothing_matches_the_torch_backend(device, sigma, stride):
    """On a row-padded buffer whose other columns are garbage, with a kernel wider than the distance to the edges."""
    rho = _state()[4]
    padded = torch.full((H, 2 * W), float('nan'))
    padded[:, :W] = rho
    weights = gaussian_weights(sigma, device, stride)
    out = K.TaichiBackend().smooth(padded.to(device), W, weights, stride)
    assert out.shape == (H // stride, W // stride) and out.is_contiguous()
    reference = K.TorchBackend().smooth(padded, W, weights.cpu(), stride)
    assert torch.equal(reference, gaussian_smooth(rho, weights.cpu(), stride))
    assert (out.cpu() - reference).abs().max() <= 2e-6 * reference.max()


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("draw", [True, False], ids=["splat", "no splat"])
def test_escapes_are_parked_counted_and_ignored(block_local, device, draw):
    """Through every edge, or with a NaN or infinite velocity. Parked particles are skipped by every later pass. Without
    a splat, its unused argument must not disturb the count (CPU tensors on a GPU arch are copied in and out)."""
    inf, nan = float('inf'), float('nan')
    mid = [UW / 2, UH / 2]
    pos = torch.tensor([mid, [1.0, 50.0], mid, [UW - 1.0, 50.0], [50.0, 1.0], [50.0, UH - 1.0], mid, mid, mid])
    vel = torch.tensor([[0.0, 0.0], [-9.0, 0.0], [1.0, 2.0], [9.0, 0.0], [0.0, -9.0], [0.0, 9.0], [nan, 0.0], [0.0, nan],
                        [inf, 0.0]])
    live = [0, 2]
    backend = K.TaichiBackend(block_local)
    store = _store(backend, device, pos, vel, torch.ones(len(pos), dtype=torch.int8), sort=False)
    phi, density = torch.zeros(H, 2 * W, device=device), torch.zeros(H, 2 * W, device=device)
    window = ViewWindow(0.0, 0.0, 0.5, W, H) if draw else None
    for _ in range(3):
        counts = backend.advance(store, phi, density, CS, Push(1.0), None, window)
        assert int(store.escaped) == 7                      # each one counted once
        assert float(density.sum()) == pytest.approx(2.0)
        assert int(counts.sum()) == 2 if draw else counts is None
    p, v = store.pos[:len(pos)].cpu(), store.vel[:len(pos)].cpu()
    parked = [i for i in range(len(pos)) if i not in live]
    assert bool((p[parked] == PARKED).all()) and not v[parked].any()
    assert torch.allclose(p[live], torch.tensor([mid, [mid[0] + 3.0, mid[1] + 6.0]]))
    # The separate passes skip them too
    backend.deposit(store.pos, store.masses, store.num_active, density, CS, W)
    assert float(density.sum()) == pytest.approx(2.0)
    everything = ViewWindow(PARKED * 2, PARKED * 2, 64 / 4e6, 64, 64)
    assert int(backend.splat_view(store.pos, store.num_active, everything).sum()) == 2


@pytest.mark.skipif(not ON_CUDA, reason="needs CUDA")
def test_a_whole_block_in_one_cell_does_not_overflow():
    """The block-local sums are fixed point: 4 blocks of 512 equal charges in one cell, for both signs."""
    for q in (1, -1):
        pos = torch.full((2048, 2), 33.0)                   # a cell centre: all the weight goes to one cell
        backend = K.TaichiBackend(True)
        store = _store(backend, DEVICE, pos, torch.zeros(2048, 2), torch.full((2048,), q, dtype=torch.int8))
        density = torch.zeros(H, 2 * W, device=DEVICE)
        backend.advance(store, torch.zeros_like(density), density, CS, Push(1.0))
        assert float(density[16, 16]) == 2048 * q and float(density.abs().sum()) == 2048


def test_torch_sort_keys():
    """The row-major tile index minus 32768; positions beyond an edge belong to the edge tiles."""
    pos = torch.tensor([[0.5, 0.5], [8191.5, 0.5], [0.5, 40.0], [70.0, 100.0], [8191.5, 8191.5], [-3.0, 9000.0]])
    keys = K.TorchBackend().sort_keys(pos.to(DEVICE), len(pos), 32.0, 256, 256)
    assert keys.dtype == torch.int16
    assert (keys.int() + 32768).tolist() == [0, 255, 256, 3 * 256 + 2, 65535, 255 * 256]


@pytest.mark.skipif(ti.lang.impl.current_cfg().arch not in (ti.cuda, ti.x64, ti.arm64),
                    reason="the kernel needs int16 arrays, and is only used on these Taichi archs")
def test_taichi_sort_keys_match_and_reserve_one_for_parked_particles():
    pos = _state()[0]
    pos[7] = PARKED
    store = ParticleStore(1, GRID, CPU, K.TorchBackend())
    live = torch.arange(N) != 7
    args = (N, CS * store.tile, store.tiles_x, store.tiles_y)
    keys = K.TaichiBackend().sort_keys(pos, *args)
    assert keys.dtype == torch.int16 and int(keys[7]) == PARKED_KEY
    assert torch.equal(keys[live], K.TorchBackend().sort_keys(pos, *args)[live])
    # The last tile of a 256 x 256 tile grid does not get the parked particles' key
    corner = torch.tensor([[8191.5, 8191.5], [0.5, 0.5], [PARKED, PARKED]])
    assert K.TaichiBackend().sort_keys(corner, 3, 32.0, 256, 256).tolist() == [PARKED_KEY - 1, -32768, PARKED_KEY]
