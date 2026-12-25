"""Launching Taichi kernels on PyTorch tensors (kernels.taichi_launch)."""
import weakref

import taichi as ti
import torch

from particle_mesh.kernels.taichi_launch import launch


def test_launch_does_not_pin_the_first_arguments():
    """Taichi 1.7.4 keeps the arguments a kernel was compiled with alive for good (kernels.taichi_launch)."""
    @ti.kernel
    def add(a: ti.types.ndarray(), n: ti.i32, value: ti.f32, twice: ti.template()):
        for i in range(n):
            a[i] += value
            if ti.static(twice):
                a[i] += value

    for twice in (False, True):                             # each specialisation has its own first launch
        a = torch.zeros(5)
        launch(add, (a,), 5, (1.5,), (twice,))
        assert a.tolist() == [3.0 if twice else 1.5] * 5
        dead = weakref.ref(a)
        del a
        assert dead() is None
