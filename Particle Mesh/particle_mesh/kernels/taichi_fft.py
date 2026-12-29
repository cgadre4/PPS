"""
The open-boundary convolution of the 8192 x 8192 mesh (padded side 16384) as Taichi CUDA kernels: its column half
(column_conv), and the transform of the rows back from it (inverse_rows). torch does the first transform of the rows.

Between the row transforms, every spectrum column needs: zero-pad 8192 -> 16384, FFT, multiply by the real kernel,
inverse FFT, keep the first 8192 values. column_conv does all of it per column inside one thread block, so the padded
column never reaches VRAM. Algorithm:
- The length-16384 transform is split 4 ways by frequency mod 4. Part q is the length-4096 transform of
  (x[t] + (-i)^q x[t + 4096]) w_16384^(q t); the other two quarters are padding zeros and are never read.
- 4096 = 16^3: 256 threads hold 16 values each and run three radix-16 stages, with two exchanges through 16 KB of
  shared memory (real parts, then imaginary parts, through the same array).
- The forward stages leave the frequencies in "thread order" (thread_freq). The kernel is stored in that order
  (thread_kernel), so nothing is ever reordered, and the inverse runs the stages backwards from there.
- The four inverse parts are summed into output rows 0..8191; the discarded half is never computed.

What the speed depends on (3.3 ms for the 8193 columns on an RTX 5090):
- Taichi compiles block kernels for at least two blocks per SM, which leaves 128 registers per thread at 256 threads.
  Hence radix 16 (a 512-thread radix-8 version was slower) and partial sums kept outside the registers.
- Those of rows 0..4095 stay in 32 KB more of shared memory, so that only their final values are written to VRAM. Those of
  the other half pass through the output array: with 80 KB of shared memory per block the kernel crashes.
- Each warp loads one contiguous line of the twiddle table; one sparse 16384-entry table cost 3 ms.
- Complex values are loaded as one int64 (tensor.view(torch.int64)), not as two float32.

inverse_rows makes 8192 real values of every row from two transforms of 4096 (1.4 ms). torch's inverse FFT needs 1.7, because
it first copies its input, which lies the wrong way round, and computes the discarded half as well.
- With w_n = exp(-2 pi i / n): the real row of length 16384 is a complex one of length 8192, z[t] = x[2 t] + i x[2 t + 1],
  whose spectrum is Z[k] = X[k] + X*[8192 - k] + i w_16384^-k (X[k] - X*[8192 - k]) (unnormalised).
- That is split by the parity of k, and only the first half of z is put together.
- Both values that Z[k] needs are read once: their threads trade them through 32 KB of shared memory.

column_conv_4096 is column_conv for the 4096 x 4096 mesh: two parts of 4096, and only one of its two quarters is kept.

Compiling column_conv takes about 20 s once per machine (Taichi's offline cache), then about 1 s per process; inverse_rows
about 7 s and 0.7 s; column_conv_4096 about 15 s and 0.7 s.
"""
import math

import taichi as ti
import torch

SIZE = 16384                       # padded side S: length of the column transform
ROWS = SIZE // 2                   # non-zero input rows, and rows kept in the output
SPLIT = 4                          # parts, by frequency mod 4
POINTS = SIZE // SPLIT             # length of one part: 16^3
THREADS = 256                      # threads per block (one block per column), 16 values each
_COLUMN_SHIFT = 8                  # log2(THREADS)

# Offsets of the tables in twiddles()
_STAGE1 = SPLIT * THREADS
_STAGE2 = _STAGE1 + 16 * THREADS
_SPLIT_STEP = _STAGE2 + 256
_ROW_STEP = _SPLIT_STEP + 16 * SPLIT
_HALF_STEP = _ROW_STEP + 2 * THREADS

_nd = ti.types.ndarray


def twiddles(device: torch.device) -> torch.Tensor:
    """
    All twiddle factors, packed complex64 -> int64, as six tables in the order the threads read them
    (w_n = exp(-2 pi i / n)): [q * THREADS + t] w_16384^(q t); [_STAGE1 + r * THREADS + t] w_4096^(r t);
    [_STAGE2 + 16 r + j] w_256^(r j); [_SPLIT_STEP + 16 q + r] w_64^(q r); for the rows
    [_ROW_STEP + q * THREADS + t] w_16384^(2 thread_freq[t] + q) and [_HALF_STEP + t] w_8192^t.
    """
    def products(rows, cols, n):
        i, j = (torch.arange(m, dtype=torch.float64) for m in (rows, cols))
        return torch.outer(i, j).flatten() / n

    frequency = 2.0 * thread_freq(torch.device("cpu"))[:THREADS].double()
    angle = -2.0 * math.pi * torch.cat([products(SPLIT, THREADS, SIZE), products(16, THREADS, POINTS),
                                        products(16, 16, 256), products(SPLIT, 16, 64),
                                        frequency / SIZE, (frequency + 1.0) / SIZE, products(2, THREADS, ROWS)[THREADS:]])
    table = torch.stack((torch.cos(angle), torch.sin(angle)), 1).to(torch.float32)
    return torch.view_as_complex(table).to(device).view(torch.int64)


def thread_freq(device: torch.device) -> torch.Tensor:
    """(4096,) frequency within a part held at index t + 256 r (thread t, value r) after the forward stages."""
    p = torch.arange(POINTS, device=device)
    t = p % THREADS
    return (t >> 4) | ((t & 15) << 4) | ((p // THREADS) << 8)


def thread_kernel(kernel: torch.Tensor) -> torch.Tensor:
    """(S, M) real kernel, even in ky -> (M, parts, 4096) in the order the threads read it: entry (kx, q, p) is
    ky = parts * thread_freq[p] + q. Only the rows ky <= S / 2 are read. S: 4096 for each part."""
    k, size = thread_freq(kernel.device), len(kernel)
    parts = size // POINTS
    out = torch.empty((kernel.shape[1], parts, POINTS), device=kernel.device)
    for q in range(parts):
        ky = parts * k + q
        out[:, q] = kernel[torch.minimum(ky, size - ky)].t()
    return out


@ti.func
def unpack(v):
    """int64 -> (re, im)"""
    return ti.bit_cast(ti.cast(v, ti.i32), ti.f32), ti.bit_cast(ti.cast(v >> 32, ti.i32), ti.f32)


@ti.func
def pack(a, b):
    """(re, im) -> int64"""
    return (ti.cast(ti.bit_cast(b, ti.i32), ti.i64) << 32) | (ti.cast(ti.bit_cast(a, ti.i32), ti.i64) & ti.i64(0xffffffff))


@ti.func
def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


@ti.func
def ipow(q):
    """(-i)^q for q in 0..3"""
    return ti.select(q == 0, 1.0, ti.select(q == 2, -1.0, 0.0)), ti.select(q == 1, -1.0, ti.select(q == 3, 1.0, 0.0))


@ti.func
def dft4(ar, ai, br, bi, cr, ci, dr, di, sign: ti.template()):
    """sign: of the exponent (-1 forward, 1 inverse)"""
    p0r = ar + cr
    p0i = ai + ci
    p1r = ar - cr
    p1i = ai - ci
    p2r = br + dr
    p2i = bi + di
    p3r = -sign * (bi - di)
    p3i = sign * (br - dr)
    return p0r + p2r, p0i + p2i, p1r + p3r, p1i + p3i, p0r - p2r, p0i - p2i, p1r - p3r, p1i - p3i


@ti.func
def dft16(re0, im0, inverse: ti.template()):
    re = re0
    im = im0
    s = ti.static(1.0 if inverse else -1.0)
    # DFT4 over (r, r + 4, r + 8, r + 12); output k at 4 k + r, times w16^(k r)
    for r in ti.static(range(4)):
        a0, b0, a1, b1, a2, b2, a3, b3 = dft4(re[r], im[r], re[r + 4], im[r + 4], re[r + 8], im[r + 8], re[r + 12],
                                              im[r + 12], s)
        re[r] = a0
        im[r] = b0
        if ti.static(r == 0):
            re[r + 4] = a1
            im[r + 4] = b1
            re[r + 8] = a2
            im[r + 8] = b2
            re[r + 12] = a3
            im[r + 12] = b3
        else:
            c1 = ti.static(math.cos(math.pi / 8 * r))
            s1 = ti.static(math.sin(math.pi / 8 * r)) * s
            c2 = ti.static(math.cos(math.pi / 4 * r))
            s2 = ti.static(math.sin(math.pi / 4 * r)) * s
            c3 = ti.static(math.cos(math.pi * 3 / 8 * r))
            s3 = ti.static(math.sin(math.pi * 3 / 8 * r)) * s
            re[r + 4] = a1 * c1 - b1 * s1
            im[r + 4] = a1 * s1 + b1 * c1
            re[r + 8] = a2 * c2 - b2 * s2
            im[r + 8] = a2 * s2 + b2 * c2
            re[r + 12] = a3 * c3 - b3 * s3
            im[r + 12] = a3 * s3 + b3 * c3
    # DFT4 along r of each k: output k + 4 m
    out_re = ti.Vector([0.0] * 16)
    out_im = ti.Vector([0.0] * 16)
    for k in ti.static(range(4)):
        a0, b0, a1, b1, a2, b2, a3, b3 = dft4(re[4 * k], im[4 * k], re[4 * k + 1], im[4 * k + 1], re[4 * k + 2],
                                              im[4 * k + 2], re[4 * k + 3], im[4 * k + 3], s)
        out_re[k] = a0
        out_im[k] = b0
        out_re[k + 4] = a1
        out_im[k + 4] = b1
        out_re[k + 8] = a2
        out_im[k + 8] = b2
        out_re[k + 12] = a3
        out_im[k + 12] = b3
    return out_re, out_im


@ti.func
def twiddle16(re0, im0, tw: ti.template(), first, stride, inverse: ti.template()):
    """Multiply value r by tw[first + r * stride], conjugated for the inverse. w^(4 h + l) = w^(4 h) w^l: 6 loads
    instead of 15."""
    re = re0
    im = im0
    c = ti.static(-1.0 if inverse else 1.0)
    for h in ti.static(range(4)):
        hr = 1.0
        hi = 0.0
        if ti.static(h > 0):
            hr, hi = unpack(tw[first + 4 * h * stride])
            a, b = cmul(re[4 * h], im[4 * h], hr, c * hi)
            re[4 * h] = a
            im[4 * h] = b
    for low in ti.static(range(1, 4)):
        lr, li = unpack(tw[first + low * stride])
        for h in ti.static(range(4)):
            a, b = cmul(re[4 * h + low], im[4 * h + low], lr, c * li)
            if ti.static(h > 0):
                hr, hi = unpack(tw[first + 4 * h * stride])
                a, b = cmul(a, b, hr, c * hi)
            re[4 * h + low] = a
            im[4 * h + low] = b
    return re, im


@ti.func
def exchange(shared: ti.template(), re0, im0, put, put_step, get, get_step):
    """Trade values between the threads of a block: value r goes to put + r * put_step, and the new value r comes
    from get + r * get_step."""
    re = ti.Vector([0.0] * 16)
    im = ti.Vector([0.0] * 16)
    for r in ti.static(range(16)):
        shared[put + r * put_step] = re0[r]
    ti.simt.block.sync()
    for r in ti.static(range(16)):
        re[r] = shared[get + r * get_step]
    ti.simt.block.sync()
    for r in ti.static(range(16)):
        shared[put + r * put_step] = im0[r]
    ti.simt.block.sync()
    for r in ti.static(range(16)):
        im[r] = shared[get + r * get_step]
    ti.simt.block.sync()
    return re, im


@ti.func
def mid(t):
    """Position of thread t's value 0 when the middle base-16 digit is the free one."""
    return ((t >> 4) << 8) | (t & 15)


@ti.func
def fwd4096(re0, im0, t, tw: ti.template(), shared: ti.template()):
    """Forward transform of the values at t + 256 r; leaves the frequencies in thread order (thread_freq)."""
    re, im = dft16(re0, im0, False)
    re, im = twiddle16(re, im, tw, _STAGE1 + t, THREADS, False)
    re, im = exchange(shared, re, im, t, THREADS, mid(t), 16)
    re, im = dft16(re, im, False)
    re, im = twiddle16(re, im, tw, _STAGE2 + (t & 15), 16, False)
    re, im = exchange(shared, re, im, mid(t), 16, 16 * t, 1)
    re, im = dft16(re, im, False)
    return re, im


@ti.func
def inv4096(re0, im0, t, tw: ti.template(), shared: ti.template()):
    """Unnormalised inverse of fwd4096: thread order in, the values at t + 256 r out."""
    re, im = dft16(re0, im0, True)
    re, im = exchange(shared, re, im, 16 * t, 1, mid(t), 16)
    re, im = twiddle16(re, im, tw, _STAGE2 + (t & 15), 16, True)
    re, im = dft16(re, im, True)
    re, im = exchange(shared, re, im, mid(t), 16, t, THREADS)
    re, im = twiddle16(re, im, tw, _STAGE1 + t, THREADS, True)
    re, im = dft16(re, im, True)
    return re, im


@ti.kernel
def column_conv(rows: _nd(), kernel: _nd(), out: _nd(), tw: _nd(), cols: ti.i32):
    """
    Zero-pad, transform, multiply by the kernel, transform back (unnormalised) and crop every column.
    rows: (8192, cols) row spectra; out: (cols, 8192), i.e. transposed; both complex64 viewed as int64.
    kernel: (cols, 4, 4096) from thread_kernel(). tw: twiddles(). CUDA only (ti.simt.block).
    """
    ti.loop_config(block_dim=THREADS)
    for g in range(cols * THREADS):
        shared = ti.simt.block.SharedArray((POINTS,), ti.f32)
        sums = ti.simt.block.SharedArray((2 * POINTS,), ti.f32)     # of the first kept quarter: re, im, re, im, ...
        c = g >> _COLUMN_SHIFT
        t = g & (THREADS - 1)
        xr = ti.Vector([0.0] * 32)
        xi = ti.Vector([0.0] * 32)
        for r in ti.static(range(32)):
            a, b = unpack(rows[t + THREADS * r, c])
            xr[r] = a
            xi[r] = b
        for q in range(SPLIT):
            pr, pi = ipow(q)
            re = ti.Vector([0.0] * 16)
            im = ti.Vector([0.0] * 16)
            qr, qi = unpack(tw[q * THREADS + t])
            # Fold the two non-zero quarters into part q, twiddled by w_16384^(q (t + 256 r))
            for r in ti.static(range(16)):
                u, v = cmul(xr[r + 16], xi[r + 16], pr, pi)
                wr, wi = unpack(tw[_SPLIT_STEP + 16 * q + r])
                wr, wi = cmul(wr, wi, qr, qi)
                a, b = cmul(xr[r] + u, xi[r] + v, wr, wi)
                re[r] = a
                im[r] = b
            re, im = fwd4096(re, im, t, tw, shared)
            for r in ti.static(range(16)):
                k = kernel[c, q, t + THREADS * r]
                re[r] *= k
                im[r] *= k
            re, im = inv4096(re, im, t, tw, shared)
            # Undo the twiddle and add part q to both kept quarters
            for r in ti.static(range(16)):
                wr, wi = unpack(tw[_SPLIT_STEP + 16 * q + r])
                wr, wi = cmul(wr, wi, qr, qi)
                a, b = cmul(re[r], im[r], wr, -wi)
                u, v = cmul(a, b, pr, -pi)
                at = 2 * (t + THREADS * r)
                if q > 0:
                    a0 = sums[at]
                    b0 = sums[at + 1]
                    u0 = a0                                         # part 0 is the same in both quarters
                    v0 = b0
                    if q > 1:
                        u0, v0 = unpack(out[c, t + THREADS * (r + 16)])
                    a += a0
                    b += b0
                    u += u0
                    v += v0
                if q == SPLIT - 1:
                    out[c, t + THREADS * r] = pack(a, b)
                else:
                    sums[at] = a
                    sums[at + 1] = b
                if q > 0:
                    out[c, t + THREADS * (r + 16)] = pack(u, v)


@ti.func
def _w32(a, b, r: ti.template()):
    """(a + i b) w_32^r"""
    return cmul(a, b, ti.static(math.cos(math.pi / 16 * r)), ti.static(-math.sin(math.pi / 16 * r)))


@ti.kernel
def column_conv_4096(rows: _nd(), kernel: _nd(), out: _nd(), tw: _nd(), cols: ti.i32):
    """column_conv for 4096 rows, padded to 8192. rows: (4096, cols); out: (cols, 4096); kernel: (cols, 2, 4096)."""
    ti.loop_config(block_dim=THREADS)
    for g in range(cols * THREADS):
        shared = ti.simt.block.SharedArray((POINTS,), ti.f32)
        c = g >> _COLUMN_SHIFT
        t = g & (THREADS - 1)
        even_r = ti.Vector([0.0] * 16)
        even_i = ti.Vector([0.0] * 16)
        hr, hi = unpack(tw[_HALF_STEP + t])
        for q in range(2):
            re = ti.Vector([0.0] * 16)
            im = ti.Vector([0.0] * 16)
            for r in ti.static(range(16)):
                a, b = unpack(rows[t + THREADS * r, c])
                if q == 1:                                          # times w_8192^(t + 256 r)
                    wr, wi = _w32(hr, hi, r)
                    a, b = cmul(a, b, wr, wi)
                re[r] = a
                im[r] = b
            re, im = fwd4096(re, im, t, tw, shared)
            for r in ti.static(range(16)):
                k = kernel[c, q, t + THREADS * r]
                re[r] *= k
                im[r] *= k
            re, im = inv4096(re, im, t, tw, shared)
            if q == 0:
                even_r = re
                even_i = im
            else:
                for r in ti.static(range(16)):
                    wr, wi = _w32(hr, hi, r)
                    a, b = cmul(re[r], im[r], wr, -wi)
                    out[c, t + THREADS * r] = pack(even_r[r] + a, even_i[r] + b)


@ti.kernel
def inverse_rows(columns: _nd(), out: _nd(), tw: _nd(), rows: ti.i32):
    """
    The unnormalised real inverse transform of every row, cropped to its first 8192 values: torch.fft.irfft(columns.t(),
    n=16384, dim=1, norm="forward")[:, :8192]. columns: (8193, rows) complex64 viewed as int64, as column_conv leaves them.
    out: (rows, 8192) pairs of float32 viewed as int64, of which the first 4096 are written. tw: twiddles(). CUDA only.
    """
    ti.loop_config(block_dim=THREADS)
    for g in range(rows * THREADS):
        shared = ti.simt.block.SharedArray((POINTS,), ti.f32)
        half = ti.simt.block.SharedArray((2 * POINTS,), ti.f32)     # the spectrum at the k of one parity: re, im, ...
        row = g >> _COLUMN_SHIFT
        t = g & (THREADS - 1)
        low = (t >> 4) | ((t & 15) << 4)                            # thread_freq of the value 0
        even_r = ti.Vector([0.0] * 16)
        even_i = ti.Vector([0.0] * 16)
        for q in range(2):
            re = ti.Vector([0.0] * 16)
            im = ti.Vector([0.0] * 16)
            for r in ti.static(range(16)):
                m = low + THREADS * r                               # k = 2 m + q
                a, b = unpack(columns[2 * m + q, row])
                re[r] = a
                im[r] = b
                half[2 * m] = a
                half[2 * m + 1] = b
            ti.simt.block.sync()
            last_r, last_i = unpack(columns[ROWS, row])
            qr, qi = unpack(tw[_ROW_STEP + THREADS * q + t])
            for r in ti.static(range(16)):
                m = low + THREADS * r
                mirror = (POINTS - m - q) & (POINTS - 1)            # 8192 - k is 2 mirror + q, but for k = 0
                c = half[2 * mirror]
                d = half[2 * mirror + 1]
                if m + q == 0:
                    c = last_r
                    d = last_i
                wr, wi = _w32(qr, qi, r)
                u, v = cmul(re[r] - c, im[r] + d, wr, -wi)
                a = re[r] + c - v
                re[r] = a
                im[r] = im[r] - d + u
            ti.simt.block.sync()                                    # before `half` is written again
            re, im = inv4096(re, im, t, tw, shared)
            if q == 0:
                even_r = re
                even_i = im
            else:
                hr, hi = unpack(tw[_HALF_STEP + t])
                for r in ti.static(range(16)):
                    wr, wi = _w32(hr, hi, r)
                    u, v = cmul(re[r], im[r], wr, -wi)
                    out[row, t + THREADS * r] = pack(even_r[r] + u, even_i[r] + v)
