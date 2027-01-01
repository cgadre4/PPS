"""
The program that draws the window, and how the image that it reads is laid out (render/ggui_window.py brings both to GGUI).

GGUI gives a shader one image. Ours holds the picture and the whole user interface: the shader reads it as a row of texels,
counted along y first, and puts together what the screen shows.

    picture     as colours, or as two 16-bit or three 10-bit numbers per texel (colormap.Indexed) followed by their colours
    glass       the picture again, small and blurred, for what lies under the cards. Not always there
    interface   render/ui_tiles.py: maps of tiles, and the tiles
    header      SIZE numbers, backwards from the last texel but one: number k is texel N - 2 - k. The names are below. All
                are in the last row along x, which therefore has to be longer (MIN_HALF)
    the end     texel N - 1 is 0, transparent, which no other image has: so the shader knows ours from an ordinary one

The first two come from the GPU, the others from the CPU. render/compose.py does the same with torch.
"""
import contextlib
import math
from collections.abc import Iterator

from particle_mesh.render import spirv
from particle_mesh.render.ring import ARROW, PIECE, TURNED, RingNumbers
from particle_mesh.render.spirv import Code, Value

TILE = 8                                # pixels
GLASS = 16                              # screen pixels per texel of the glass picture
FROSTED = 0.8                           # a card is glass where it is more opaque than this; its shadow and its edge are not
LAYERS = "toasts", "menu", "tooltip", "overlay"         # above the cards, from the lowest up
# Laid out like layers, but mixed with the cards: a part of them as it was before the last change, and the cards that stand in
# the place of all others while those are hidden. These are not glass
BEFORE, BARE = "before", "bare"

# The header
ROWS = 0                                # of the picture, in texels along x
NUMBERS = 1                             # how many of them each texel of the picture has, 2 or 3. 0: it is one of colours
MAP = 2                                 # first texel of the map of the cards. 0: there are none
WIDTH, HEIGHT = 3, 4                    # of the screen in pixels
GLASS_AT = 5                            # first texel of the glass picture. 0: the cards are flat
ATLAS = 6                               # first texel of the tiles
RING_COLOR = 7                          # packed. 0: no ring. See also RING
DIM = 8                                 # how dark everything under the layers is, 0 to 255
CARDS_OPACITY = 9                       # of all cards together, 0 to 255
OLD = 10                                # of BEFORE, as for a layer. Its opacity is how much of it is still seen
INSTEAD = OLD + 6                       # of BARE. Its opacity is that in what the other cards leave
LAYER_MAP, LAYER_X, LAYER_Y, LAYER_ACROSS, LAYER_DOWN, LAYER_OPACITY = range(6)
# first texel of its map or 0, place and size in tiles (y down), opacity 0 to 255
LAYER_FIELDS = 6
LAYER = INSTEAD + LAYER_FIELDS          # of the first layer; the others follow
ABOVE = LAYER + LAYER_FIELDS * len(LAYERS)              # 1: there is something to draw over the cards, a layer or the dim
CELLS_UP = ABOVE + 1                    # the height of a picture of numbers in pixels: its last texels may be partly empty
RING = CELLS_UP + 1                     # the first of ring.RingNumbers
SIZE = RING + len(RingNumbers._fields)
MIN_HALF = SIZE + 1

RING_WIDTH, HALO_WIDTH, HALO = 3.5, 7.0, 0.5            # screen pixels of the line and of the shade around it; how dark that is
NO_ANGLE = 1 / 64                       # pixels: the very middle has no angle, so it is this far beside the middle


def color_rows(half: int, count: int) -> int:
    """How many rows of an image that is `half` texels high so many colours take."""
    return -(-count // half)


def bare_share(cards: float, bare: float) -> float:
    """How much the bare cards cover of what the others leave, if they are so visible. Where one comes as the other goes, a
    frame is then a mixture of the two pictures."""
    return min(bare / (1.0 - cards), 1.0) if cards < 1.0 else 0.0


def glass_size(width: int, height: int) -> tuple[int, int]:
    """Of the glass picture for a screen of this size, in texels."""
    return -(-width // GLASS), -(-height // GLASS)


def program() -> bytes:
    """
    The fragment shader as SPIR-V 1.0. In GLSL it would be:

        layout(binding = 0) uniform sampler2D image;        // (y, x), because Taichi's images are [x, y]
        layout(binding = 1) uniform UBO { vec2 lower, upper; float x_factor, y_factor; int is_transposed; } ubo;
        layout(location = 0) in vec2 uv;                    // y up
        layout(location = 0) out vec4 color;

        ivec2 size = textureSize(image, 0);
        vec4 at(int i) { return texelFetch(image, ivec2(i % size.x, i / size.x), 0); }
        int H(int k) { return int(packUnorm4x8(texelFetch(image, ivec2(size.x - 2 - k, size.y - 1), 0))); }

        void main() {
            if (at(size.x * size.y - 1).a > 0.5) {          // an ordinary picture: as Taichi's own shader draws it
                color = textureLod(image, clamp(uv * vec2(ubo.x_factor, ubo.y_factor), ubo.lower, ubo.upper).yx, 0.0);
                return;
            }
            vec4 c = H(NUMBERS) != 0 ? looked up : textureLod(image, its place, clamped to the rows of the picture, 0.0);
            if (H(RING_COLOR) != 0) c = the line of the ring, its mark and its arrow over its halo over c;      // _to_ring
            vec4 full = on(tile(H(MAP), (screen.x + 7) >> 3, pixel), c);                    // if there are cards to be seen
            if (there is an old part, and the pixel is inside of it)
                full = mix(full, on(tile(its map, its width, pixel - its corner), c), how much of it is still seen);
            if (there are bare cards, and the pixel is inside of them)
                c = their colour, as much of it as is seen, over c;
            c = mix(c, full, opacity of the cards);
            if (H(ABOVE) != 0) {
                c = vec4(0, 0, 0, dim) + (1 - dim) * c;
                for each layer that is there, where the pixel is inside of it:
                    vec4 u = opacity * tile(its map, its width, pixel - its corner);
                    c = u + (1 - u.a) * c;
            }
            color = c;
        }

        vec4 on(vec4 u, vec4 c) {                           // a card over the picture
            if (H(GLASS_AT) != 0 && u.a > FROSTED) c = the glass picture;
            return u + (1 - u.a) * c;                       // all of the interface is premultiplied
        }

        vec4 tile(int map, int across, ivec2 p) {           // p: pixels, y down
            vec4 entry = at(map + (p.y >> 3) * across + (p.x >> 3));
            uint e = packUnorm4x8(entry);                   // 0: nothing there; from 1 << 24: the colour of the whole tile
            return e - 1u < (1u << 24) - 1u ? at(H(ATLAS) + (int(e) - 1) * 64 + (p.y & 7) * 8 + (p.x & 7)) : entry;
        }
    """
    code = Code()
    _declare(code)
    op, join, call = code.op, code.join, code.call
    op("Function", "void", "main", 0, "function")
    op("Label", "start")
    vectors = "shown", "piece", "cards", "behind"
    for name in vectors:
        op("Variable", "local vec4", name, 7)
    op("Variable", "local float", "away", 7)
    shown, piece, full, behind = (spirv.Variable(code, name, "vec4") for name in vectors)
    away = spirv.Variable(code, "away", "float")
    uv = code.value("Load", "vec2", "uv")
    sampler = code.value("Load", "sampler2D", "image")
    texels = code.value("Image", "texture", sampler)
    size = code.value("ImageQuerySizeLod", "ivec2", texels, code.const("int", 0))
    half, length = size[0], size[1]

    def fetch(y: Value, x: Value) -> Value:
        return code.value("ImageFetch", "vec4", texels, join("ivec2", y, x), 2, code.const("int", 0))

    def at(i: Value) -> Value:
        return fetch(i % half, i / half)

    def sample(place: Value) -> Value:
        return code.value("ImageSampleExplicitLod", "vec4", sampler, place, 2, code.const("float", 0.0))

    def packed(color: Value) -> Value:
        return call("packUnorm4x8", "uint", color)

    def last(k: int) -> Value:
        return fetch(half - (k + 2), length - 1)

    def header(k: int) -> Value:
        return packed(last(k)).bits("int")

    def over(color: Value, back: Value) -> Value:
        return color + back * (1.0 - color[3])

    def black(amount: Value) -> Value:
        return join("vec4", 0.0, 0.0, 0.0, amount)

    def tile(where: Value, across: Value, x: Value, y: Value, atlas: Value) -> None:
        """Puts the pixel (x, y) of a map into `piece`."""
        entry = at(where + (y >> 3) * across + (x >> 3))
        number = packed(entry)
        piece.set(entry)
        with code.when((number - 1).within((1 << 24) - 1)):
            slot = (number.bits("int") - 1) * (TILE * TILE)
            piece.set(at(atlas + slot + (y & TILE - 1) * TILE + (x & TILE - 1)))

    ordinary = last(-1)[3] > 0.5
    with code.when(ordinary):
        limits = [code.value("Load", kind, code.value("AccessChain", f"uniform {kind}", "ubo", code.const("int", member)))
                  for member, kind in enumerate(("vec2", "vec2", "float", "float"))]
        place = call("clamp", "vec2", uv * join("vec2", *limits[2:]), *limits[:2])
        op("Store", "color", sample(code.value("VectorShuffle", "vec2", place, place, 1, 0)))

    with code.when(ordinary, otherwise=True):
        rows, each = header(ROWS), header(NUMBERS)
        numbers = each.is_set()
        with code.when(numbers):
            cell = (uv * join("ivec2", rows, header(CELLS_UP)).to_float()).to_int()
            x, y, bits = cell[0], cell[1], 28 - each * 6                    # 16 or 10
            number = (packed(fetch(y / each, x)) >> (y % each) * bits).bits("int") & (code.const("int", 1) << bits) - 1
            shown.set(at(rows * half + number))
        with code.when(numbers, otherwise=True):
            def along(part: Value, cells: Value, all_: Value) -> Value:
                """No further out than the middle of the outermost texels, beyond which are others."""
                cells = cells.to_float()
                return call("clamp", "float", part * cells, 0.5, cells - 0.5) / all_.to_float()
            shown.set(sample(join("vec2", along(uv[1], half, half), along(uv[0], rows, length))))

        width, height = header(WIDTH), header(HEIGHT)
        pixel = uv * join("ivec2", width, height).to_float()
        color = last(RING_COLOR)
        with code.when(packed(color).is_set()):
            _to_ring(code, away, pixel, RingNumbers(*(header(RING + k) for k in range(len(RingNumbers._fields)))))
            line, halo = (call("clamp", "float", wide / 2 - away.get(), 0.0, 1.0)
                          for wide in (RING_WIDTH, HALO_WIDTH))
            shown.set(over(color * line, over(black(halo * HALO), shown.get())))

        pixel = pixel.to_int()
        x, y = pixel[0], height - 1 - pixel[1]                  # the interface counts from above
        atlas, cards = header(ATLAS), header(MAP)

        @contextlib.contextmanager
        def inside(fields: int) -> Iterator[Value]:
            """If this layer is there and the pixel is inside of it: puts its pixel into `piece`. Gives its opacity."""
            where = header(fields + LAYER_MAP)
            with code.when(where.is_set()):
                left, top, across, down = (header(fields + k) for k in (LAYER_X, LAYER_Y, LAYER_ACROSS, LAYER_DOWN))
                inner_x, inner_y = x - left * TILE, y - top * TILE
                with code.when((inner_x >> 3).within(across) & (inner_y >> 3).within(down)):
                    tile(where, across, inner_x, inner_y, atlas)
                    yield header(fields + LAYER_OPACITY).to_float() / 255.0

        def on_the_picture() -> Value:
            """The card in `piece` over what is shown, or over the glass."""
            card, glass = piece.get(), header(GLASS_AT)
            behind.set(shown.get())
            with code.when(glass.is_set() & (card[3] > FROSTED)):
                behind.set(_glass(code, uv, width, height, lambda i: at(glass + i)))
            return over(card, behind.get())

        def mix(one: Value, other: Value, part: Value) -> Value:
            return one * (1.0 - part) + other * part

        with code.when(cards.is_set()):
            tile(cards, (width + TILE - 1) >> 3, x, y, atlas)
            full.set(on_the_picture())
            with inside(OLD) as part:
                full.set(mix(full.get(), on_the_picture(), part))
        with inside(INSTEAD) as opacity:
            shown.set(over(piece.get() * opacity, shown.get()))
        with code.when(cards.is_set()):
            shown.set(mix(shown.get(), full.get(), header(CARDS_OPACITY).to_float() / 255.0))

        with code.when(header(ABOVE).is_set()):
            shown.set(over(black(header(DIM).to_float() / 255.0), shown.get()))
            for layer in range(LAYER, ABOVE, LAYER_FIELDS):
                with inside(layer) as opacity:
                    shown.set(over(piece.get() * opacity, shown.get()))
        op("Store", "color", shown.get())

    op("Return")
    op("FunctionEnd")
    return code.module()


def _to_ring(code, away, pixel, ring):
    """Puts how far the pixel is from the line of the ring into the variable `away`. ring: RingNumbers of Values."""
    call, join = code.call, code.join

    def fine(number):
        return number.to_float() / 16.0

    def to_piece(x, y, x0, y0, x1, y1):
        """How far (x, y) is from the straight line between two points."""
        x, y, across, up = x - x0, y - y0, x1 - x0, y1 - y0
        part = call("clamp", "float", (x * across + y * up) / (across * across + up * up), 0.0, 1.0)
        return call("length", "float", join("vec2", x - across * part, y - up * part))
    def points(names):
        return [fine(getattr(ring, name)) for name in names]
    from_middle = pixel - join("vec2", fine(ring.x), fine(ring.y))
    radius, length = fine(ring.radius), call("length", "float", from_middle)
    away.set(call("abs", "float", length - radius))
    with code.when(ring.height.is_set()):
        dx, dy = from_middle[0], from_middle[1]
        right, up = (number.to_float() / float(TURNED) for number in (ring.turn_x, ring.turn_y))
        apart = call("abs", "vec2", join("vec2", dx * right + dy * up, dy * right - dx * up))
        away.set(call("abs", "float", call("max", "float", apart[0] - radius, apart[1] - fine(ring.height))))
    with code.when(ring.hole.is_set()):
        away.set(call("least", "float", away.get(), call("abs", "float", length - fine(ring.hole))))
    with code.when(ring.copies.is_set()):
        # The copy that is nearest is where the first one would be, after a turn by whole steps
        step = code.const("float", 2.0 * math.pi) / ring.copies.to_float()
        angle = call("atan2", "float", from_middle[1], from_middle[0] + NO_ANGLE)
        angle = angle - call("roundEven", "float", angle / step) * step
        out, on = length * call("cos", "float", angle) - radius, length * call("sin", "float", angle)
        out = out + (call("abs", "float", out) - out) * ring.both.to_float()
        away.set(call("least", "float", away.get(), to_piece(out, on, *points(PIECE))))
    with code.when(ring.arrow.is_set()):
        middle, (*tip, left_x, left_y, right_x, right_y) = code.const("float", 0.0), points(ARROW)
        for start in (middle, middle), (left_x, left_y), (right_x, right_y):
            away.set(call("least", "float", away.get(), to_piece(from_middle[0], from_middle[1], *start, *tip)))


def _glass(code, uv, width, height, at):
    """The glass picture at uv, between its four nearest texels. It is (width + 15 >> 4) x (height + 15 >> 4), y up like the
    picture and along y first."""
    def axis(part, screen):
        """(the texel before, the one after, how far between them)"""
        last = (screen + (GLASS - 1) >> 4) - 1
        place = part * screen.to_float() / float(GLASS) - 0.5
        place = code.call("clamp", "float", place, 0.0, last.to_float())
        low = place.to_int()
        return low, code.call("min", "int", low + 1, last), place - low.to_float()
    (x0, x1, right), (y0, y1, up) = axis(uv[0], width), axis(uv[1], height)
    rows = height + (GLASS - 1) >> 4

    def between(one, two, part):
        return one * (1.0 - part) + two * part
    return between(*(between(at(x * rows + y0), at(x * rows + y1), up) for x in (x0, x1)), right)


def _declare(code):
    """Everything before the function: the types, and the inputs and outputs that Taichi's own shader has."""
    op = code.op
    op("Capability", 1)                                     # Shader
    op("Capability", 50)                                    # ImageQuery
    op("ExtInstImport", "glsl", spirv.text("GLSL.std.450"))
    op("MemoryModel", 0, 1)
    op("EntryPoint", 4, "main", spirv.text("main"), "uv", "color")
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
                                   ("uniform sampler2D", 0, "sampler2D"), ("local vec4", 7, "vec4"),
                                   ("local float", 7, "float")):
        op("TypePointer", pointer, storage, kind)
    for name, pointer, storage in (("uv", "in vec2", 1), ("color", "out vec4", 3), ("ubo", "uniform UBO", 2),
                                   ("image", "uniform sampler2D", 0)):
        op("Variable", pointer, name, storage)
