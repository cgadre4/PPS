"""
The picture as it is seen through the frosted glass of the cards: blurred, and so small that it costs little to make and to
hand over (window_shader puts it under the cards).
"""
from collections.abc import Hashable

import torch
import torch.nn.functional as F

from particle_mesh.geometry import ViewSpec
from particle_mesh.render import window_shader as W
from particle_mesh.render.colormap import Indexed, pack, to_linear, to_srgb
from particle_mesh.view_state import ViewWindow

STEP = 4                # screen pixels between those that are looked at, both ways
# Twice the mean of so many texels both ways, which is close to a Gaussian with a standard deviation of 2 of them, 32 pixels
BLUR = 5
EVERY, EVERY_MOVING = 4, 2      # frames from one to the next, while the view stands still and while it moves


class Glass:
    def __init__(self, view: ViewSpec):
        self.view = view
        self._places = None             # the cells that are looked at, along x and y
        self._picture = None
        self._of: tuple[ViewWindow, Hashable] | None = None         # what the picture was made of
        self._age = 0

    def picture(self, image: Indexed | torch.Tensor, window: ViewWindow | None, look: Hashable = None,
                seen: bool = True) -> torch.Tensor:
        """
        W.glass_size texels, packed RGBA8, [x, y] like the image. Most calls return the one from before. window: where the
        camera is. look: whatever makes all of the image another one when it changes: the scene, the colours, the exposure.
        seen: False: no card shows it just now, so any will do.
        """
        self._age += 1
        if not seen and self._picture is not None:
            return self._picture
        if self._of is None or self._of[1] != look or self._age >= (EVERY if self._of[0] == window else EVERY_MOVING):
            self._picture, self._of, self._age = self._blurred(image), (window, look), 0
        return self._picture

    def _blurred(self, image):
        across = W.GLASS // STEP                    # of the pixels that are looked at, in each texel
        if self._places is None:
            device = (image.index if isinstance(image, Indexed) else image).device
            places = [(torch.arange(across * texels, device=device) * STEP + STEP // 2).clamp_(max=pixels - 1)
                      for texels, pixels in zip(W.glass_size(self.view.screen_w, self.view.screen_h),
                                                (self.view.screen_w, self.view.screen_h), strict=True)]
            cells = [place.div_(self.view.cell, rounding_mode="floor").clamp_(max=count - 1)
                     for place, count in zip(places, (self.view.width, self.view.height), strict=True)]
            self._places = cells[0][:, None], cells[1]
        if isinstance(image, Indexed):
            number = image.index[self._places].long()
            # The numbers of marks have no colours in that table. There are few of them: a line, which would hardly show
            packed = image.colors[number.where(number < len(image.colors), 0)]
        else:
            packed = image[self._places]
        # Light adds up in linear light: a few bright points among many dark ones stay as bright as they are from afar
        light = to_linear(packed.view(torch.uint8).view(*packed.shape, 4)[..., :3].permute(2, 0, 1) / 255.0)
        light = F.avg_pool2d(light[None], across)
        for _ in range(2):
            light = F.avg_pool2d(light, BLUR, stride=1, padding=BLUR // 2, count_include_pad=False)
        return pack(to_srgb(light[0].permute(1, 2, 0)) * 255.0)
