"""Object-aware copy-paste occlusions and low-resolution attribute examples."""

import torch
from torch.nn import functional as F


def isolate_objects(pixels, generator, probability=0.25):
    """Remove all neighboring RGB objects while keeping the labeled target."""
    chosen = torch.rand(len(pixels), device=pixels.device, generator=generator) < probability
    background = 0.20 * (torch.rand((len(pixels), 1, 1, 1), device=pixels.device, generator=generator) - 0.5)
    support = pixels[:, 3:4].clamp(0, 1)
    rgb = pixels[:, :3] * support + background * (1 - support)
    isolated = torch.cat((rgb, pixels[:, 3:4]), dim=1)
    return torch.where(chosen[:, None, None, None], isolated, pixels), chosen


def occlude_objects(pixels, occluders, generator, probability=0.55, eligible_mask=None):
    """Cover RGB with a real training object and retain only the target's mask."""
    count = len(pixels)
    eligible = torch.rand(count, device=pixels.device, generator=generator) < probability
    if eligible_mask is not None:
        eligible &= eligible_mask
    target = pixels[:, 3:4] > 0.5
    original_area = target.sum((1, 2, 3)).clamp_min(1)
    used = torch.zeros(count, dtype=torch.bool, device=pixels.device)
    retained = torch.ones(count, device=pixels.device)
    output = pixels.clone()
    for _ in range(3):
        scale = 0.50 + 0.65 * torch.rand((count, 2), device=pixels.device, generator=generator)
        shift = 1.6 * (torch.rand((count, 2), device=pixels.device, generator=generator) - 0.5)
        affine = torch.zeros((count, 2, 3), device=pixels.device)
        affine[:, 0, 0], affine[:, 1, 1] = scale[:, 0].reciprocal(), scale[:, 1].reciprocal()
        affine[:, :, 2] = shift / scale
        grid = F.affine_grid(affine, occluders.shape, align_corners=False)
        pasted = F.grid_sample(occluders, grid, align_corners=False, padding_mode="zeros")
        covering = pasted[:, 3:4] > 0.5
        visible = target & ~covering
        fraction = visible.sum((1, 2, 3)) / original_area
        accept = eligible & ~used & (fraction >= 0.35) & (fraction <= 0.88)
        accept &= (target & covering).sum((1, 2, 3)) >= 8
        alpha = covering & accept[:, None, None, None]
        output[:, :3] = torch.where(alpha, pasted[:, :3], output[:, :3])
        output[:, 3:4] = torch.where(alpha, 0., output[:, 3:4])
        retained = torch.where(accept, fraction, retained)
        used |= accept
    return output, retained, used


def degrade_resolution(pixels, generator, probability=0.35):
    """Teach shape recognition when the original object spans very few pixels."""
    count, _, height, width = pixels.shape
    active = torch.rand(count, device=pixels.device, generator=generator) < probability
    choices = torch.randint(0, 4, (count,), device=pixels.device, generator=generator)
    result = pixels.clone()
    used = torch.zeros(count, dtype=torch.bool, device=pixels.device)
    for index, side in enumerate((8, 12, 16, 24)):
        small_rgb = F.interpolate(pixels[:, :3], size=(side, side), mode="bilinear", align_corners=False)
        rgb = F.interpolate(small_rgb, size=(height, width), mode="bilinear", align_corners=False)
        small_mask = F.interpolate(pixels[:, 3:4], size=(side, side), mode="nearest")
        mask = F.interpolate(small_mask, size=(height, width), mode="nearest")
        chosen = (active & (choices == index))[:, None, None, None]
        valid = mask.sum((1, 2, 3)) >= 12
        chosen &= valid[:, None, None, None]
        result = torch.where(chosen, torch.cat((rgb, mask), dim=1), result)
        used |= chosen[:, 0, 0, 0]
    return result, used
