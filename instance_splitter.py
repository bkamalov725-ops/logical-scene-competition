"""Small from-scratch CNN for instance boundaries, centers and component counts."""

from collections import Counter
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from instance_data import OverlapComposer


def _block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.GELU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.GELU(),
    )


class BoundaryCNN(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        sobel = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        self.register_buffer("sobel", torch.stack((sobel, sobel.T)).unsqueeze(1))
        self.first = _block(6, width)
        self.second = _block(width, width * 2)
        self.bottom = _block(width * 2, width * 4)
        self.up_second = _block(width * 6, width * 2)
        self.up_first = _block(width * 3, width)
        self.maps = nn.Conv2d(width, 2, 1)
        self.count = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                   nn.Linear(width * 4, width * 2), nn.GELU(), nn.Linear(width * 2, 4))

    def forward(self, pixels):
        edges = F.conv2d(pixels[:, :3].mean(1, keepdim=True), self.sobel, padding=1).clamp(-1, 1)
        first = self.first(torch.cat((pixels, edges), dim=1))
        second = self.second(F.avg_pool2d(first, 2))
        bottom = self.bottom(F.avg_pool2d(second, 2))
        up = F.interpolate(bottom, size=second.shape[-2:], mode="bilinear", align_corners=False)
        up = self.up_second(torch.cat((up, second), dim=1))
        up = F.interpolate(up, size=first.shape[-2:], mode="bilinear", align_corners=False)
        up = self.up_first(torch.cat((up, first), dim=1))
        return self.maps(up), self.count(bottom)


def _pixels(images, device):
    pixels = images.to(device=device, dtype=torch.float32) / 255
    return torch.cat((pixels[:, :3] * 2 - 1, pixels[:, 3:]), dim=1)


def _loss(outputs, target, counts):
    maps, count = outputs
    positive = torch.as_tensor(6., device=maps.device)
    boundary = F.binary_cross_entropy_with_logits(maps[:, 0], target[:, 0], pos_weight=positive)
    probability = maps[:, 0].sigmoid()
    dice = 1 - (2 * (probability * target[:, 0]).sum((1, 2)) + 1) / (
        probability.sum((1, 2)) + target[:, 0].sum((1, 2)) + 1
    )
    heat = ((maps[:, 1].sigmoid() - target[:, 1]).square() * (1 + 20 * target[:, 1])).mean()
    return boundary + 0.35 * dice.mean() + 8 * heat + 1.5 * F.cross_entropy(count, counts)


def split_mask(mask, boundary, heat, probabilities, threshold=0.65):
    """Use learned count and centers to seed boundary-aware visible-mask partitioning."""
    number = int(np.argmax(probabilities)) + 1
    if number == 1 or probabilities[number - 1] < threshold or mask.sum() < number * 18:
        return [mask]
    smooth = ndi.gaussian_filter(heat, 0.65)
    peaks = mask & (smooth == ndi.maximum_filter(smooth, size=3))
    peaks &= smooth >= max(0.15, float(smooth[mask].max()) * 0.30)
    centers = np.argwhere(peaks)
    if not len(centers):
        return [mask]
    centers = centers[np.argsort(-smooth[tuple(centers.T)], kind="stable")]
    selected = []
    minimum_separation = max(3., np.sqrt(mask.sum() / number) * 0.30)
    for center in centers:
        if all(np.linalg.norm(center - other) >= minimum_separation for other in selected):
            selected.append(center)
        if len(selected) == number:
            break
    if len(selected) < number:
        return [mask]
    gradient = np.rint(np.clip(180 * boundary + 65 * (1 - heat), 0, 250)).astype(np.uint8)
    gradient[~mask] = 255
    markers = np.where(mask, 0, -1).astype(np.int32)
    for index, (y, x) in enumerate(selected, 1):
        markers[y, x] = index
    labels = ndi.watershed_ift(gradient, markers, structure=np.ones((3, 3), dtype=bool))
    # Background markers can claim pixels directly on a contact edge. Keep the
    # original foreground fixed and attach these pixels to the nearest basin.
    assigned = mask & (labels > 0)
    missing = mask & ~assigned
    if missing.any() and assigned.any():
        nearest = ndi.distance_transform_edt(~assigned, return_distances=False, return_indices=True)
        labels[missing] = labels[tuple(nearest[:, missing])]
    regions = [(labels == index) & mask for index in range(1, number + 1)]
    if (any(region.sum() < max(12, 0.08 * mask.sum()) for region in regions)
            or not np.array_equal(np.logical_or.reduce(regions), mask)):
        return [mask]
    return regions


class InstanceSplitter:
    def __init__(self, seed=42, device="cpu", side=80, width=16, epochs=20,
                 samples=6144, batch_size=128, threshold=0.65):
        if (side < 32 or side % 4 or width < 4 or width % 4 or epochs < 1
                or samples < 32 or batch_size < 1 or not 0.5 <= threshold <= 0.99):
            raise ValueError("Invalid instance splitter dimensions, training budget or threshold")
        self.seed = seed
        self.device = torch.device(device)
        self.side, self.width, self.epochs = side, width, epochs
        self.samples, self.batch_size, self.threshold = samples, batch_size, threshold
        self.model = None
        self.report = {}

    def fit(self, donors, background, workers=4):
        started = perf_counter()
        groups = sorted({donor.scene for donor in donors})
        rng = np.random.default_rng(self.seed)
        holdout = {groups[index] for index in rng.permutation(len(groups))[:max(1, round(len(groups) * 0.20))]}
        fitting = [donor for donor in donors if donor.scene not in holdout]
        validation = [donor for donor in donors if donor.scene in holdout]
        train_arrays = OverlapComposer(fitting, background, self.side).dataset(self.samples, self.seed + 1103, workers)
        valid_count = max(32, min(512, self.samples // 8))
        valid_arrays = OverlapComposer(validation, background, self.side).dataset(valid_count, self.seed + 7103, workers)
        train_images, train_targets, train_counts = [torch.from_numpy(value) for value in train_arrays[:3]]
        valid_images, valid_targets, valid_counts = [torch.from_numpy(value) for value in valid_arrays[:3]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model = BoundaryCNN(self.width)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        model.to(self.device)
        torch.manual_seed(self.seed + 8201)
        amp = self.device.type == "cuda"
        if amp:
            torch.cuda.manual_seed_all(self.seed)
            if torch.cuda.device_count() > 1:
                primary = self.device.index or 0
                devices = [primary] + [value for value in range(torch.cuda.device_count()) if value != primary]
                model = nn.DataParallel(model, device_ids=devices[:2])
        self.model = model
        generation_seconds = perf_counter() - started
        self.report = {
            "pseudo_objects": len(donors), "count_anchored_objects": sum(donor.count_anchored for donor in donors),
            "training_source_scenes": len(groups) - len(holdout), "synthetic_validation_source_scenes": len(holdout),
            "source_scenes_disjoint": not ({item.scene for item in fitting} & {item.scene for item in validation}),
            "donor_color_counts": dict(Counter(str(donor.color) for donor in donors)),
            "training": train_arrays[3], "synthetic_validation": valid_arrays[3],
            "generation_seconds": round(generation_seconds, 2), "device": str(self.device),
            "parameters": parameters, "epochs": [],
        }
        print(f"Instance CNN: device={self.device}, GPUs={min(2, torch.cuda.device_count()) if amp else 0}, "
              f"parameters={parameters}, donors={len(donors)}, train/validation source scenes="
              f"{len(groups)-len(holdout)}/{len(holdout)}, synthetic samples={self.samples}/{valid_count}, "
              f"same-color multiple={train_arrays[3]['same_color_multiple']}, generation={generation_seconds:.1f}s", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + 9419)
        best_loss, best_state = float("inf"), None
        old_threads = torch.get_num_threads()
        try:
            if not amp:
                torch.set_num_threads(min(4, old_threads))
            for epoch in range(self.epochs):
                model.train()
                losses = []
                order = rng.permutation(len(train_images))
                for start in range(0, len(order), self.batch_size):
                    indices = torch.from_numpy(order[start:start + self.batch_size])
                    pixels = _pixels(train_images[indices], self.device)
                    targets = train_targets[indices].to(device=self.device, dtype=torch.float32) / 255
                    counts = train_counts[indices].to(self.device)
                    flipped = torch.rand((len(indices), 1, 1, 1), device=self.device, generator=generator) < 0.5
                    pixels = torch.where(flipped, pixels.flip(-1), pixels)
                    targets = torch.where(flipped, targets.flip(-1), targets)
                    gain = 0.96 + 0.08 * torch.rand((len(indices), 1, 1, 1), device=self.device, generator=generator)
                    pixels[:, :3] = (pixels[:, :3] * gain).clamp(-1, 1)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(self.device.type, enabled=amp):
                        loss = _loss(model(pixels), targets, counts)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    scaler.step(optimizer)
                    scaler.update()
                    losses.append(float(loss.detach()))
                schedule.step()
                model.eval()
                validation_loss, correct, total = 0., 0, 0
                with torch.inference_mode():
                    for start in range(0, len(valid_images), self.batch_size):
                        stop = start + self.batch_size
                        pixels = _pixels(valid_images[start:stop], self.device)
                        targets = valid_targets[start:stop].to(device=self.device, dtype=torch.float32) / 255
                        counts = valid_counts[start:stop].to(self.device)
                        with torch.amp.autocast(self.device.type, enabled=amp):
                            outputs = model(pixels)
                            loss = _loss(outputs, targets, counts)
                        validation_loss += float(loss) * len(counts)
                        correct += int((outputs[1].argmax(1) == counts).sum())
                        total += len(counts)
                validation_loss /= total
                record = dict(epoch=epoch + 1, training_loss=float(np.mean(losses)),
                              validation_loss=validation_loss, synthetic_count_accuracy=correct / total)
                self.report["epochs"].append(record)
                if validation_loss < best_loss:
                    best_loss = validation_loss
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    self.report["best_epoch"] = epoch + 1
                print(f"Instance epoch {epoch+1}/{self.epochs} loss={np.mean(losses):.4f}, "
                      f"synthetic val loss={validation_loss:.4f}, count accuracy={correct/total:.4f}, "
                      f"elapsed={perf_counter()-started:.1f}s", flush=True)
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
        model.load_state_dict(best_state)
        model.eval()
        self.report["total_seconds"] = round(perf_counter() - started, 2)
        return self

    @torch.inference_mode()
    def predict(self, images):
        if self.model is None:
            raise RuntimeError("Fit the instance splitter before prediction")
        old_threads = torch.get_num_threads()
        try:
            if self.device.type == "cpu":
                torch.set_num_threads(min(4, old_threads))
            maps, counts = self.model(_pixels(torch.from_numpy(np.stack(images)), self.device))
            return maps.sigmoid().cpu().numpy(), counts.softmax(-1).cpu().numpy()
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
