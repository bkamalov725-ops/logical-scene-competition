"""Learn object attributes from image crops and caption-derived weak labels."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision import SceneVision


CLASSES = {"shape": ("cube", "sphere", "cylinder"),
           "size": ("small", "large"), "material": ("rubber", "metal")}
GEOMETRY_DIM = 8


def _geometry(proposal):
    obj = proposal.detection
    return [
        obj.x, obj.y, obj.depth, obj.width, obj.height,
        np.log(obj.width * obj.height + 0.001),
        np.log((obj.width + 0.01) / (obj.height + 0.01)), obj.confidence,
    ]


class PatchCNN(nn.Module):
    def __init__(self, width, center, scale, geometry_channels=False):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.geometry_channels = geometry_channels
        sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8
        self.register_buffer("sobel", torch.stack((sobel, sobel.T)).unsqueeze(1))
        self.encoder = nn.Sequential(
            nn.Conv2d(7 if geometry_channels else 4, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(4, width), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1), nn.GroupNorm(4, width * 2), nn.GELU(),
            nn.Conv2d(width * 2, width * 2, 3, padding=1), nn.GroupNorm(4, width * 2), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.GroupNorm(4, width * 4), nn.GELU(),
            nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.GroupNorm(4, width * 4), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 16 + GEOMETRY_DIM, 96), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(96, sum(map(len, CLASSES.values()))),
        )

    def forward(self, pixels, geometry):
        if self.geometry_channels:
            gray = pixels[:, :3].mean(dim=1, keepdim=True)
            edges = F.conv2d(gray, self.sobel, padding=1).clamp(-1, 1)
            support = (pixels[:, 3:4] > 0.5).to(pixels.dtype)
            distance = torch.zeros_like(support)
            for _ in range(8):
                support = 1 - F.max_pool2d(F.pad(1 - support, (1, 1, 1, 1), value=1), 3, stride=1)
                distance = distance + support / 8
            pixels = torch.cat((pixels, edges, distance), dim=1)
        normalized = ((geometry - self.center) / self.scale).clamp(-5, 5)
        return self.head(torch.cat((self.encoder(pixels), normalized), dim=1))


def _pixels(images, device):
    pixels = images.to(device=device, dtype=torch.float32) / 255
    return torch.cat((pixels[:, :3] * 2 - 1, pixels[:, 3:]), dim=1)


def _augment(pixels, generator, contact=None, erase=True):
    count, _, height, width = pixels.shape
    device = pixels.device
    # Random object crops preserve the original geometry supplied to the size head.
    minimum = torch.full((count, 1), 0.70, device=device)
    if contact is not None:
        minimum = torch.where(contact[:, None], 0.88, minimum)
    scales = minimum + (1 - minimum) * torch.rand((count, 2), device=device, generator=generator)
    shifts = (1 - scales) * (2 * torch.rand((count, 2), device=device, generator=generator) - 1)
    affine = torch.zeros((count, 2, 3), device=device)
    affine[:, 0, 0], affine[:, 1, 1] = scales[:, 0], scales[:, 1]
    affine[:, :, 2] = shifts
    grid = F.affine_grid(affine, pixels.shape, align_corners=False)
    pixels = F.grid_sample(pixels, grid, align_corners=False, padding_mode="border")
    mirrored = torch.rand((count, 1, 1, 1), device=device, generator=generator) < 0.5
    pixels = torch.where(mirrored, pixels.flip(-1), pixels)
    gain = 0.95 + 0.10 * torch.rand((count, 1, 1, 1), device=device, generator=generator)
    shift = 0.06 * (torch.rand((count, 1, 1, 1), device=device, generator=generator) - 0.5)
    rgb = (pixels[:, :3] * gain + shift).clamp(-1, 1)
    if not erase:
        return torch.cat((rgb, pixels[:, 3:]), dim=1)
    erase_y = torch.randint(0, height, (count, 1, 1), device=device, generator=generator)
    erase_x = torch.randint(0, width, (count, 1, 1), device=device, generator=generator)
    y = torch.arange(height, device=device)[None, :, None]
    x = torch.arange(width, device=device)[None, None, :]
    erased = ((y >= erase_y) & (y < erase_y + height // 3)
              & (x >= erase_x) & (x < erase_x + width // 3))
    active = torch.rand((count, 1, 1), device=device, generator=generator) < 0.35
    if contact is not None:
        active = active & ~contact[:, None, None]
    visible = (~(erased & active)).unsqueeze(1)
    return torch.cat((rgb, pixels[:, 3:]), dim=1) * visible


class CnnSceneVision(SceneVision):
    def __init__(self, cnn_epochs=28, cnn_width=24, cnn_mix=0.50,
                 cnn_device=None, cnn_batch_size=384, cnn_geometry=False, cnn_contact=False,
                 cnn_hard_views=False, cnn_logic_epochs=0,
                 cnn_backbone="compact", cnn_lr=0.0018, **kwargs):
        if cnn_epochs < 1 or cnn_width < 4 or cnn_width % 4 or cnn_batch_size < 1 or not 0 <= cnn_mix <= 1:
            raise ValueError("Use positive epochs/batch size, width divisible by 4, and cnn_mix in [0,1]")
        super().__init__(patch_size=48, contact_training=cnn_contact, **kwargs)
        if cnn_backbone not in {"compact", "resnet18"} or not np.isfinite(cnn_lr) or cnn_lr <= 0:
            raise ValueError("Use compact or resnet18 backbone and a finite positive learning rate")
        self.cnn_epochs = cnn_epochs
        self.cnn_width = cnn_width
        self.cnn_mix = cnn_mix
        self.cnn_batch_size = cnn_batch_size
        self.cnn_geometry = cnn_geometry
        self.cnn_contact = cnn_contact
        self.cnn_backbone = cnn_backbone
        self.cnn_lr = cnn_lr
        if cnn_logic_epochs < 0:
            raise ValueError("CNN logic epochs must be nonnegative")
        self.cnn_hard_views = cnn_hard_views
        self.cnn_logic_epochs = cnn_logic_epochs
        self.hard_view_report = None
        self.cnn_logic_report = None
        self.device = torch.device(cnn_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.cnn = None
        self.cnn_fields = set()
        self._labels = {}

    def _new_cnn_model(self, center, scale):
        if self.cnn_backbone == "resnet18":
            from resnet_vision import ResNet18PatchCNN

            return ResNet18PatchCNN(
                self.cnn_width, center, scale, geometry_channels=self.cnn_geometry,
            )
        return PatchCNN(
            self.cnn_width, center, scale, geometry_channels=self.cnn_geometry,
        )

    def _attribute_samples(self, training, attribute, proposal, value, weight):
        super()._attribute_samples(training, attribute, proposal, value, weight)
        if attribute in CLASSES:
            self._labels.setdefault(id(proposal), {})[attribute] = (value, weight)

    def _fit_attributes(self, captions_by_image):
        self._labels.clear()
        self.cnn = None
        self.cnn_fields.clear()
        self.hard_view_report = None
        self.cnn_logic_report = None
        super()._fit_attributes(captions_by_image)
        self._train_cnn()
        if self.cnn_logic_epochs and self.cnn is not None:
            from scene_cnn import refine_scene_cnn

            refine_scene_cnn(self, captions_by_image, self.cnn_logic_epochs)

    def _train_cnn(self):
        proposals = [
            item for group in self.training_proposals.values() for item in group
            if id(item) in self._labels and item.patch is not None
        ]
        if len(proposals) < 20:
            print(f"CNN: only {len(proposals)} weakly labeled regions, using attribute priors", flush=True)
            return
        started = perf_counter()
        images = torch.from_numpy(np.stack([item.patch for item in proposals]))
        if self.cnn_hard_views:
            from hard_views import degrade_resolution, isolate_objects, occlude_objects

            colors = np.array([max(item.detection.color, key=item.detection.color.get) for item in proposals])
            bank = np.array([
                index for index, item in enumerate(proposals)
                if self._labels[id(item)].get("shape", (None, 0))[1] >= 0.99
                and item.detection.confidence >= 0.65 and (item.patch[3] > 127).sum() >= 80
            ], dtype=np.int64)
            if not len(bank):
                bank = np.arange(len(proposals))
            same = {color: bank[colors[bank] == color] for color in set(colors)}
            different = {color: bank[colors[bank] != color] for color in set(colors)}
            self.hard_view_report = dict(
                donor_objects=len(bank), isolated_examples=0, occluded_examples=0,
                degraded_examples=0, same_color_occluders=0, isolated_by_shape=[0, 0, 0],
            )
        contacts = None
        available_contacts = None
        if self.cnn_contact:
            contacts = torch.from_numpy(np.stack([
                item.contact_patch if item.contact_patch is not None else item.patch for item in proposals
            ]))
            available_contacts = np.array([item.contact_patch is not None for item in proposals])
        geometry = np.asarray([_geometry(item) for item in proposals], dtype=np.float32)
        labels = np.full((len(proposals), len(CLASSES)), -1, dtype=np.int64)
        weights = np.zeros_like(labels, dtype=np.float32)
        for row, proposal in enumerate(proposals):
            for column, (attribute, values) in enumerate(CLASSES.items()):
                if attribute in self._labels[id(proposal)]:
                    value, weight = self._labels[id(proposal)][attribute]
                    labels[row, column] = values.index(value)
                    weights[row, column] = weight
        for column, attribute in enumerate(CLASSES):
            targets = labels[:, column]
            if (targets >= 0).sum() >= 15 and len(set(targets[targets >= 0])) >= 2:
                self.cnn_fields.add(attribute)
        if not self.cnn_fields:
            return

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model = self._new_cnn_model(
                geometry.mean(axis=0), geometry.std(axis=0).clip(0.04),
            )
        model.to(self.device)
        torch.manual_seed(self.seed + 918)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            if torch.cuda.device_count() > 1:
                primary = self.device.index or 0
                devices = [primary] + [device for device in range(torch.cuda.device_count()) if device != primary]
                model = nn.DataParallel(model, device_ids=devices[:2])
        self.cnn = model
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print(f"CNN backbone={self.cnn_backbone}, device={self.device}, GPUs={min(2, torch.cuda.device_count()) if self.device.type == 'cuda' else 0}, "
              f"channels={7 if self.cnn_geometry else 4}, parameters={parameter_count}, "
              f"labeled_regions={len(proposals)}, heads={sorted(self.cnn_fields)}, "
              f"contact_regions={int(available_contacts.sum()) if available_contacts is not None else 0}",
              flush=True)
        geometry = torch.from_numpy(geometry)
        labels = torch.from_numpy(labels)
        weights = torch.from_numpy(weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.cnn_lr, weight_decay=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.cnn_epochs)
        amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        rng = np.random.default_rng(self.seed)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + 2347)
        old_threads = torch.get_num_threads()
        try:
            if not amp:
                torch.set_num_threads(min(4, old_threads))
            for epoch in range(self.cnn_epochs):
                model.train()
                order = rng.permutation(len(proposals))
                losses = []
                for start in range(0, len(order), self.cnn_batch_size):
                    indices = torch.from_numpy(order[start:start + self.cnn_batch_size])
                    batch_images = images[indices]
                    use_contact = None
                    if contacts is not None:
                        chosen = (rng.random(len(indices)) < 0.40) & available_contacts[indices.numpy()]
                        contact_indices = torch.from_numpy(chosen)
                        batch_images = torch.where(
                            contact_indices[:, None, None, None], contacts[indices], batch_images,
                        )
                        use_contact = contact_indices.to(self.device)
                    pixels = _augment(_pixels(batch_images, self.device), generator, use_contact, erase=not self.cnn_hard_views)
                    spatial = geometry[indices].to(self.device)
                    target = labels[indices].to(self.device)
                    weight = weights[indices].to(self.device)
                    if use_contact is not None:
                        weight = weight * torch.where(use_contact[:, None], 0.5, 1.0)
                    if self.cnn_hard_views:
                        pixels, isolated = isolate_objects(pixels, generator)
                        donors = []
                        for index in indices.numpy():
                            pool = same[colors[index]] if rng.random() < 0.5 else different[colors[index]]
                            donors.append(int(rng.choice(pool if len(pool) else bank)))
                        donor_indices = torch.as_tensor(donors, dtype=torch.int64)
                        occluders = _pixels(images[donor_indices], self.device)
                        progress = min(1.0, (epoch + 1) / 5)
                        pixels, retained, occluded = occlude_objects(
                            pixels, occluders, generator, probability=0.70 * progress, eligible_mask=~isolated,
                        )
                        weight = weight * torch.where(occluded[:, None], 0.5 + 0.5 * retained[:, None], 1.)
                        pixels, degraded = degrade_resolution(pixels, generator)
                        isolated_cpu = isolated.cpu().numpy()
                        shape_labels = labels[indices, 0].numpy()[isolated_cpu]
                        histogram = np.bincount(shape_labels[shape_labels >= 0], minlength=3)
                        self.hard_view_report["isolated_by_shape"] = (
                            np.asarray(self.hard_view_report["isolated_by_shape"]) + histogram
                        ).tolist()
                        self.hard_view_report["isolated_examples"] += int(isolated.sum())
                        self.hard_view_report["occluded_examples"] += int(occluded.sum())
                        self.hard_view_report["degraded_examples"] += int(degraded.sum())
                        matching = torch.as_tensor(colors[np.asarray(donors)] == colors[indices.numpy()], device=self.device)
                        self.hard_view_report["same_color_occluders"] += int((occluded & matching).sum())
                    with torch.amp.autocast(self.device.type, enabled=amp):
                        output = model(pixels, spatial)
                        loss = output.sum() * 0.0
                        offset = 0
                        for column, (attribute, values) in enumerate(CLASSES.items()):
                            if attribute in self.cnn_fields:
                                error = F.cross_entropy(
                                    output[:, offset:offset + len(values)], target[:, column],
                                    reduction="none", ignore_index=-1, label_smoothing=0.02,
                                )
                                loss = loss + (error * weight[:, column]).sum() / weight[:, column].sum().clamp_min(1)
                            offset += len(values)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5)
                    scaler.step(optimizer)
                    scaler.update()
                    losses.append(float(loss.detach()))
                schedule.step()
                if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == self.cnn_epochs:
                    print(f"CNN epoch {epoch + 1}/{self.cnn_epochs} loss={np.mean(losses):.4f} "
                          f"elapsed={perf_counter() - started:.1f}s", flush=True)
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
        model.eval()
        if self.hard_view_report is not None:
            print(f"Object views: isolated={self.hard_view_report['isolated_examples']}, "
                  f"occluded={self.hard_view_report['occluded_examples']}, "
                  f"low-resolution={self.hard_view_report['degraded_examples']}, "
                  f"isolated cube/sphere/cylinder={self.hard_view_report['isolated_by_shape']}", flush=True)

    @torch.inference_mode()
    def transform(self, image_paths):
        proposals = self._proposals_for(image_paths)
        detections = self._classify(proposals)
        flattened = [(key, item) for key, items in proposals.items() for item in items]
        if self.cnn is None or not flattened:
            return detections
        result = {key: [] for key in proposals}
        old_threads = torch.get_num_threads()
        try:
            if self.device.type == "cpu":
                torch.set_num_threads(min(4, old_threads))
            for start in range(0, len(flattened), self.cnn_batch_size):
                batch = flattened[start:start + self.cnn_batch_size]
                images = torch.from_numpy(np.stack([item.patch for _, item in batch]))
                geometry = torch.as_tensor(
                    np.asarray([_geometry(item) for _, item in batch], dtype=np.float32),
                    device=self.device,
                )
                logits = self.cnn(_pixels(images, self.device), geometry)
                predictions = {}
                offset = 0
                for attribute, values in CLASSES.items():
                    predictions[attribute] = logits[:, offset:offset + len(values)].softmax(-1).cpu().numpy()
                    offset += len(values)
                for index, (key, _) in enumerate(batch):
                    original = detections[key][len(result[key])]
                    changes = {}
                    for attribute in self.cnn_fields:
                        prior = getattr(original, attribute)
                        changes[attribute] = {
                            value: (1 - self.cnn_mix) * prior[value] + self.cnn_mix * float(probability)
                            for value, probability in zip(CLASSES[attribute], predictions[attribute][index])
                        }
                    result[key].append(replace(original, **changes))
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
        return result
