"""Fine-tune the object CNN with differentiable labeled scene statements."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from augmentation import ImageVariant
from refine import ATTRIBUTE_DIM, FIELD_INDEX, FIELD_SLICES, _membership
from vision import ATTRIBUTE_VALUES, SceneVision


FAMILIES = {"attribute": 0, "negation": 0, "binding": 1, "counting": 2, "comparison": 3}
HEADS = {"shape": ("cube", "sphere", "cylinder"), "size": ("small", "large"), "material": ("rubber", "metal")}


def _filters(descriptor):
    return [values.get(getattr(descriptor, name, None), ATTRIBUTE_DIM) for name, values in FIELD_INDEX.items()]


def pack_queries(groups):
    shape = (len(groups), max(map(len, groups)))
    subject = np.full((*shape, len(FIELD_INDEX)), ATTRIBUTE_DIM, dtype=np.int64)
    reference, overlap = subject.copy(), subject.copy()
    family = np.zeros(shape, dtype=np.int64)
    number, comparison = family.copy(), family.copy()
    compatible = np.zeros(shape, dtype=np.float32)
    negated = np.zeros(shape, dtype=bool)
    labels, active = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    for index, rows in enumerate(groups):
        for column, (query, label) in enumerate(rows):
            subject[index, column] = _filters(query.subject)
            reference[index, column] = _filters(query.reference)
            merged, valid = [], True
            for name, values in FIELD_INDEX.items():
                a, b = getattr(query.subject, name, None), getattr(query.reference, name, None)
                valid &= not (a is not None and b is not None and a != b)
                merged.append(values.get(a or b, ATTRIBUTE_DIM))
            overlap[index, column] = merged
            compatible[index, column] = valid
            family[index, column] = FAMILIES[query.category]
            number[index, column] = query.number or 0
            comparison[index, column] = {"lt": -1, "eq": 0, "gt": 1}.get(query.comparison, 0)
            negated[index, column] = query.negated
            labels[index, column] = label
            active[index, column] = 1.0
    return subject, reference, overlap, compatible, family, number, comparison, negated, labels, active


def count_distribution(probabilities):
    count = probabilities.new_zeros((*probabilities.shape[:-1], probabilities.shape[-1] + 1))
    count[..., 0] = 1
    for value in probabilities.unbind(-1):
        value = value.unsqueeze(-1)
        count = (1 - value) * count + value * F.pad(count[..., :-1], (1, 0))
    return count


def bernoulli_error(probability, truth):
    # Probability-space BCE is prohibited inside CUDA autocast. Explicitly
    # use float32 logs, including when a caller supplied a half-precision value.
    probability = probability.float().clamp(0, 1) * (1 - 2e-6) + 1e-6
    truth = truth.float()
    return -(truth * probability.log() + (1 - truth) * torch.log1p(-probability))


def truth_probabilities(probabilities, confidence, tensors):
    subject, reference, overlap, compatible, family, number, comparison, negated = tensors
    first = _membership(probabilities, confidence, subject)
    second = _membership(probabilities, confidence, reference)
    shared = _membership(probabilities, confidence, overlap) * compatible.unsqueeze(-1)
    exists = 1 - (1 - first).prod(-1)
    reference_exists = 1 - (1 - second).prod(-1)
    neither = (1 - first - second + shared).clamp(0, 1)
    both = (exists + reference_exists - 1 + neither.prod(-1)).clamp(0, 1)
    counts = count_distribution(first)
    slots = first.shape[-1]
    exact = counts.gather(-1, number.clamp(0, slots).unsqueeze(-1)).squeeze(-1)
    exact = torch.where(number <= slots, exact, 0.)
    difference = first.new_zeros((*first.shape[:-1], 2 * slots + 1))
    difference[..., slots] = 1
    for a, b, common in zip(first.unbind(-1), second.unbind(-1), shared.unbind(-1)):
        plus, minus = (a - common).clamp_min(0), (b - common).clamp_min(0)
        zero = (1 - plus - minus).clamp_min(0)
        normalizer = (plus + minus + zero).clamp_min(1e-7)
        plus, minus, zero = [value.unsqueeze(-1) / normalizer.unsqueeze(-1) for value in (plus, minus, zero)]
        difference = (zero * difference + plus * F.pad(difference[..., :-1], (1, 0))
                      + minus * F.pad(difference[..., 1:], (0, 1)))
    compare = torch.where(comparison > 0, difference[..., slots + 1:].sum(-1),
                          torch.where(comparison < 0, difference[..., :slots].sum(-1), difference[..., slots]))
    exists = torch.where(negated, 1 - exists, exists)
    return torch.where(family == 3, compare, torch.where(family == 2, exact,
                                                       torch.where(family == 1, both, exists)))


def refine_scene_cnn(vision, supervision, epochs, batch_size=16):
    started = perf_counter()
    queries = defaultdict(list)
    for key, annotations in supervision.items():
        if (key not in vision.training_paths or isinstance(vision.training_paths[key], ImageVariant)
                or not vision.training_proposals.get(key)):
            continue
        for query, label in annotations:
            if query is not None and query.category in FAMILIES:
                queries[key].append((query, int(label)))
    if not queries or vision.cnn is None:
        return
    keys = list(queries)
    objects = [(key, item) for key in keys for item in vision.training_proposals[key]]
    images = torch.from_numpy(np.stack([item.patch for _, item in objects] + [np.zeros((4, 48, 48), dtype=np.uint8)]))
    spatial = np.asarray([
        [item.detection.x, item.detection.y, item.detection.depth, item.detection.width, item.detection.height,
         np.log(item.detection.width * item.detection.height + 0.001),
         np.log((item.detection.width + 0.01) / (item.detection.height + 0.01)), item.detection.confidence]
        for _, item in objects
    ] + [[0.] * 8], dtype=np.float32)
    geometry = torch.from_numpy(spatial)
    slots = max(len(vision.training_proposals[key]) for key in keys)
    indices = np.full((len(keys), slots), len(objects), dtype=np.int64)
    priors = np.zeros((len(keys), slots, ATTRIBUTE_DIM), dtype=np.float32)
    confidence = np.zeros((len(keys), slots), dtype=np.float32)
    forest = SceneVision._classify(vision, {key: vision.training_proposals[key] for key in keys})
    start = 0
    for index, key in enumerate(keys):
        detections = forest[key]
        indices[index, :len(detections)] = np.arange(start, start + len(detections))
        start += len(detections)
        for column, item in enumerate(detections):
            confidence[index, column] = item.confidence
            priors[index, column] = [getattr(item, field)[name] for field, values in ATTRIBUTE_VALUES.items() for name in values]
    labels = np.full((len(objects) + 1, len(HEADS)), -1, dtype=np.int64)
    weights = np.zeros_like(labels, dtype=np.float32)
    for index, (_, item) in enumerate(objects):
        for column, (field, values) in enumerate(HEADS.items()):
            if field in vision._labels.get(id(item), {}):
                value, weight = vision._labels[id(item)][field]
                labels[index, column], weights[index, column] = values.index(value), weight
    device = vision.device
    indices = torch.from_numpy(indices)
    priors = torch.as_tensor(priors, device=device)
    confidence = torch.as_tensor(confidence, device=device)
    tensors = [torch.as_tensor(value, device=device) for value in pack_queries(queries.values())]
    labels, weights = torch.from_numpy(labels), torch.from_numpy(weights)
    model = vision.cnn
    amp = device.type == "cuda"
    old_threads = torch.get_num_threads()
    report = {"scenes": len(keys), "objects": len(objects), "statements": sum(map(len, queries.values())),
              "device": str(device), "epochs": [], "categories": sorted(FAMILIES)}
    try:
        if not amp:
            torch.set_num_threads(min(4, old_threads))
        model.eval()
        initial = []
        with torch.inference_mode():
            for start in range(0, len(images), vision.cnn_batch_size):
                batch = images[start:start + vision.cnn_batch_size].to(device=device, dtype=torch.float32) / 255
                pixels = torch.cat((batch[:, :3] * 2 - 1, batch[:, 3:]), dim=1)
                initial.append(model(pixels, geometry[start:start + len(batch)].to(device)).cpu())
        teacher = torch.cat(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.00020, weight_decay=0.001)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        rng = np.random.default_rng(vision.seed + 1711)
        print(f"Scene CNN refinement: {len(keys)} original scenes, {len(objects)} objects, "
              f"{report['statements']} statements, epochs={epochs}, device={device}", flush=True)
        for epoch in range(epochs):
            model.train()
            order = rng.permutation(len(keys))
            losses = []
            for offset in range(0, len(order), batch_size):
                scenes_cpu = torch.from_numpy(order[offset:offset + batch_size])
                scenes = scenes_cpu.to(device)
                selected = indices[scenes_cpu].flatten()
                batch = images[selected].to(device=device, dtype=torch.float32) / 255
                pixels = torch.cat((batch[:, :3] * 2 - 1, batch[:, 3:]), dim=1)
                target = labels[selected].to(device)
                weight = weights[selected].to(device)
                old = teacher[selected].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=amp):
                    logits = model(pixels, geometry[selected].to(device))
                    heads, anchor, stability = {}, logits.sum() * 0, logits.sum() * 0
                    position = 0
                    for column, (field, values) in enumerate(HEADS.items()):
                        head = logits[:, position:position + len(values)].float()
                        prior = priors[scenes, :, FIELD_SLICES[field]]
                        predicted = head.softmax(-1).reshape(len(scenes), slots, -1)
                        heads[field] = ((1 - vision.cnn_mix) * prior + vision.cnn_mix * predicted
                                        if field in vision.cnn_fields else prior)
                        error = F.cross_entropy(head, target[:, column], reduction="none", ignore_index=-1)
                        anchor = anchor + (error * weight[:, column]).sum() / weight[:, column].sum().clamp_min(1)
                        old_head = old[:, position:position + len(values)]
                        divergence = F.kl_div(head.log_softmax(-1), old_head.softmax(-1), reduction="none").sum(-1)
                        present = (selected.to(device) != len(objects)).float()
                        stability = stability + (divergence * present).sum() / present.sum().clamp_min(1)
                        position += len(values)
                    attributes = torch.cat((priors[scenes, :, FIELD_SLICES["color"]], heads["shape"],
                                            heads["material"], heads["size"]), dim=-1)
                    batch_tensors = [value[scenes] for value in tensors]
                    *predicates, truth, active = batch_tensors
                    probability = truth_probabilities(attributes, confidence[scenes], predicates)
                    error = bernoulli_error(probability, truth)
                    loss = (error * active).sum() / active.sum().clamp_min(1) + 0.20 * anchor + 0.04 * stability
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 3.)
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            mean = float(np.mean(losses))
            report["epochs"].append({"epoch": epoch + 1, "training_loss": mean})
            print(f"Scene CNN epoch {epoch+1}/{epochs} loss={mean:.5f}, elapsed={perf_counter()-started:.1f}s", flush=True)
    finally:
        if torch.get_num_threads() != old_threads:
            torch.set_num_threads(old_threads)
    model.eval()
    report["runtime_seconds"] = round(perf_counter() - started, 2)
    vision.cnn_logic_report = report
