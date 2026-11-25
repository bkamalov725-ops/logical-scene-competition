"""Refine visual attribute probabilities with caption supervision on training scenes."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision import ATTRIBUTE_VALUES


FIELD_SLICES = {}
FIELD_INDEX = {}
offset = 0
for field, names in ATTRIBUTE_VALUES.items():
    FIELD_SLICES[field] = slice(offset, offset + len(names))
    FIELD_INDEX[field] = {name: offset + index for index, name in enumerate(names)}
    offset += len(names)
ATTRIBUTE_DIM = offset
PRIOR_DIM = ATTRIBUTE_DIM + 1
GEOMETRY_DIM = 10
FEATURE_DIM = GEOMETRY_DIM + PRIOR_DIM
FAMILIES = {"attribute": 0, "negation": 0, "binding": 1, "counting": 2}


def _filter_indices(descriptor):
    return [field_values.get(getattr(descriptor, field, None), ATTRIBUTE_DIM)
            for field, field_values in FIELD_INDEX.items()]


def _pack_objects(groups):
    slots = max(1, max(map(len, groups), default=0))
    features = np.zeros((len(groups), slots, FEATURE_DIM), dtype=np.float32)
    priors = np.zeros((len(groups), slots, PRIOR_DIM), dtype=np.float32)
    present = np.zeros((len(groups), slots), dtype=np.float32)
    for scene_index, objects in enumerate(groups):
        if not objects:
            continue
        x = np.array([obj.x for obj in objects])
        y = np.array([obj.y for obj in objects])
        depth = np.array([obj.depth for obj in objects])
        width = np.array([obj.width for obj in objects])
        height = np.array([obj.height for obj in objects])
        confidence = np.clip([obj.confidence for obj in objects], 0.005, 0.995)
        distance = np.hypot(x[:, None] - x, y[:, None] - y)
        np.fill_diagonal(distance, 1.0)
        count = len(objects)
        geometry = np.column_stack((
            x, y, depth, width, height, np.log(width * height + 0.001),
            np.log((width + 0.01) / (height + 0.01)), distance.min(axis=1),
            np.full(count, count / 12), np.full(count, confidence.sum() / 12),
        ))
        scores = np.array([[getattr(obj, field).get(name, 0.0)
                            for field, names in ATTRIBUTE_VALUES.items() for name in names]
                           for obj in objects])
        log_prior = np.column_stack((np.log(np.clip(scores, 0.005, 1.0)),
                                     np.log(confidence / (1 - confidence))))
        features[scene_index, :count] = np.column_stack((geometry, log_prior))
        priors[scene_index, :count] = log_prior
        present[scene_index, :count] = 1.0
    return features, priors, present


class _ResidualAttributes(nn.Module):
    def __init__(self, center, scale, hidden_dims):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center))
        self.register_buffer("scale", torch.as_tensor(scale))
        first, second = hidden_dims
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_DIM, first), nn.GELU(), nn.Linear(first, second),
            nn.GELU(), nn.Linear(second, PRIOR_DIM),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, priors, present, strength):
        normalized = ((features - self.center) / self.scale).clamp(-5, 5)
        delta = 1.6 * self.layers(normalized).tanh() * present.unsqueeze(-1)
        refined = priors + strength * delta
        probabilities = torch.cat([refined[..., columns].softmax(dim=-1)
                                   for columns in FIELD_SLICES.values()], dim=-1)
        confidence = refined[..., -1].sigmoid() * present
        return probabilities, confidence, delta


def _membership(probabilities, confidence, filters):
    probabilities = F.pad(probabilities, (0, 1), value=1.0).unsqueeze(1)
    queries, slots = filters.shape[1], confidence.shape[-1]
    scores = probabilities.expand(-1, queries, -1, -1)
    indices = filters.unsqueeze(-2).expand(-1, -1, slots, -1)
    return scores.gather(-1, indices).prod(dim=-1) * confidence.unsqueeze(1)


def _truth_probabilities(probabilities, confidence, subject_filter, reference_filter, family, number, negated):
    subjects = _membership(probabilities, confidence, subject_filter)
    references = _membership(probabilities, confidence, reference_filter)
    exists = 1 - (1 - subjects).prod(dim=-1)
    both = exists * (1 - (1 - references).prod(dim=-1))
    # The full Poisson-binomial distribution retains gradients in crowded scenes.
    slots = subjects.shape[-1]
    counts = F.one_hot(torch.zeros_like(number), num_classes=slots + 1).to(subjects.dtype)
    for probability in subjects.unbind(dim=-1):
        probability = probability.unsqueeze(-1)
        counts = (1 - probability) * counts + probability * F.pad(counts[..., :-1], (1, 0))
    count = counts.gather(-1, number.clamp(0, slots).unsqueeze(-1)).squeeze(-1)
    count = torch.where(number <= slots, count, 0.0)
    exists = torch.where(negated, 1 - exists, exists)
    return torch.where(family == 2, count, torch.where(family == 1, both, exists))


def _pack_queries(groups):
    slots = max(map(len, groups))
    shape = (len(groups), slots)
    subject = np.full((*shape, len(FIELD_INDEX)), ATTRIBUTE_DIM, dtype=np.int64)
    reference = subject.copy()
    family = np.zeros(shape, dtype=np.int64)
    number = family.copy()
    negated = np.zeros(shape, dtype=bool)
    labels = np.zeros(shape, dtype=np.float32)
    active = labels.copy()
    for i, scene_rows in enumerate(groups):
        for j, row in enumerate(scene_rows):
            caption = row["query"]
            subject[i, j] = _filter_indices(caption.subject)
            reference[i, j] = _filter_indices(caption.reference)
            family[i, j] = FAMILIES[caption.category]
            number[i, j] = caption.number or 0
            negated[i, j] = caption.negated
            labels[i, j] = int(row["label"])
            active[i, j] = 1.0
    return subject, reference, family, number, negated, labels, active


class AttributeRefiner:
    """Small residual model initialized at existing image-derived probabilities."""

    def __init__(self, seed=42, epochs=10, strength=0.72, batch_size=128, device=None,
                 hidden_dims=(48, 32)):
        self.seed = seed
        self.epochs = epochs
        self.strength = strength
        self.batch_size = batch_size
        self.hidden_dims = tuple(hidden_dims)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = None

    def fit(self, rows, scenes):
        queries = defaultdict(list)
        for row in rows:
            query = row["query"]
            scene = row["scene"]
            if query is not None and query.category in FAMILIES and scenes.get(scene):
                queries[scene].append(row)
        if not queries:
            return self

        features, priors, present = _pack_objects([scenes[scene] for scene in queries])
        valid_features = features[present.astype(bool)]
        query_data = _pack_queries(queries.values())
        center, scale = valid_features.mean(axis=0), valid_features.std(axis=0).clip(0.04)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = _ResidualAttributes(center, scale, self.hidden_dims)
        self.model.to(self.device)
        print(f"Attribute MLP {self.hidden_dims}, device={self.device}", flush=True)
        features, priors, present, *tensors = [torch.as_tensor(array, device=self.device)
                                                for array in (features, priors, present, *query_data)]
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002, weight_decay=0.01)
        rng = np.random.default_rng(self.seed)
        old_threads = torch.get_num_threads()
        try:
            if self.device.type == "cpu" and old_threads > 4:
                torch.set_num_threads(4)
            for _ in range(self.epochs):
                shuffled = rng.permutation(len(queries))
                for start in range(0, len(shuffled), self.batch_size):
                    batch = torch.as_tensor(shuffled[start:start + self.batch_size], device=self.device)
                    attributes, confidence, delta = self.model(features[batch], priors[batch], present[batch], 1.0)
                    *query_tensors, labels, active = [tensor[batch] for tensor in tensors]
                    truth = _truth_probabilities(attributes, confidence, *query_tensors)
                    error = F.binary_cross_entropy(truth.clamp(1e-5, 1 - 1e-5), labels, reduction="none")
                    stability = delta.square().sum() / (present[batch].sum() * PRIOR_DIM)
                    loss = (error * active).sum() / active.sum() + 0.075 * stability
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 3.0)
                    optimizer.step()
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
        self.model.eval()
        return self

    @torch.inference_mode()
    def transform(self, scenes):
        if self.model is None:
            return scenes
        result = {}
        keys = list(scenes)
        old_threads = torch.get_num_threads()
        try:
            if self.device.type == "cpu" and old_threads > 4:
                torch.set_num_threads(4)
            for start in range(0, len(keys), self.batch_size):
                selected = keys[start:start + self.batch_size]
                inputs = (torch.as_tensor(array, device=self.device)
                          for array in _pack_objects([scenes[key] for key in selected]))
                attributes, confidence, _ = self.model(*inputs, self.strength)
                attributes, confidence = attributes.cpu().numpy(), confidence.cpu().numpy()
                for scene_index, key in enumerate(selected):
                    result[key] = []
                    for index, obj in enumerate(scenes[key]):
                        probabilities = {field: dict(zip(names, attributes[scene_index, index, FIELD_SLICES[field]].tolist()))
                                         for field, names in ATTRIBUTE_VALUES.items()}
                        result[key].append(replace(obj, confidence=float(confidence[scene_index, index]), **probabilities))
        finally:
            if torch.get_num_threads() != old_threads:
                torch.set_num_threads(old_threads)
        return result
