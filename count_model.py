"""Learn integer count distributions from true training captions."""

import numpy as np
from scipy.special import expit, ndtr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from vision import ATTRIBUTE_VALUES


def match_objects(objects, object_filter):
    """Probability that each proposal exists and matches the requested attributes."""
    probability = np.asarray([obj.confidence for obj in objects], dtype=float)
    if object_filter is None:
        return np.zeros_like(probability)
    for attribute in ATTRIBUTE_VALUES:
        value = getattr(object_filter, attribute)
        if value is not None:
            probability *= [getattr(obj, attribute).get(value, 0.0) for obj in objects]
    return probability


def _probability_features(probability):
    top = np.sort(probability)[::-1][:10]
    top = np.pad(top, (0, 10 - len(top)))
    return [
        probability.sum(),
        np.sum(probability * (1 - probability)),
        np.sum(np.square(probability)),
        *[np.count_nonzero(probability >= threshold) for threshold in (0.15, 0.35, 0.55, 0.75, 0.9)],
        *top,
    ]


def _features(objects, subject, reference, relation):
    probability = match_objects(objects, subject)
    confidence = np.asarray([obj.confidence for obj in objects], dtype=float)
    widths = np.asarray([obj.width for obj in objects])
    heights = np.asarray([obj.height for obj in objects])
    depth = np.asarray([obj.depth for obj in objects])
    area = widths * heights
    if relation:
        anchors = match_objects(objects, reference)
        axis = np.asarray([obj.x for obj in objects]) if relation in ("left", "right") else depth
        direction = -1 if relation in ("left", "behind") else 1
        distance = (axis[:, None] - axis[None, :]) * direction
        weights = expit(35 * distance)
        np.fill_diagonal(weights, 0.0)
        probability *= weights @ anchors / max(1.0, anchors.sum())
    else:
        anchors = np.zeros_like(probability)

    supported_weight = max(float(probability.sum()), 1e-8)
    features = [
        len(objects),
        *_probability_features(confidence),
        *_probability_features(probability),
        anchors.sum(),
        anchors.max(initial=0.0),
        np.dot(area, probability),
        np.dot(depth, probability) / supported_weight,
        np.dot(widths, probability) / supported_weight,
        np.dot(heights, probability) / supported_weight,
        *[relation == direction for direction in ("left", "right", "front", "behind")],
    ]
    for attribute, values in ATTRIBUTE_VALUES.items():
        value = getattr(subject, attribute)
        features.extend(value == candidate for candidate in (*values, None))
    uncertainty = np.sqrt(0.5 + np.sum(probability * (1 - probability)))
    return features, uncertainty


def _train_regressor(features, target, groups, uncertainty, seed):
    features = np.asarray(features)
    target = np.asarray(target, dtype=float)
    uncertainty = np.asarray(uncertainty)
    groups = [str(group) for group in groups]
    split_count = min(3, len(set(groups)))
    scale = 1.0
    if split_count >= 2:
        errors = np.zeros(len(target))
        splitter = GroupKFold(n_splits=split_count)
        for split, (fit, holdout) in enumerate(splitter.split(features, target, groups)):
            model = ExtraTreesRegressor(
                n_estimators=48, min_samples_leaf=4, max_features=0.9, max_depth=14,
                n_jobs=4, random_state=seed + split,
            )
            model.fit(features[fit], target[fit])
            errors[holdout] = target[holdout] - model.predict(features[holdout])
        scale = float(np.clip(np.sqrt(np.mean(np.square(errors / uncertainty))), 0.45, 2.0))
    model = ExtraTreesRegressor(
        n_estimators=128, min_samples_leaf=4, max_features=0.9, max_depth=14,
        n_jobs=4, random_state=seed,
    )
    model.fit(features, target)
    return model, scale


def _query_keys(row):
    query = row["query"]
    if query is None:
        return ()
    scene = row["scene"]
    if query.category == "spatial_counting":
        return ((scene, query.subject, query.reference, query.relation),)
    if query.category == "counting":
        return ((scene, query.subject, None, None),)
    if query.category == "comparison":
        return ((scene, query.subject, None, None), (scene, query.reference, None, None))
    return ()


def _count_probability(mean, deviation, number):
    upper = ndtr((number + 0.5 - mean) / deviation)
    lower = ndtr((number - 0.5 - mean) / deviation) if number else 0.0
    return upper - lower


def _comparison_probability(first, second, comparison):
    difference = first[0] - second[0]
    deviation = np.hypot(first[1], second[1])
    lower = ndtr((-0.5 - difference) / deviation)
    upper = ndtr((0.5 - difference) / deviation)
    if comparison == "gt":
        return 1.0 - upper
    if comparison == "lt":
        return lower
    return upper - lower


class CountExpert:
    def __init__(self, seed=7343):
        self.seed = seed
        self.models = {}

    def fit(self, rows, scenes):
        """Fit ordinary and spatial counts from statements whose labels are true."""
        samples = {"counting": [], "spatial_counting": []}
        for row in rows:
            query = row["query"]
            if query is None or query.category not in samples or int(row["label"]) != 1:
                continue
            (scene, subject, reference, relation), = _query_keys(row)
            features, uncertainty = _features(scenes[scene], subject, reference, relation)
            samples[query.category].append((
                features, query.number, row.get("source_scene", scene), uncertainty,
            ))

        self.models = {}
        for category, entries in samples.items():
            if entries:
                features, target, groups, uncertainty = zip(*entries)
                self.models[category] = _train_regressor(features, target, groups, uncertainty, self.seed)
        return self

    def predict_logits(self, rows, scenes):
        """Return likelihood logits where the trained count models cover a statement."""
        keys_by_row = [_query_keys(row) for row in rows]
        feature_groups = {category: {} for category in self.models}
        for keys in keys_by_row:
            for key in keys:
                scene, subject, reference, relation = key
                category = "spatial_counting" if relation else "counting"
                if category in feature_groups and key not in feature_groups[category]:
                    feature_groups[category][key] = _features(scenes[scene], subject, reference, relation)

        posterior = {}
        for category, entries in feature_groups.items():
            if not entries:
                continue
            features, uncertainty = zip(*entries.values())
            model, scale = self.models[category]
            means = model.predict(features)
            deviations = np.clip(np.asarray(uncertainty) * scale, 0.35, 2.25)
            posterior.update(zip(entries, zip(means, deviations)))

        logits = np.full(len(rows), np.nan)
        for index, keys in enumerate(keys_by_row):
            if not keys or any(key not in posterior for key in keys):
                continue
            query = rows[index]["query"]
            if query.category == "comparison":
                probability = _comparison_probability(posterior[keys[0]], posterior[keys[1]], query.comparison)
            else:
                probability = _count_probability(*posterior[keys[0]], query.number)
            probability = np.clip(probability, 1e-7, 1 - 1e-7)
            logits[index] = np.log(probability / (1 - probability))
        return logits
