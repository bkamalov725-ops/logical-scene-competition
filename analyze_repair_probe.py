"""Summarize the train-only ablation with a paired scene bootstrap."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    root = Path(__file__).resolve().parent
    output = root / "results_best_0_99773/repair_probe"
    with np.load(output / "holdout_scores.npz", allow_pickle=False) as data:
        labels = data["labels"].copy()
        ids = data["ids"].copy()
        scores = {name: data[name].copy() for name in ("baseline", "isolated_occluded_tiny", "scene_logic", "both")}
    scores["half_baseline_and_logic"] = (scores["baseline"] + scores["scene_logic"]) / 2
    scores["half_baseline_and_both"] = (scores["baseline"] + scores["both"]) / 2
    with (root / "data/train.csv").open(encoding="utf-8-sig", newline="") as source:
        images = {row["id"]: row["image"] for row in csv.DictReader(source)}
    scenes = np.array([images[identifier] for identifier in ids])
    groups = [np.flatnonzero(scenes == name) for name in sorted(set(scenes))]
    rng = np.random.default_rng(748)
    differences = {name: [] for name in scores if name != "baseline"}
    for _ in range(1000):
        sample = np.concatenate([groups[index] for index in rng.integers(len(groups), size=len(groups))])
        baseline = roc_auc_score(labels[sample], scores["baseline"][sample])
        for name in differences:
            differences[name].append(float(roc_auc_score(labels[sample], scores[name][sample]) - baseline))
    results = {}
    for name, values in scores.items():
        results[name] = dict(roc_auc=float(roc_auc_score(labels, values)),
                             accuracy=float(np.mean((values > 0) == labels)))
        if name in differences:
            interval = np.quantile(differences[name], [.025, .975])
            results[name]["auc_difference_95_percent_interval"] = interval.tolist()
    document = dict(source="train.csv only; 800 fitting scenes, 200 holdout scenes", rows=len(ids),
                    seed=748, bootstrap_repeats=1000, resampling_unit="scene", results=results)
    (output / "summary.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    names = {"baseline": "Исходная CNN", "isolated_occluded_tiny": "Одиночные объекты, перекрытия, низкое разрешение",
             "scene_logic": "Дообучение CNN по подписям", "both": "Сочетание двух изменений",
             "half_baseline_and_logic": "50/50: исходная + обучение по подписям",
             "half_baseline_and_both": "50/50: исходная + сочетание изменений"}
    lines = ["# Сокращённая проверка новых вариантов", "",
             "Только train.csv: 800 обучающих и 200 отложенных сцен, 1198 проверочных строк. "
             "Один seed 748; разбиение по сценам до аугментации. Порог accuracy — нулевой логит. "
             "Это отдельная небольшая модель, а не полный ансамбль с public 0.99773.", "",
             "| Вариант | ROC-AUC | Accuracy | 95% интервал разницы AUC с исходной |",
             "|---|---:|---:|---:|"]
    for name, row in results.items():
        interval = row.get("auc_difference_95_percent_interval")
        text = "—" if interval is None else f"[{interval[0]:+.6f}; {interval[1]:+.6f}]"
        lines.append(f"| {names[name]} | {row['roc_auc']:.6f} | {100*row['accuracy']:.2f}% | {text} |")
    lines += ["", "Интервалы получены парным bootstrap по исходным сценам, 1000 повторений. "
              "Они описывают неопределённость этого holdout, не вариативность переобучения с другими seed. "
              "Два усреднения проверены с фиксированными весами 50/50 без подбора на public.", "",
              "Одиночные виды реализованы и проверены для куба, шара и цилиндра. Их влияние "
              "на число правильных ответов и на ранжирование отличается; решение о включении "
              "полной ветки нужно принимать по внутреннему ROC-AUC. Прибавка на Kaggle ещё не измерена.", "",
              "Первая стадия обучения исходной CNN входит в полное время запуска, но не в поле "
              "seconds отдельного случая baseline в comparison.json.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
