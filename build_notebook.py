"""Package the scene-classification pipeline and its selected configuration as an ipynb."""

import argparse
import json
from pathlib import Path
from pprint import pformat


MODULES = (
    "captions.py", "augmentation.py", "reference.py", "cnn_reference.py", "geometry_reference.py",
    "vision.py", "cnn_vision.py", "resnet_vision.py", "count_model.py", "solve.py",
    "instance_reference.py", "instance_data.py", "instance_splitter.py", "instance_vision.py",
    "error_reference.py", "hard_views.py", "scene_cnn.py",
    "refine.py", "replay_cache.py", "experiment.py", "build_notebook.py",
)
INTRO = """# Проверка утверждений о 3D-сценах

Импортируйте ноутбук в Kaggle, подключите данные соревнования **Assessment of Logical Statements in the Image-Text problem**, выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**.

**Режим experiment.** Подбор на разбиении по сценам внутри train. Независимые модели CatBoost обучаются параллельно, по одной на каждой T4. Выбранная конфигурация проверяется на официальном val. Затем модель переобучается на train + val и генерирует **final_submission.csv**. Поиск может завершиться раньше указанного времени, если все варианты проверены.

В Output будут **experiment_results/official_validation_metrics.json**, **final_submission.csv** и **submission_ready.ipynb**. Последний содержит зафиксированные параметры и воспроизводит CSV в отдельном коротком прогоне.
"""
RESNET_INTRO = """# ResNet-18 для объектов и вероятностная логика сцены

Подключите данные соревнования **Assessment of Logical Statements in the Image-Text problem**,
выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**.

Проверяется замена компактной CNN атрибутов на **ResNet-18**, обучаемую с нуля
только на обучающих данных соревнования. Внешние веса не скачиваются.
ResNet получает RGB-вырезку с маской целевой фигуры, а геометрическая ветка также
использует контуры и расстояние до границы. Области и координаты выделяются
нашим конвейером; ResNet распознаёт форму, размер и материал. Цвет оценивается
цветовой моделью, а не отдельным детектором ResNet.

Ручной парсер, вероятности отношений между объектами, распределения количества
и сравнение подписей-близнецов уже были в исходном решении и сохраняются.
Сначала проверяются две исходные ветки из приложенного submission_ready,
затем те же две ветки с ResNet-18. Выбор и смешивание кандидатов выполняются
на одном разбиении по сценам внутри train. Это проверка гипотезы о визуальном
энкодере, а не обещание улучшения от увеличения модели.

Поиск занимает **до 10 часов**, с резервом на официальный val и финальное
обучение на train + val. Он может закончиться раньше после всех четырёх вариантов.
Завершённые ветки validation и test сохраняются для восстановления.
В Output будут **final_submission.csv**, **submission_ready.ipynb**,
**recovery_ready.ipynb** и **experiment_results/official_validation_metrics.json**.

Большая сеть может обучаться дольше и переобучаться. Полная скорость и ROC-AUC
ResNet на Kaggle ещё не измерены. Исследовательский бюджет и проверка лимита
50 минут в отдельном submission_ready остаются разными режимами.
Сохранённый ансамбль с public 0.99773 остаётся отдельным результатом.
"""

SUBMISSION_INTRO = """# Воспроизводимая финальная посылка

Подключите данные соревнования **Assessment of Logical Statements in the Image-Text problem**, выберите ускоритель, записанный в конфигурации, выключите интернет и запустите **Save & Run All**. Ноутбук обучается на train + val с параметрами из завершённого поиска и генерирует **final_submission.csv**. Вычислительный режим зафиксирован в конфигурации.
"""

RECOVERY_INTRO = """# Продолжение после остановки финального обучения

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**.

Выбранная конфигурация уже встроена. Ноутбук выполняет только обучение на **train + val** и создание **final_submission.csv**. Поиск моделей и официальная валидация повторно не запускаются. Для этого исследовательского прогона действует бюджет MAX_HOURS; отсечки на 50-й минуте здесь нет.

Завершённые ветки сохраняются в **experiment_results/replay_submission/**. Повторный запуск в той же рабочей папке использует совпадающие контрольные точки. При новой сессии сохраните Output и перенесите эту папку вместе с конфигурацией. В прерванной старой версии контрольных точек ещё не было, поэтому финальное обучение нужно выполнить заново.

**submission_ready.ipynb** сохраняется до обучения и содержит отдельный режим проверки конкурсного ограничения 50 минут. Время этой новой конфигурации ещё нужно измерить.
"""

AUGMENT_INTRO = """# Аугментации для утверждений о 3D-сценах

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**.

Внутри train сравниваются исходная модель с public ROC-AUC **0.99385**, частично видимые объекты, фотометрические преобразования, горизонтальные отражения и их сочетание. Для сильных кропов сохраняется **35–85% пикселей отдельного объекта**. Такие примеры обучают форму и материал с весом 0.30. При отражении left и right меняются одновременно в изображении и утверждении. Небольшие изменения яркости, контраста, шум и размытие добавляют отдельные тренировочные виды.

Разбиение выполняется по исходным сценам до аугментации. Копии одной сцены остаются в одной группе. Val и test подаются без аугментации. Подбор ограничен **10 часами**, включая резерв на официальную проверку val и финальный CSV. Он может закончиться раньше, когда все варианты проверены.

В Output появятся **final_submission.csv**, **experiment_results/official_validation_metrics.json**, **experiment_results/experiment_progress.json** и **submission_ready.ipynb**. Последний воспроизводит выбранный вариант, учитывая общий лимит 50 минут вместе с подготовкой.
"""

NEURAL_INTRO = """# CNN и увеличенная MLP на двух T4

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**. Подбор ограничен **10 часами**, включая проверку val и создание итогового CSV.

На одном разбиении по исходным сценам внутри train сравниваются текущая архитектура с public **0.99423**, увеличенная MLP **26 → 160 → 96 → 16** и CNN для кропов объектов **48×48**. CNN получает RGB и маску объекта, обучается с нуля на слабой разметке из тренировочных утверждений и предсказывает форму, размер и материал. При обучении используются частичные кропы и небольшие перекрытия.

**CNN** распределяет пакеты между двумя GPU. **CatBoost** обучает независимые варианты по одному на каждой GPU. **MLP** работает на GPU 0. Декодирование JPEG, HSV, связные компоненты и вспомогательные ExtraTrees используют CPU. Журнал выводит устройства и длительность этапов.

Для финальной проверки и генерации CSV также используется GPU. Обучение CatBoost на GPU допускает небольшие численные расхождения между повторениями при фиксированном seed. Данные val и test подаются без аугментации. Все копии тренировочной сцены остаются в одной группе.

В Output появятся **final_submission.csv**, **experiment_results/official_validation_metrics.json**, **experiment_results/experiment_progress.json** и **submission_ready.ipynb** с выбранными параметрами. Его отдельный прогон учитывает общий лимит 50 минут вместе с подготовкой. Время полной новой конфигурации на Kaggle предстоит измерить.
"""

GEOMETRY_INTRO = """# Контуры и зоны контакта объектов

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и запустите **Save & Run All**.

Исходный ансамбль с public **0.99681** сравнивается с CNN, получающей **7 каналов** — RGB, маску объекта, горизонтальную и вертикальную производные Sobel и карту расстояний до границы видимого фрагмента. Геометрические каналы вычисляются на GPU после аугментации кропа. Фильтры последующих слоёв CNN обучаются на данных train.

Отдельно проверяется **аугментация зон контакта**. На тренировочных сценах выбираются пары видимых областей, границы которых находятся в пределах двух пикселей. Для целевого объекта строится увеличенный кроп места контакта с маской целевого фрагмента. Такой вид подставляется в 40% подходящих тренировочных примеров, его вес в обучении равен 0.5. Метки формы и материала берутся из тренировочных утверждений. Для размера сохраняются исходные геометрические признаки. Целые сцены используются для обучения и оценки утверждений о количестве и отношениях.

Дополнительная схема **occlusion** снижает минимальный размер фрагментов и разделяет соприкасающиеся области по меньшим локальным максимумам расстояний. Её кандидаты проходят обучение уверенности по точным числам из размеченных тренировочных утверждений. На одном разбиении по исходным сценам внутри train проверяются оба представления CNN и варианты выделения регионов. Ошибки официального val служат диагностикой. Его метки не используются для подбора параметров.

CNN распределяет пакеты между двумя GPU, независимые CatBoost обучаются по одному на каждой GPU, MLP использует GPU 0. JPEG, связные компоненты, логические признаки и вспомогательные ExtraTrees используют CPU.

Бюджет — **до 10 часов** вместе с проверкой официального val и генерацией CSV. В Output будут **final_submission.csv**, **experiment_results/official_validation_metrics.json**, **experiment_results/experiment_progress.json** и **submission_ready.ipynb**. Финальный ноутбук отсчитывает конкурсный лимит 50 минут с первой ячейки. Время новой выбранной конфигурации на полной Kaggle-сессии предстоит измерить.
"""

INSTANCE_INTRO = """# Разделение фигур по цвету и обучаемым границам

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и выполните **Save & Run All**.

Цветовые области сначала выделяются отдельно. В новой ветке CNN получает **целую слипшуюся область до эвристического разделения**. Она предсказывает границы между видимыми объектами, центры объектов и число фигур от 1 до 4. По этим выходам строятся отдельные видимые маски, затем существующая CNN определяет форму, материал и размер каждого фрагмента.

Новая сеть обучается с нуля. Из текущей обучающей части извлекаются консервативные псевдомаски изолированных объектов. Часть подтверждается утверждениями о единственном объекте данного цвета, остальные дополнительно проверяются слабым классификатором и геометрией маски. Они не считаются ручной или идеальной разметкой.

Из этих объектов строятся **6144 синтетических тренировочных перекрытия**, включая одинаковые цвета, разные цвета, частично закрытые фигуры и одиночные объекты с бликами и гранями. Известны видимые маски накладываемых фрагментов. Синтетическая проверка использует доноры из других исходных сцен. Полные исходные подписи используются только с исходными сценами. Внешних данных и готовых моделей сегментации нет.

На одном разбиении по сценам внутри train сравниваются две ветки архитектуры с public **0.99710** и две новые ветки с обучаемым разделением. Сохранённая посылка с public **0.99727** остаётся отдельным результатом. Выбор новой конфигурации выполняется по внутреннему holdout; официальный val используется для проверки после выбора.

CNN границ и CNN атрибутов работают на двух T4, MLP использует GPU 0, независимые CatBoost обучаются по одному на GPU. JPEG, цветовые компоненты, построение синтетических примеров и окончательное разделение масок используют CPU. Журнал показывает длительность этапов.

Бюджет — **до 10 часов** вместе с официальным val и финальным CSV. Отдельной отсечки на 50-й минуте финального исследовательского этапа нет. Результаты завершённых веток сохраняются. При штатном завершении в Output появятся **final_submission.csv**, **submission_ready.ipynb**, **recovery_ready.ipynb**, метрики и диагностические **experiment_results/instance_*.json**. Отдельный submission_ready проверяет конкурсный лимит 50 минут; время новой архитектуры на полной Kaggle-сессии ещё не измерено.

Улучшение ROC-AUC не гарантировано: при худшем внутреннем результате может быть выбрана базовая архитектура.
"""

ERROR_INTRO = """# Объекты по отдельности и обучение CNN по утверждениям

Подключите данные соревнования, выберите **GPU T4 x2**, выключите интернет и выполните **Save & Run All**.

Диагностика ансамбля с public **0.99773** выявила 69 ошибочных пар на официальном val: 35 относятся к точному счёту и 14 к сравнению количества. В нескольких уверенных ошибках видимый объект найден, но неверно распознана его форма. Эти наблюдения задают гипотезы; новые параметры выбираются на разбиении по исходным сценам **внутри train**.

Новая аугментация CNN атрибутов включает **одиночные кубы, шары и цилиндры**: в 25% кропов RGB вне маски целевой фигуры заменяется нейтральным фоном. Дополнительно проверяются перекрытия реальными фигурами из текущей обучающей части — как одного, так и разных цветов — с сохранением 35–88% видимой маски цели. Часть примеров уменьшается до 8–24 пикселей и возвращается к 48×48. Это обучение атрибутов отдельных объектов; полные подписи сцен не переносятся на изменённые сцены. Маски и метки являются собственной слабой разметкой из train, а не идеальной разметкой объектов.

Вторая гипотеза — **дообучить CNN по истинности подписей целых сцен**. После обучения на кропах градиент проходит от утверждений о наличии, отрицании, связывании, точном числе и сравнении к CNN формы, размера и материала. Мягкие логические вероятности учитывают совпадающие фильтры объектов. Исходные слабые метки и ограничение изменения предсказаний удерживают сеть от резкого дрейфа. Цветовые маски и координаты этим шагом не обучаются.

Сравниваются исходные две ветки модели с public **0.99737**, новые виды объектов отдельно, обучение по подписям отдельно и их сочетание. Поиск может сохранить исходную модель, если улучшений нет. Уже сохранённая посылка **0.99773** остаётся отдельным результатом. Официальный val проверяется после выбора; test используется для получения предсказаний.

CNN работает на двух T4; MLP — на GPU 0; независимые CatBoost — по одному на GPU. JPEG, цветовые компоненты, логические признаки и вспомогательные ExtraTrees используют CPU.

Бюджет исследования — **до 10 часов** вместе с официальной проверкой и финальным CSV. Результаты завершённых веток сохраняются. В Output будут **final_submission.csv**, **experiment_results/official_validation_predictions.csv**, метрики, диагностические **instance_*.json**, **validation_objects_branch_*.json** с вероятностями атрибутов каждой найденной фигуры, **recovery_ready.ipynb** и **submission_ready.ipynb**. Последний отдельно проверяет конкурсный лимит 50 минут. Предыдущая модель обучалась и предсказывала около 69 минут; для этой исследовательской конфигурации лимит 50 минут ещё не подтверждён.
"""

SETUP = '''import csv
from importlib.metadata import version
from pathlib import Path
import platform

SLUG = "assessment-of-logical-statements-in-an-image-text-problem"
COLUMNS = ["id", "image", "caption", "level", "category"]
LABELLED = COLUMNS + ["pair_id", "label"]
SCHEMAS = {
    "train.csv": LABELLED, "val.csv": LABELLED, "test.csv": COLUMNS,
    "sample_submission.csv": ["id", "label"],
}


def has_competition_data(directory):
    for filename, columns in SCHEMAS.items():
        path = directory / filename
        if not path.is_file():
            return False
        with path.open(encoding="utf-8-sig", newline="") as source:
            if next(csv.reader(source), []) != columns:
                return False
        if filename != "sample_submission.csv" and not (directory / path.stem).is_dir():
            return False
    return True


def competition_root():
    kaggle_input = Path("/kaggle/input")
    candidates = [Path("data"), Path("logical_scene_competition/data")]
    if kaggle_input.is_dir():
        candidates.extend((kaggle_input / SLUG, kaggle_input / "competitions" / SLUG))
        candidates.extend(sorted(kaggle_input.glob(f"*/{SLUG}")))
    matches = {path.resolve() for path in candidates if has_competition_data(path)}
    if len(matches) != 1:
        raise RuntimeError(f"Attach one copy of the Kaggle competition dataset {SLUG!r}. Found: {sorted(matches)!r}")
    return matches.pop()


if MODE not in {"experiment", "submission", "recover"}:
    raise ValueError("MODE must be experiment, submission or recover")
if MODE in {"experiment", "recover"} and not 0.5 <= MAX_HOURS <= 10:
    raise ValueError("MAX_HOURS must be between 0.5 and 10")

DATA_ROOT = competition_root()
SOURCE_ROOT = Path("_logical_scene_source")
SOURCE_ROOT.mkdir(exist_ok=True)
RESULTS = Path("experiment_results")
RESULTS.mkdir(exist_ok=True)

print(f"Data: {DATA_ROOT}")
print(f"Python: {platform.python_version()}")
for library in ("numpy", "scipy", "scikit-learn", "catboost", "Pillow", "torch"):
    print(f"{library}: {version(library)}")
if RESNET_SEARCH or any(
    branch.get("vision", {}).get("cnn_backbone") == "resnet18"
    for branch in (LOCKED_CONFIG or {}).get("branches", [])
):
    import torch
    from torchvision.models import resnet18

    # Fail before the expensive reference trials if torchvision is incompatible.
    with torch.random.fork_rng(devices=[]):
        resnet_dependency_probe = resnet18(weights=None)
    del resnet_dependency_probe
    print(f"ResNet-18 available, torchvision: {version('torchvision')}, external weights: none")
if FINAL_BACKEND == "gpu" or MODE == "experiment" and SEARCH_BACKEND == "gpu":
    import torch
    print(f"PyTorch CUDA: {torch.cuda.is_available()}, devices: {torch.cuda.device_count()}")
    for device in range(torch.cuda.device_count()):
        print(f"GPU {device}: {torch.cuda.get_device_name(device)}")
    if not torch.cuda.is_available():
        raise RuntimeError("Select GPU T4 x2 before running this notebook.")
'''

RUN = '''import json
import os
import subprocess
import sys

config_path = RESULTS / "selected_config.json"
command = [
    sys.executable, "-B", "-u", str(SOURCE_ROOT / "experiment.py"), str(DATA_ROOT),
    "--mode", MODE, "--output-dir", str(RESULTS),
    "--submission-file", "final_submission.csv", "--config", str(config_path),
]
if MODE == "experiment":
    budget = MAX_HOURS * 60
    reserve = 240 if RESNET_SEARCH else 200 if ERROR_SEARCH else 180 if INSTANCE_SEARCH else 150 if GEOMETRY_SEARCH else 90 if AUGMENTATION_SEARCH or NEURAL_SEARCH else 48
    prediction_reserve = 130 if RESNET_SEARCH else 110 if ERROR_SEARCH else 100 if INSTANCE_SEARCH else 90 if GEOMETRY_SEARCH else 48 if AUGMENTATION_SEARCH or NEURAL_SEARCH else 28
    command.extend((
        "--search-backend", SEARCH_BACKEND, "--final-backend", FINAL_BACKEND,
        "--budget-minutes", str(budget), "--reserve-minutes", str(min(reserve, budget * 0.43)),
        "--test-reserve-minutes", str(min(prediction_reserve, budget * 0.26)),
    ))
    if AUGMENTATION_SEARCH:
        command.append("--augment-search")
    if NEURAL_SEARCH:
        command.append("--neural-search")
    if GEOMETRY_SEARCH:
        command.append("--geometry-search")
    if INSTANCE_SEARCH:
        command.append("--instance-search")
    if ERROR_SEARCH:
        command.append("--error-search")
    if RESNET_SEARCH:
        command.append("--resnet-search")
else:
    if LOCKED_CONFIG is None:
        raise ValueError("Use submission_ready.ipynb from the experiment output.")
    config_path.write_text(json.dumps(LOCKED_CONFIG, indent=2) + "\\n", encoding="utf-8")
    if MODE == "submission":
        command.extend(("--submission-deadline", str(NOTEBOOK_STARTED + 50 * 60 - 3)))
    else:
        command.extend(("--budget-minutes", str(MAX_HOURS * 60)))

environment = dict(os.environ, PYTHONHASHSEED="42", PYTHONIOENCODING="utf-8")
with (RESULTS / "pipeline.log").open("a", encoding="utf-8") as logfile, subprocess.Popen(
    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, encoding="utf-8", errors="replace", env=environment,
) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
        logfile.write(line)
        logfile.flush()
    status = process.wait()
run_status = {"status": "complete" if status == 0 else "incomplete", "return_code": status, "mode": MODE}
(RESULTS / "notebook_run_status.json").write_text(json.dumps(run_status, indent=2) + "\\n", encoding="utf-8")
if status:
    selected = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if not selected.get("branches"):
        raise subprocess.CalledProcessError(status, command)
    print("RUN INCOMPLETE. See experiment_results/pipeline.log and experiment_progress.json.")
    print("The saved configuration and completed branch checkpoints remain available for recovery.")
'''

FINISH = '''if MODE in {"experiment", "recover"}:
    import sys
    sys.path.insert(0, str(SOURCE_ROOT.resolve()))
    import importlib
    import build_notebook
    build_notebook = importlib.reload(build_notebook)

    selected = json.loads(config_path.read_text(encoding="utf-8"))
    if selected.get("branches"):
        locked = {key: selected[key] for key in ("branches", "final_backend")}
        build_notebook.write_notebook(Path("submission_ready.ipynb"), SOURCE_ROOT, locked_config=locked)
        build_notebook.write_notebook(Path("recovery_ready.ipynb"), SOURCE_ROOT, locked_config=locked, recovery=True)
metrics_path = RESULTS / "official_validation_metrics.json"
if metrics_path.is_file():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    print(f"Official validation ROC-AUC: {metrics['metrics']['all']['roc_auc']:.6f}")

if status == 0 and Path("final_submission.csv").is_file():
    print("COMPLETE. Competition file: final_submission.csv")
else:
    print("INCOMPLETE. Use recovery_ready.ipynb with the saved configuration and branch checkpoints.")
'''


def _cell(identifier, kind, source):
    cell = {
        "cell_type": kind, "id": identifier, "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def build_notebook(source_directory, locked_config=None, hours=10, search_backend="gpu",
                   augmentation=False, neural=False, geometry=False, recovery=False, instances=False, errors=False,
                   resnet=False):
    if recovery and locked_config is None:
        raise ValueError("Recovery requires a selected configuration")
    mode = "recover" if recovery else "submission" if locked_config is not None else "experiment"
    chosen_backend = locked_config["final_backend"] if locked_config is not None else "gpu" if neural or geometry or instances or errors or resnet else "cpu"
    configuration = (
        "from time import perf_counter\n"
        "NOTEBOOK_STARTED = perf_counter()\n"
        f"MODE = {mode!r}\n"
        f"MAX_HOURS = {hours!r}\n"
        f"SEARCH_BACKEND = {search_backend!r}\n"
        f"FINAL_BACKEND = {chosen_backend!r}\n"
        f"AUGMENTATION_SEARCH = {augmentation!r}\n"
        f"NEURAL_SEARCH = {neural!r}\n"
        f"GEOMETRY_SEARCH = {geometry!r}\n"
        f"INSTANCE_SEARCH = {instances!r}\n"
        f"ERROR_SEARCH = {errors!r}\n"
        f"RESNET_SEARCH = {resnet!r}\n"
        f"LOCKED_CONFIG = {pformat(locked_config, sort_dicts=False, width=90)}\n"
    )
    cells = [
        _cell("intro", "markdown",
              RECOVERY_INTRO if recovery else SUBMISSION_INTRO if mode == "submission" else
              RESNET_INTRO if resnet else ERROR_INTRO if errors else INSTANCE_INTRO if instances else GEOMETRY_INTRO if geometry else NEURAL_INTRO if neural else AUGMENT_INTRO if augmentation else INTRO),
        _cell("configuration", "code", configuration),
        _cell("setup", "code", SETUP),
    ]
    for filename in MODULES:
        path = source_directory / filename
        source = path.read_text(encoding="utf-8")
        compile(source, filename, "exec")
        cells.append(_cell(path.stem, "code", f"%%writefile _logical_scene_source/{filename}\n" + source))
    cells += [_cell("run", "code", RUN), _cell("results", "code", FINISH)]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "file_extension": ".py"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(output, source_directory, **options):
    document = build_notebook(source_directory, **options)
    serialized = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    output.write_text(serialized, encoding="utf-8", newline="\n")
    print(f"Wrote {output} ({len(serialized.encode('utf-8')):,} bytes)")


def main():
    source_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source_directory / "logical_scene_T4x2.ipynb")
    parser.add_argument("--config", type=Path, help="Build a reproduction notebook with selected parameters")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--backend", choices=("gpu", "cpu", "auto"), default="gpu")
    parser.add_argument("--augmentation", action="store_true")
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--instances", action="store_true")
    parser.add_argument("--errors", action="store_true", help="Compare single-object views and scene-supervised CNN refinement")
    parser.add_argument("--resnet", action="store_true", help="Compare compact and ResNet-18 crop attribute encoders")
    parser.add_argument("--recover", action="store_true", help="Only refit the saved configuration and generate test predictions")
    options = parser.parse_args()
    locked = json.loads(options.config.read_text(encoding="utf-8")) if options.config is not None else None
    if locked is not None:
        locked = {key: locked[key] for key in ("branches", "final_backend")}
    write_notebook(options.output, source_directory, locked_config=locked,
                   hours=options.hours, search_backend=options.backend,
                   augmentation=options.augmentation, neural=options.neural, geometry=options.geometry,
                   recovery=options.recover, instances=options.instances, errors=options.errors, resnet=options.resnet)


if __name__ == "__main__":
    main()
