"""Build a Kaggle-size notebook with a separately attached offline weight file."""

from hashlib import sha256
import json
from pathlib import Path


MODULES=("captions.py","augmentation.py","vision.py","cnn_vision.py","resnet_vision.py",
         "count_model.py","solve.py","instance_data.py","instance_splitter.py","instance_vision.py",
         "hard_views.py","scene_cnn.py","refine.py","packed_resnet.py","fast_instance_vision.py",
         "lora_vision.py","run_lora.py")


def cell(name,source,markdown=False):
    result=dict(cell_type="markdown" if markdown else "code",id=name,metadata={},source=source.splitlines(keepends=True))
    if not markdown:result.update(execution_count=None,outputs=[])
    return result


def build(source,weights):
    digest=sha256(weights.read_bytes()).hexdigest()
    cells=[cell("intro","""# ResNet-50 + LoRA: объекты, перекрытия и геометрия

Подключите **Assessment of Logical Statements in the Image-Text problem** и отдельный файл
`resnet50_imagenet5b.npz`: загрузите его в свой приватный Kaggle Dataset и добавьте этот Dataset
через **Add Input**. Выберите **GPU T4 ×2**, выключите интернет и выполните **Save & Run All**.
Файл весов находится автоматически внутри `/kaggle/input`; скачивания во время запуска нет.
Для локального запуска положите его рядом с ноутбуком или в подпапку `weights`.

`MODE = 'submission'` обучает на train+val и создаёт CSV. `MODE = 'validation'` — отдельный запуск:
обучение только на train, оценка на val. Финальный запуск не повторяет поиск параметров и валидацию.

Сохранены цветовые области, обучаемое разделение одноцветных объектов, контуры/Sobel/расстояние до границы,
контактные вырезки, отдельные объекты, искусственные перекрытия из своих тренировочных вырезок,
парсер, вероятностный счёт и сравнение подписей-близнецов. Сцены выделяются один раз общим конвейером.

Основа — разрешённый классификационный [ResNet-50](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet50.html)
с официальными ImageNet-1K V2 весами. Для размера файла веса хранятся с 5-битным поканальным квантованием,
затем восстанавливаются в float; это может влиять на качество. Они не обучены на данных соревнования.
Заморожены stem/layers 1–3 и исходные веса layer4; [LoRA](https://arxiv.org/abs/2106.09685)
добавлена к семи свёрткам 1×1 последнего этапа. Обучаются LoRA, сеть контуров и головы атрибутов.
Признаки замороженного начала сети вычисляются один раз для каждой тренировочной вырезки.

**Это новый эксперимент. ROC-AUC 0.99809 и время полного GPU-запуска ещё не подтверждены для этой версии.**
Есть жёсткий лимит 50 минут от первой кодовой ячейки: при превышении запуск завершится ошибкой,
а не сообщением об успешной сдаче. Проверяйте `submission_run.json` после запуска.
""",True),cell("configuration","""from time import perf_counter
NOTEBOOK_STARTED = perf_counter()
MODE = 'submission'  # or 'validation' in a separate run
HARD_LIMIT_SECONDS = 50 * 60
"""),cell("preflight","""from importlib.metadata import version
from pathlib import Path
import csv
import json
import os
import platform
import torch
from torchvision.models import resnet50

if MODE not in {'submission','validation'}:
    raise ValueError('Use submission or validation')
if not torch.cuda.is_available():
    raise RuntimeError('Select accelerator GPU T4 x2 before Run All')
SLUG = 'assessment-of-logical-statements-in-an-image-text-problem'
def valid_root(p):
    schema = {'train.csv':['id','image','caption','level','category','pair_id','label'],
              'val.csv':['id','image','caption','level','category','pair_id','label'],
              'test.csv':['id','image','caption','level','category'],
              'sample_submission.csv':['id','label']}
    for name,fields in schema.items():
        if not (p/name).is_file(): return False
        with (p/name).open(encoding='utf-8-sig',newline='') as stream:
            header=next(csv.reader(stream),[])
        if name=='sample_submission.csv':
            if header not in (fields,['id','target']): return False
        elif header!=fields or not (p/Path(name).stem).is_dir(): return False
    return True
candidates = [Path('data'),Path('logical_scene_competition/data'),
              Path('/kaggle/input')/SLUG,Path('/kaggle/input/competitions')/SLUG]
if Path('/kaggle/input').is_dir(): candidates.extend(Path('/kaggle/input').glob('*/'+SLUG))
matches = {p.resolve() for p in candidates if valid_root(p)}
if len(matches)!=1: raise RuntimeError(f'Attach exactly one competition dataset; found {matches}')
DATA_ROOT = matches.pop()
SOURCE_ROOT = Path('_lora50_source'); SOURCE_ROOT.mkdir(exist_ok=True)
RESULTS = Path('lora50_results'); RESULTS.mkdir(exist_ok=True)
print('Data:',DATA_ROOT)
print('Python:',platform.python_version())
for name in ('numpy','scipy','scikit-learn','catboost','Pillow','torch','torchvision'):
    print(name,version(name))
for i in range(torch.cuda.device_count()): print('GPU',i,torch.cuda.get_device_name(i))
""")]
    weight_cell="""from hashlib import sha256

# Published ImageNet classifier weights supplied as an explicit input asset.
# No contest images, labels, fitted competition models or prediction caches.
WEIGHT_NAME = 'resnet50_imagenet5b.npz'
EXPECTED_WEIGHT_SHA256 = __WEIGHT_HASH__
weight_candidates = [Path(WEIGHT_NAME),Path('weights')/WEIGHT_NAME,
                     Path('pretrained')/WEIGHT_NAME,Path('lora50_assets')/WEIGHT_NAME]
if Path('/kaggle/input').is_dir():
    weight_candidates.extend(sorted(Path('/kaggle/input').rglob(WEIGHT_NAME)))
verified_weights = []
found_weights = []
for candidate in dict.fromkeys(weight_candidates):
    if not candidate.is_file(): continue
    found_weights.append(str(candidate))
    if sha256(candidate.read_bytes()).hexdigest()==EXPECTED_WEIGHT_SHA256:
        verified_weights.append(candidate.resolve())
if not verified_weights:
    if found_weights:
        raise RuntimeError(f'Wrong or damaged ImageNet weight file: {found_weights}. Upload the supplied resnet50_imagenet5b.npz.')
    raise FileNotFoundError('Attach resnet50_imagenet5b.npz as a private Kaggle Dataset using Add Input. Locally place it beside the notebook or in weights/. No training has started.')
WEIGHT_PATH = verified_weights[0]
print('Verified offline ImageNet weights:',WEIGHT_PATH)
""".replace('__WEIGHT_HASH__',repr(digest))
    cells.append(cell("offline_weights",weight_cell))
    for name in MODULES:
        cells.append(cell(name.removesuffix('.py'),f"%%writefile _lora50_source/{name}\n"+(source/name).read_text(encoding='utf-8')))
    cells.append(cell("execute","""import shutil
import subprocess
import sys

command = [sys.executable,'-B','-u',str(SOURCE_ROOT/'run_lora.py'),
           '--data',str(DATA_ROOT),'--weights',str(WEIGHT_PATH),
           '--output',str(RESULTS),'--mode',MODE,'--started',str(NOTEBOOK_STARTED)]
environment = dict(os.environ,PYTHONHASHSEED='42',PYTHONIOENCODING='utf-8',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
remaining = HARD_LIMIT_SECONDS - (perf_counter()-NOTEBOOK_STARTED) - 3
if remaining<=0: raise RuntimeError('50-minute budget exhausted before training')
with (RESULTS/'pipeline.log').open('w',encoding='utf-8') as logfile:
    process = subprocess.Popen(command,stdout=logfile,stderr=subprocess.STDOUT,
                               env=environment,start_new_session=os.name=='posix')
    try:
        code = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        if os.name=='posix':
            import signal
            try: os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        else: process.kill()
        process.wait()
        raise RuntimeError('INCOMPLETE: exceeded 50 minutes. See lora50_results/pipeline.log')
if code:
    print((RESULTS/'pipeline.log').read_text(encoding='utf-8',errors='replace')[-7000:])
    raise subprocess.CalledProcessError(code,command)
summary=json.loads((RESULTS/'submission_run.json').read_text(encoding='utf-8'))
total_seconds=perf_counter()-NOTEBOOK_STARTED
summary['notebook_total_seconds']=round(total_seconds,2)
summary['within_50_minutes']=total_seconds<=HARD_LIMIT_SECONDS
(RESULTS/'submission_run.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
if not summary['within_50_minutes']: raise RuntimeError('Full notebook exceeded 50 minutes')
if MODE=='submission':
    shutil.copyfile(RESULTS/'final_submission.csv','final_submission.csv')
    print('COMPLETE: final_submission.csv')
else:
    print((RESULTS/'official_validation_metrics.json').read_text(encoding='utf-8'))
print(json.dumps(summary,indent=2))
"""))
    cells.append(cell("outputs","""После успешного запуска скачайте `final_submission.csv` и папку `lora50_results`.
Для проверки пришлите `submission_run.json`, `pipeline.log`, `stage_timing.json` и, при наличии,
`official_validation_metrics.json`. `branches_restored` должен быть 0, а
`notebook_total_seconds` — не больше 3000. Истории чата для сдачи не нужны.
""",True))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
                                         language_info=dict(name="python",file_extension=".py")),nbformat=4,nbformat_minor=5)


def main():
    source=Path(__file__).resolve().parent
    document=build(source,source/'pretrained/resnet50_imagenet5b.npz')
    data=json.dumps(document,ensure_ascii=False,indent=1).encode('utf-8')
    if len(data)>=1_000_000:
        raise ValueError(f'Notebook exceeds Kaggle source limit: {len(data)}')
    if len(data)+(source/'pretrained/resnet50_imagenet5b.npz').stat().st_size>20_000_000:
        raise ValueError('Notebook plus offline weight file exceed competition package size')
    output=source/'logical_scene_ResNet50_LoRA_50min_T4x2.ipynb'
    output.write_bytes(data)
    fixed=source/'logical_scene_ResNet50_LoRA_50min_T4x2_fixed.ipynb'
    fixed.write_bytes(data)
    (source/'logical_scene_ResNet50_LoRA_50min_T4x2_cuda_fixed.ipynb').write_bytes(data)
    print(output,len(data),sha256(data).hexdigest())


if __name__=='__main__': main()
