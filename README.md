# BRISC 2025: does multi-task training help brain-MRI tumour models generalise to an unseen plane?

**English summary.** We compare three models with the same ImageNet-pretrained ResNet34 encoder, augmentations and training budget on the BRISC 2025 brain-MRI dataset (4 classes: glioma / meningioma / pituitary / no tumour): **A** classifier only, **B** U-Net segmentation only, **C** joint (classifier + U-Net, `L = CE + λ·(Dice+BCE)`). Question: does C generalise better to a **plane it never saw** (train on two of axial/coronal/sagittal, test on the third; "LOPO")? Result after 42 fully trained models (3 seeds × 3 planes × A/B/C, plus 5-fold × A/B/C): **no**. Hypothesis H1 is not confirmed: classification gain C−A is +0.001 macro-F1 (CI [−0.018; +0.019]); segmentation C−B is −0.088 Dice (CI [−0.109; −0.065]), mostly because C leaves pituitary tumours on the unseen axial plane unsegmented. With all planes seen in training the models are indistinguishable. This is a student research project, **not a medical device**. The data is not in this repo (see below).

## Цель и главный вопрос

Улучшает ли **совместное обучение** (одна модель одновременно называет тип опухоли и обводит её) перенос на **невиданную плоскость среза** (axial / coronal / sagittal) по сравнению с двумя отдельными моделями? Для честного сравнения у всех трёх моделей один энкодер ResNet34 (веса ImageNet, затем полностью дообучен на BRISC), одни аугментации и один бюджет обучения.

- **A**: только классификатор. **B**: только U-Net. **C**: U-Net + классификатор, `L = CE + λ·маскированный(Dice+BCE)`.
- **LOPO** (leave-one-plane-out): учим на двух плоскостях, проверяем на третьей. **K-fold**: 5 фолдов, все плоскости видны (референс).

## Данные

BRISC 2025 (Brain tumor MRI, классификация + сегментация), Kaggle `briscdataset/brisc2025`, статья arXiv:2506.14318, лицензия **CC BY 4.0**. **Сами данные в репозиторий не входят.** Скачайте архив с Kaggle и положите как `archive.zip` в корень проекта (например `kaggle datasets download -d briscdataset/brisc2025`, затем переименуйте файл). Папки `data_clean/` и `data_preproc/` строятся скриптами (`eda_scripts/09_prepare.py`, `src/dump_preprocessed.py`).

## Структура

| Путь | Что |
|---|---|
| `eda_scripts/` | EDA и анализ: `01`-`13` (инвентаризация, утечки, профиль, маски, подготовка `data_clean`, проверка шорткатов, финальный анализ `13_analyze.py`), сборщики HTML `06`, `07` |
| `eda_reports/` | отчёты (`00_FINAL_REPORT.md` постановка, `13_results_lopo.md` результаты), графики, `report.html` (технический), `report_simple.html` (простыми словами) |
| `src/` | код обучения/оценки: `data.py`, `models.py`, `train.py`, `evaluate.py`, `metrics.py`, `run_overnight.ps1` (вся сетка 42 прогонов), см. `src/README.md` |
| `runs/` | по каждому из 42 прогонов: `config.json`, `metrics*.json`, `predictions*.csv`, `train_log.json`, `ref_cdf.npy`; `overnight_log.csv`, `logs/`. **Чекпоинты `*.pt` не включены** (15 ГБ) |
| `tests/` | pytest для метрик и предобработки, smoke-тест |

## Как воспроизвести

Windows, Python 3.11, GPU с CUDA (мы: RTX 3060 6 ГБ).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt     # строки torch/torchvision с +cu124 уже поставлены выше
# положить archive.zip в корень, затем по порядку (из корня проекта):
python -I eda_scripts\01_inventory.py   # ... 02_hash, 02_leakage, 03_profile, 08_sequence_check, 09_prepare, 10_eda_clean, 12_regate
.venv\Scripts\python src\dump_preprocessed.py
.venv\Scripts\python -m pytest tests
powershell -File src\run_overnight.ps1       # вся сетка (~сутки на RTX 3060), можно прерывать и продолжать
.venv\Scripts\python eda_scripts\13_analyze.py stats   # затем seeds, final, report
python -I eda_scripts\06_build_html.py; python -I eda_scripts\07_build_simple_html.py
```

Подробности по флагам: `src/README.md`. `analyze_masks.py` строит отчёт `04_masks.md`; `05_external_context.md` написан вручную (внешние источники).

## Главные результаты (3 seeds LOPO + 5 фолдов; `eda_reports/13_results_lopo.md`, раздел 9)

- **H1 не подтверждена.** LOPO, все плоскости вместе: ΔMacro-F1 (C−A) **+0.001** [−0.018; +0.019]; ΔDice (C−B) **−0.088** [−0.109; −0.065]. Доверительные интервалы учитывают и разброс по seeds, и выборку снимков.
- По плоскостям: C−B по Dice axial −0.199, coronal +0.001, sagittal −0.045. Кажущийся выигрыш C в классификации на coronal/sagittal после третьего seed исчез.
- **Причина на axial:** гипофиз на невиданной axial почти не узнаётся (recall ≤ 0.041 у A и C), C оставляет пустыми 27 / 31 / 16 % масок опухолей (seeds 0/1/2) против 3 / 0 / 5 % у B.
- **K-fold (плоскости видны):** Macro-F1 A 0.981, C 0.984; Dice B 0.854, C 0.849: различий нет.
- Абсолютные критерии: классификация (F1 ≥ 0.95, recall ≥ 0.92) и tumor-vs-no_tumor (sens ≥ 0.98 при spec 95%) выполнены у A и C; средний Dice ≥ 0.80 выполнен у B и C; Dice глиомы ≥ 0.75 **не выполнен у C** (0.746).

## Ограничения

- Нет настоящих номеров пациентов: `group_id` лишь прокси по похожести срезов, поэтому разбиение близко к разбиению по срезам, а K-fold (~0.98) может быть завышен.
- Всего 3 seeds для LOPO и 1 seed для K-fold; разброс между seeds до 0.06 по Macro-F1, различия в 1-3 п.п. нельзя считать установленными.
- Mask-brain показывает слабую остаточную зависимость от фона (AUROC отклоняется от 0.5 зависимо от модели); на уровне решений это не эксплуатируемый шорткат.
- Один датасет, внешней проверки нет. Эксперимент «с нуля» (без ImageNet) не проводился. Абляции C (λ, заморозка энкодера) не проводились.
- Учебное исследование, не медицинский прибор.

## Отчёты

GitHub показывает `.html` как исходный код. Откройте файлы локально после клонирования или скачивания: [`eda_reports/report.html`](eda_reports/report.html) (технический) и [`eda_reports/report_simple.html`](eda_reports/report_simple.html) (простыми словами); либо через предпросмотр, например `https://htmlpreview.github.io/?https://github.com/ra4ok419/brisc2025-mri-analysis/blob/main/eda_reports/report_simple.html` (сторонний сервис). Markdown-версия: [`eda_reports/13_results_lopo.md`](eda_reports/13_results_lopo.md).
