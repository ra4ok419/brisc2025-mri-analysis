<div align="center">

# Совместное обучение на МРТ мозга: помогает ли оно на невиданной плоскости среза

**Улучшает ли совместное обучение (одна модель и называет тип опухоли, и обводит её) перенос на плоскость среза, которой модель не видела, по сравнению с отдельным классификатором и отдельной U-Net? Три модели с общим энкодером ResNet34, 42 прогона: leave-one-plane-out, 3 seeds и 5-fold, доверительные интервалы с учётом разброса между seeds.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![segmentation_models_pytorch](https://img.shields.io/badge/segmentation__models__pytorch-0.6-4051B5)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-BRISC%202025%20(CC%20BY%204.0)-2E7D32)

| +0.001 | −0.088 | 0.981 / 0.984 | 0.854 / 0.849 | 5 642 |
|:---:|:---:|:---:|:---:|:---:|
| **ΔMacro-F1 (C − A)** на невиданной плоскости, 95% CI [−0.018; +0.019] | **ΔDice (C − B)** на невиданной плоскости, 95% CI [−0.109; −0.065] | **Macro-F1 при K-fold**: A / C | **Dice при K-fold**: B / C | изображений после очистки (6 000 в архиве) |

</div>

> [!IMPORTANT]
> **Главный вывод.** Гипотеза H1 (совместное обучение C улучшает перенос на невиданную плоскость) **не подтверждена**. Тип опухоли C называет так же, как классификатор A (+0.001 по Macro-F1, интервал включает 0), а обводит хуже, чем U-Net B (−0.088 по Dice; на axial −0.199, на coronal 0, на sagittal −0.045). Причина на axial: гипофиз на невиданной плоскости почти не узнаётся (recall ≤ 0.041 у A и C), и C оставляет пустыми 27 / 31 / 16 % масок опухолей (seeds 0 / 1 / 2) против 3 / 0 / 5 % у B. Когда все плоскости видны при обучении (K-fold, 5 фолдов), модели неразличимы. Видимый на одном seed «выигрыш» C в классификации исчез на трёх. Учебное исследование, не медицинский прибор.

**Отчёты:** [`outputs/report.md`](outputs/report.md) (полный), интерактивные [`outputs/report.html`](outputs/report.html) (технический) и [`outputs/report_simple.html`](outputs/report_simple.html) (простыми словами). GitHub показывает HTML как код: скачайте файл и откройте в браузере.

## Главное коротко

- **Модели:** A только классификатор, B только U-Net, C общий энкодер + классификатор + U-Net (`L = CE + λ·маскированный(Dice+BCE)`). Энкодер ResNet34 инициализирован ImageNet и затем полностью обучен на BRISC; бюджет, аугментации и предобработка одинаковы.
- **Абсолютные критерии на K-fold:** классификация (Macro-F1 ≥ 0.95, recall каждого класса ≥ 0.92) и tumor-vs-no_tumor (чувствительность ≥ 0.98 при специфичности 95%) выполнены у A и C; средний Dice ≥ 0.80 выполнен у B и C; Dice глиомы ≥ 0.75 **не выполнен у C** (0.746).
- **Проверка на «читерство по фону»** (mask-brain, 42 прогона): решения остаются «нет опухоли», но AUROC отклоняется от 0.5 зависимо от модели, значит слабая остаточная зависимость от фона есть.
- **Ограничения:** нет номеров пациентов (`group_id` лишь прокси по похожести срезов, K-fold ≈ 0.98 может быть завышен); 3 seeds для LOPO и 1 seed для K-fold; один датасет; эксперимент «с нуля» (без ImageNet) и абляции C не проводились.

## 1. Вопросы исследования

| # | Вопрос |
|---|---|
| Q1 | Улучшает ли совместное обучение (C) Macro-F1 на невиданной плоскости по сравнению с A? |
| Q2 | Улучшает ли оно Dice на невиданной плоскости по сравнению с B? |
| Q3 | Сохраняется ли результат при всех трёх seeds и когда все плоскости видны (K-fold)? |
| Q4 | Не опирается ли модель на фон снимка вместо ткани (shortcut)? |

Протокол и критерии успеха: [`docs/validation_protocol.md`](docs/validation_protocol.md).

## 2. Данные

BRISC 2025 (Kaggle `briscdataset/brisc2025`, arXiv:2506.14318, лицензия **CC BY 4.0**): МРТ T1 мозга, 4 класса (glioma / meningioma / pituitary / no_tumor), 3 плоскости (axial / coronal / sagittal), маски опухолей. **Данных в репозитории нет**, см. [`DATA_SOURCE.md`](DATA_SOURCE.md). После очистки (дубликаты, утечка train → test, проверка последовательности no_tumor) осталось 5 642 изображения.

## 3. Как воспроизвести

Windows, Python 3.11, GPU с CUDA (мы: RTX 3060 6 ГБ). Пути считаются от корня проекта, запускать можно из любой папки.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt

# положить archive.zip в корень проекта (DATA_SOURCE.md), затем EDA по порядку
python -I src\eda\01_inventory.py          # далее 02_hash, 02_leakage, 03_profile, analyze_masks, 08_sequence_check
python -I src\eda\09_prepare.py            # строит data_clean/
python -I src\eda\10_eda_clean.py
.venv\Scripts\python src\dump_preprocessed.py --out data_preproc
python -I src\eda\12_regate.py

# проверки и обучение всей сетки (42 прогона, около суток на RTX 3060; можно прерывать и продолжать)
.venv\Scripts\python -m pytest -q
powershell -ExecutionPolicy Bypass -File src\run_overnight.ps1

# анализ и отчёты
.venv\Scripts\python src\eda\13_analyze.py stats   # затем: seeds, final; потом report (системный python с matplotlib)
python -I src\html_build\06_build_html.py
python -I src\html_build\07_build_simple_html.py
```

Подробности по флагам обучения: [`src/README.md`](src/README.md).

## 4. Где что в отчёте

Всё подробное в [`outputs/report.md`](outputs/report.md):

| Что | Где |
|---|---|
| Структура архива, проверка качества и утечек, постановка задачи | часть I, разделы 1-5 |
| Итог: критерии успеха, LOPO, K-fold, гипофиз на axial, mask-brain, ограничения | часть II, разделы 9.0-9.7 |
| Промежуточные этапы (seed 0, два seeds) | [`outputs/13_results_lopo.md`](outputs/13_results_lopo.md) |
| Отчёты этапов EDA, код-ревью, пересборка проб | `outputs/01_…12_*.md` |
| Результаты по каждому из 42 прогонов | `outputs/runs/<модель>_<сплит>_<seed>/` |

## 5. Структура репозитория

```
├── README.md, DATA_SOURCE.md, LICENSE, CITATION.cff, requirements.txt
├── src/                      код
│   ├── data.py, models.py, train.py, evaluate.py, metrics.py   обучение и оценка (A / B / C)
│   ├── dump_preprocessed.py, bench.py, prefetch_weights.py     вспомогательные
│   ├── run_overnight.ps1     вся сетка 42 прогонов
│   ├── eda/                  скрипты 01-13 (EDA, очистка, проверка шорткатов, итоговый анализ 13_analyze.py)
│   └── html_build/           сборка report.html и report_simple.html
├── tests/                    pytest (метрики, предобработка, smoke-тест на GPU)
├── docs/                     протокол валидации
└── outputs/                  только результаты
    ├── report.md, report.html, report_simple.html   итоговые отчёты
    ├── *.md, *.json, *.csv   отчёты этапов и таблицы
    ├── figures/              все графики (PNG)
    └── runs/                 config, metrics, predictions по каждому прогону, overnight_log.csv (чекпоинты .pt не в git)
```

Лицензия кода: MIT. Данные BRISC 2025: CC BY 4.0 (авторы датасета).
