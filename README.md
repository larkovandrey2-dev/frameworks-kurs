# Курсовая работа: ручное и искусственное обогащение данных

**Авторы:** Ларьков Андрей, Корнеев Егор (М8О-203БВ-25, МАИ)

## Датасеты

1. **MASSIVE (`ru-RU`, 6 intent)** — классификация русских команд будильника и календаря, 2920 записей (`CC BY 4.0`).  
   https://huggingface.co/datasets/AmazonScience/massive
2. **SmartDoc2015 Challenge 1 (`v2.0.0`)** — поиск 4 углов документа в кадре, 24 889 кадров (`CC BY 4.0`).  
   https://github.com/jchazalon/smartdoc15-ch1-dataset

## Статус работ (MASSIVE)

- **EDA:** `notebooks/01_massive_eda.ipynb` (SmartDoc — `02_smartdoc_eda.ipynb`).
- **Сплиты:** `notebooks/03_massive_splits_and_manual.ipynb` — 5-fold `StratifiedGroupKFold` (2396 строк в `dev`, 498 в `test`, утечек `0`).
- **Ручные данные:** собрано 300 команд (273 уникальных). Пилот 60 фраз размечен вдвоём (согласие 91,7%, kappa 0,902; принято 55). Вторая часть (213 фраз) размечена первым аннотатором, ждём вторую разметку.
- **Синтетика:** `notebooks/04_massive_synthetic_colab.ipynb` — сгенерировано в Colab (`yandex/YandexGPT-5-Lite-8B-instruct`, 4-bit) строго из `dev`.
  - Принято **3000 из 3543** (102,7% от исходных 2920, дублей `0`, утечек в `test` `0`).
  - Длина: среднее `6.71` слов (медиана `7.0`) vs `7.15` (`7.0`) у реальных.
  - Перплексия (`rugpt3small`): `94.36` vs `205.97` до нормализации, `164.71` vs `206.03` после приведения регистра и удаления пунктуации.
  - Ручная проверка 120 случайных фраз (20/класс): **113/120 (94,2%)** корректны.
  - Графики до/после: `results/massive/`.
- **Обучение 5 вариантов (`R`, `R+H`, `R+S`, `R+H+S`, `R+S_small`):** в работе, добавится после завершения двойной разметки.

## Структура

- `notebooks/` — EDA, сплиты и генерация/оценка синтетики
- `data/raw/` — исходный MASSIVE (`ru-RU`)
- `data/splits/` — разбиения `dev_folds.csv` и `test.csv`
- `data/manual/` — ручной сбор, пилот, вторая партия и экспорты разметки
- `data/synthetic/` — 3000 синтетических фраз, логи генерации и проверка 120 примеров
- `docs/` — codebook'и и шаблон Label Studio
- `results/massive/` — графики длин и `t-SNE`

## Библиотеки

`pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `torch`, `torchvision`, `transformers`, `accelerate`, `bitsandbytes`, `datasets`, `matplotlib`, `seaborn`, `opencv-python`, `Pillow`, `Label Studio`, `CVAT`.
