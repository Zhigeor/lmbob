# XCELERATE — кейс metrix: прогноз новых постановок, категории точек, план для ТП

Один запуск даёт три файла ответа: `submission/categories.csv`, `submission/forecast.csv`, `submission/plan.csv`.
Методика — `submission/method.md`, презентация — `presentation/xcelerate_metrix.pptx`.

## Требования

- **Python 3.13** (проверено на 3.13.7, Windows 11 и macOS).
- Библиотеки с закреплёнными версиями — `requirements.txt` (numpy, pandas, scipy, scikit-learn, catboost, matplotlib, pyarrow, python-pptx).
- ~2 ГБ RAM, 4 ядра; полный прогон 5–12 минут в зависимости от ноутбука (лимит 30 минут).

## Запуск с пустой папки

```bash
git clone https://github.com/Zhigeor/lmbob.git
cd lmbob
python3.13 -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python solve.py
```

Данные по умолчанию берутся из `xcelerate-metrix-case/xcelerate-metrix-case/data/`
(путь задан в одном месте — `src/config.py`, константа `DATA`). Другая папка с данными:

```bash
python solve.py --data ПУТЬ_К_DATA --out ПАПКА_ДЛЯ_ОТВЕТА
```

## Воспроизводимость

- Все случайности зафиксированы: `SEED = 42`, `N_THREADS = 4` (`src/config.py`); CatBoost с фиксированным `random_seed` и `thread_count`.
- Два прогона подряд дают побайтно одинаковые файлы.
- `solve.py` в конце сам проверяет формат ответа (`src/validate.py`): 120 000 строк категорий, ≤ 6 категорий + KA на товар, 4 000 строк прогноза без пропусков, ≤ 15 `new` на ТП, `new` только на своих точках, без истории и без `val_pairs`.

## Честная проверка качества (не нужна для ответа)

```bash
python experiments/run_cv.py      # 5-fold GroupKFold по точкам на val_pairs, 5 сидов, интервалы; ~10–25 мин
python experiments/cv_quick.py T  # быстрая проверка, 1 сид, ~3 мин
```

## Структура

| Файл | Что делает |
|---|---|
| `solve.py` | полный ответ одной командой |
| `src/cleaning.py` | очистка отгрузок (дубли, лишняя цифра, восстановление units по сумме) |
| `src/features.py` | признаки любой пары «точка × товар» по истории |
| `src/stage1.py` | модель на истории (стоящие пары) → признак для финальной модели |
| `src/collab.py` | разложение матрицы «точка × товар» и похожесть товаров |
| `src/modeling.py` | CatBoost на val_pairs (5 сидов), правило для сетей, интервалы и риск провала |
| `src/categories.py` | категории точек по каждому товару |
| `src/planning.py` | план для ТП: current / new / do_not_sell с пояснением |
| `src/validate.py` | автопроверка формата ответа |
