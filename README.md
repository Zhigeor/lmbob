# XCELERATE, кейс metrix

Решение отвечает на три вопроса: сколько продаст товар в точке, где его ещё нет; на какие категории делить точки; что каждому ТП ставить, а что убирать.

`python solve.py` создаёт три файла в `submission/`: `forecast.csv`, `categories.csv` и `plan.csv`. Как устроено решение, описано в `submission/method.md`. Презентация лежит в `presentation/xcelerate_metrix.pptx`, код к ней — в `presentation/xcelerate_metrix_code.pptx`.

## Запуск

Нужен Python 3.13. Проверяли на Windows 11 и macOS.

```bash
git clone https://github.com/Zhigeor/lmbob.git
cd lmbob
python3.13 -m venv .venv
source .venv/bin/activate        # на Windows: .venv\Scripts\activate
pip install -r requirements.txt
python solve.py
```

На обычном ноутбуке прогон занимает 5–15 минут. В конце `solve.py` проверяет формат ответа и пишет, если что-то не так.

Данные берутся из `xcelerate-metrix-case/xcelerate-metrix-case/data/`. Чтобы взять их из другой папки:

```bash
python solve.py --data путь/к/data --out папка/для/ответа
```

## Повторяемость

Сиды и число потоков зафиксированы в `src/config.py`, версии библиотек — в `requirements.txt`. Мы запускали решение дважды, и оба раза файлы совпали байт в байт.

## Как проверяли качество

Эти скрипты для ответа не нужны:

```bash
python experiments/run_cv.py       # полная проверка: 5 фолдов по точкам, 10–25 мин
python experiments/cv_quick.py T   # быстрая, около 3 мин
```

Средняя ошибка на честной проверке — 1.62 раза. Для сравнения, у стартового решения 2.61 раза.

## Где что лежит

| Файл | Что внутри |
|---|---|
| `solve.py` | весь ответ одной командой |
| `src/cleaning.py` | чистка отгрузок: дубли, лишняя цифра в units, обнулённые и обрезанные units |
| `src/features.py` | признаки пары «точка × товар» по истории |
| `src/stage1.py` | модель на парах, которые уже продаются; её прогноз идёт в признаки |
| `src/collab.py` | разложение матрицы «точка × товар» и похожие товары |
| `src/modeling.py` | итоговая модель CatBoost, интервалы и риск, что партия не продастся |
| `src/categories.py` | категории точек для каждого товара |
| `src/planning.py` | план для ТП: что оставить, что поставить, куда не возить |
| `src/validate.py` | проверка формата ответа |

Если вы читаете копию из архива, весь код одним файлом лежит в `ALL_CODE.md`.
