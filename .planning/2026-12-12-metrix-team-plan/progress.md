# Progress

## 2026-12-12 13:05
- Создан план, EDA (findings.md), ревью PLAN.md выдано в чат. Ничего не закоммичено.

## 2026-12-12 13:40
- PLAN.md ревизия 2; requirements.txt (версии закреплены, cooldown 7 дней); .venv на ПК-1; каркас src/ + solve.py.
- Слит коммит ПК-2 (af9e52a: Фазы 0–2, cleaning.py). Добавлен адаптер cleaning.pair_stats(d).
- Проверено: solve.py → val log_mae 0.9409 (= отчёт ПК-2); eda/verify_cleaning.py на Windows даёт те же цифры, что на Mac.

## 2026-12-12 ~14:20 (ветка ml)
- src/features.py (профиль точки, приоры SKU×тип/район/местность, kNN «похожие точки»), src/modeling.py (CatBoost MAE log1p на val + SimpleRule + cross_validate), experiments/run_cv.py.
- OOF 5-fold GroupKFold: baseline 0.959 → clean+seas 0.856 → simple rule 0.631 → CatBoost 0.512 (1.67×). Слабо: KA 0.82 (n=18), Корма 0.65. pred/fact 0.695 (медиана, для EV нужно среднее).
- CV 178 c при 1500 итераций — тюню скорость.

## 2026-12-12 13:45 (ветка ml, НЕ закоммичено — ждёт разрешения)
- Тюнинг: 1500 it / lr 0.03 / depth 6 лучше быстрых вариантов (600/0.06/d4 = 0.518). Оставлен.
- Добавлены признаки «постановки внутри истории» (9 514 пар, старые точки, первый завоз фев–авг 2026, таргет = среднее мес +1,+2): S1 0.5123 → 0.5112 (шум).
- KAAdjust (сети: 0.3·CB + 0.7·(prior + сдвиг KA)): KA 0.864 → 0.831, всё 0.5109 (1.667×).
- solve.py: 40 c, 2 прогона побайтно одинаковы, validate проходит. plan: new 450 строк = 43.6 млн ₸ (пока ранжирование бейзлайна ПК-2).

## 2026-12-12 14:30 (main = ml + biz)
- Сиды x5: OOF 0.5109 → 0.5095. Сырые квантили узкие (85%→49%, 95%→62%) → калибровка по OOF (src/calibration.json): cover85 0.844, cover95 0.949, Brier p_fail 0.163 (конст. 0.247), mean/fact 1.00 (честно, cross-half).
- Model.predict_quantiles / predict_mean / predict_risk; planning ПК-2 подхватил predict_quantiles автоматически.
- Слияние ml+biz в main без конфликтов; solve.py 347 c (было 40 c: многократные predict на 120k пар в коде ПК-2) — TODO кэш признаков/прогнозов.
- plan: new 450 строк = 44.7 млн ₸ (топ — сети), categories: 6 + KA на SKU.
