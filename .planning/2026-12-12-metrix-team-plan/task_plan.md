# Task Plan: Ревью PLAN.md и командный план кейса metrix на 2 ПК

## Goal
Команда сдаёт 4 файла + воспроизводимый код + pptx до 13.12 11:00, работая параллельно на двух ПК без конфликтов в git.

## Next Step
Если прервано: на ветке ml перезапустить `.venv/Scripts/python -X utf8 experiments/run_cv.py` (5 сидов + квантили, ~25 мин; пересоздаёт src/calibration.json). Затем проверить cover85/95, слить ml → main, 2× solve.py (diff=0), push, отдать ПК-2 цифры (OOF 1 seed 0.4996).

## Current Phase
Phase 3

## Phases

### Phase 1: Разбор кейса и ревью PLAN.md
- [x] Прочитать case.md, README.md, README.txt, starter.ipynb, PLAN.md
- [x] Проверить данные (findings.md)
- [x] Сформулировать замечания к PLAN.md
- **Status:** complete

### Phase 2: Распределение команды и интерфейсы
- [x] Подтвердить число людей и кто за каким ПК (2 ПК; ПК-2 сделал Фазы 0–2)
- [x] Зафиксировать контракты модулей (cleaning/predict/categories/planning)
- [x] Обновить PLAN.md (только по согласию пользователя)
- **Status:** complete

### Phase 3: Реализация (13:30–00:30)
- [x] Фазы 0–2 кейса (окружение, EDA, cleaning) — ПК-2
- [ ] ПК-1: модель прогноза, сабмит #1 (~17:00), #2 (~21:30)
- [ ] ПК-2: categories + planning + backtest do_not_sell, анализ «где ломается»
- **Status:** in_progress

### Phase 4: Проверка и воспроизводимость (07:30–09:00)
- [ ] validate.py, 2 прогона solve.py с diff = 0, сабмит #3
- **Status:** pending

### Phase 5: Сдача (09:00–11:00)
- [ ] method.md, pptx, репетиция, отправка до 11:00
- **Status:** pending

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Валидация GroupKFold по outlet_id на val | точки val и test не пересекаются |
| Финальная модель учится на val, история — признаки | перекос 0.3–0.45×, val = целевое распределение |
| KA: prior × оборот точки / медиана KA (без CatBoost) | 18 KA в val, перекоса нет; LOO 0.83→0.57, OOF 0.60 |
| Stage 1 (модель на истории) как признак | OOF 0.5122→0.5060 |
| Сокращённый набор признаков | OOF 0.5060→0.4996 |
| Окружение: обычный .venv + requirements.txt | Windows + возможно Mac; жюри запускает «на обычном ноутбуке» |

## Errors Encountered
| Error | Resolution |
|-------|------------|
| pandas нет в системном Python | EDA на stdlib; venv ставим в проекте |
