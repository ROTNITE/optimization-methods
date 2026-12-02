# Лабораторная работа №3: Размещение складов

Прасолов Василий Сергеевич, Б24-507; вариант 1, N=22, seed=10022.

Шесть кандидатов, восемь клиентов; `data_scale_*.json` — масштабные экземпляры. `opening.csv` — открытие и нагрузка; `big_m.csv` — сравнение формулировок; `scaling.csv` — масштабирование; `method_comparison.csv` — эвристика; графики в `results`. Задание со звёздочкой №6 — в `../stars`.

Базовый оптимум: **589 у.е.**. Полная постановка, единицы, сценарии и выводы в `report.pdf` / `report.md`.

Из корня архива после установки `requirements.txt`: `python run_all.py --lab 3`. Независимая проверка сохранённых артефактов: `python verify_artifacts.py`. Общие зависимости и модули расположены в родительской папке, не удаляйте их.

Состав: `run.py`, `data.json`, `report.pdf`, `report.md`, `results/solver.log`, `results/solution.csv`, `results/scenarios.csv`, `results/verification.json`, дополнительные таблицы и рисунки.
