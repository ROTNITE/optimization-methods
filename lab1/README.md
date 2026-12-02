# Лабораторная работа №1: План выпуска продукции на станках

Прасолов Василий Сергеевич, Б24-507; вариант 1, N=22, seed=10022.

Пять продуктов, четыре станка. `data.json` содержит нормы, маржу, запасы и спрос. `results/shadow_prices.csv` — теневые цены; `algorithm_comparison.csv` — сравнение методов; `production.png` и `shadow_prices.png` — графики. Задание со звёздочкой №10 — в `../stars`.

Базовый оптимум: **1832,333333 тыс. руб.**. Полная постановка, единицы, сценарии и выводы в `report.pdf` / `report.md`.

Из корня архива после установки `requirements.txt`: `python run_all.py --lab 1`. Независимая проверка сохранённых артефактов: `python verify_artifacts.py`. Общие зависимости и модули расположены в родительской папке, не удаляйте их.

Состав: `run.py`, `data.json`, `report.pdf`, `report.md`, `results/solver.log`, `results/solution.csv`, `results/scenarios.csv`, `results/verification.json`, дополнительные таблицы и рисунки.
