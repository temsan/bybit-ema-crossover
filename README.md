# bybit-ema-crossover-py

Перенос стратегии TradingView `EMA Crossover` (Pine Script v5) на асинхронный Python:
загрузка минутных свечей BTCUSDT с Bybit, очистка данных, расчёт EMA 9/21, пересечения,
long-only бэктест с комиссиями, проскальзыванием и отчётом в консоль.

Запуск:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe solution.py
```

Требуется Python 3.11+.
