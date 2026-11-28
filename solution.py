"""Перенос стратегии TradingView «EMA Crossover» (Pine Script v5) на Python.

Что делает скрипт:
1. Асинхронно забирает последние 1000 минутных свечей BTCUSDT (spot) с Bybit.
2. Чистит ответ биржи: порядок, дубли, битые цены и бары, незакрытая свеча.
3. Считает EMA 9 и 21 на pandas/numpy по правилам ta.ema из Pine.
4. Ищет пересечения (ta.crossover / ta.crossunder) на закрытии бара.
5. Прогоняет long-only бэктест: вход и выход по open следующего бара, комиссии, проскальзывание.
6. Печатает очистку, сделки и сводку.

Запуск: python solution.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field

import aiohttp
import numpy as np
import pandas as pd

BYBIT_KLINE_URL = "https://api.bybit.com/v5/market/kline"
SYMBOL = "BTCUSDT"
CATEGORY = "spot"
INTERVAL = "1"  # 1 минута
LIMIT = 1000  # последние 1000 минутных свечей, пагинация в задании не требуется
BAR_MS = 60_000

FAST_LEN = 9
SLOW_LEN = 21

NOTIONAL_USDT = 1_000.0  # фиксированный размер входа
FEE_ENTRY = 0.001  # 0.1% на вход
FEE_EXIT = 0.0018  # 0.18% на выход
SLIPPAGE_LIMIT = 0.005  # 0.5% между сигнальным close и фактическим open

COLUMNS = ["start", "open", "high", "low", "close", "volume", "turnover"]


# --------------------------------------------------------------------------- данные


@dataclass
class CleanReport:
    """Что именно вычищено из ответа биржи. Печатается в конце запуска."""

    received: int = 0
    duplicates: int = 0
    bad_prices: int = 0
    bad_ohlc: int = 0
    unclosed: int = 0
    gaps: int = 0
    kept: int = 0
    details: list[str] = field(default_factory=list)


async def fetch_klines(session: aiohttp.ClientSession, limit: int = LIMIT) -> list[list[str]]:
    """Один асинхронный запрос к публичному REST Bybit. Ошибки биржи — исключением."""
    params = {
        "category": CATEGORY,
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "limit": str(limit),
    }
    async with session.get(BYBIT_KLINE_URL, params=params, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        resp.raise_for_status()
        payload = await resp.json()

    if payload.get("retCode") != 0:
        raise RuntimeError(f"Bybit error {payload.get('retCode')}: {payload.get('retMsg')}")

    rows = payload["result"]["list"]
    if not rows:
        raise RuntimeError("Bybit вернул пустой список свечей")
    return rows


def clean_klines(rows: list[list[str]], now_ms: int) -> tuple[pd.DataFrame, CleanReport]:
    """Приводит ответ биржи к аккуратному DataFrame, годному для расчёта сигналов.

    Каждый шаг закрывает конкретную особенность ответа Bybit, причины в комментариях.
    """
    report = CleanReport(received=len(rows))

    df = pd.DataFrame(rows, columns=COLUMNS)

    # 1. Bybit отдаёт свечи от новых к старым. Для EMA нужен строгий порядок по времени.
    df["start"] = df["start"].astype("int64")
    df = df.sort_values("start", kind="mergesort").reset_index(drop=True)

    # 2. Числовые типы: строки из JSON приводим один раз, чтобы дальше не ловить TypeError.
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Битые цены: NaN, нули, отрицательные. Такая свеча ломает EMA и делит на ноль.
    priced = df[["open", "high", "low", "close"]]
    bad_price_mask = priced.isna().any(axis=1) | (priced <= 0).any(axis=1)
    report.bad_prices = int(bad_price_mask.sum())
    df = df[~bad_price_mask].reset_index(drop=True)

    # 4. Нарушение логики бара: high < low, high ниже max(open, close), low выше min(open, close).
    #    На споте такие бары не встречаются, но задание просит обработать, поэтому проверяем строго.
    ohlc_bad = (
        (df["high"] < df["low"])
        | (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
    )
    report.bad_ohlc = int(ohlc_bad.sum())
    df = df[~ohlc_bad].reset_index(drop=True)

    # 5. Дубли по времени начала — только после валидации. Если дедуплицировать раньше, keep="first"
    #    выбирает между записями, часть которых может быть битой: первая копия окажется с нулевой ценой
    #    и уйдёт на шаге 3, а вторая, нормальная, к тому моменту уже будет отброшена как дубль.
    #    Порядок «сначала проверка, потом дедуп» сохраняет валидную копию бара.
    before = len(df)
    df = df.drop_duplicates(subset="start", keep="first").reset_index(drop=True)
    report.duplicates = before - len(df)

    # 6. Последняя свеча ещё формируется: её минута не закрыта. TradingView на закрытом баре
    #    и на живом показывает разные значения, поэтому незакрытый бар выбрасываем.
    unclosed_mask = df["start"] + BAR_MS > now_ms
    report.unclosed = int(unclosed_mask.sum())
    df = df[~unclosed_mask].reset_index(drop=True)

    # 7. Пропуски минут. Bybit не отдаёт бары без сделок, поэтому дыры возможны.
    #    Интерполяцию сознательно не делаю: дорисованная цена создаёт бары, которых на бирже не было,
    #    и расхождение с TradingView становится невозможно объяснить. Пропуски считаю и печатаю.
    diffs = df["start"].diff().dropna()
    report.gaps = int((diffs > BAR_MS).sum())

    report.kept = len(df)
    report.details = [
        f"период: {to_utc(df['start'].iloc[0])} — {to_utc(df['start'].iloc[-1] + BAR_MS)}",
        f"шаг между свечами: {int(diffs.median()) if not diffs.empty else BAR_MS} мс",
    ]
    return df, report


# --------------------------------------------------------------------------- индикаторы


def pine_ema(values: pd.Series, length: int) -> pd.Series:
    """EMA по правилам Pine Script ta.ema.

    Pine инициализирует серию SMA первых `length` значений и дальше идёт рекурсией
    alpha = 2 / (length + 1). Именно из-за стартового SMA первые бары отличаются от
    EMA, посчитанной с нуля на первом значении, поэтому реализация повторяет Pine.

    Реализация векторизованная: массив выделяется один раз, рекурсия считается
    в C-коде pandas через ewm(adjust=False). Сложность O(n) по времени и памяти.
    Питоновский цикл по барам здесь не нужен: на 1-2 млн свечей он даёт тот же
    результат, но в разы медленнее за счёт интерпретатора на каждом шаге.
    """
    alpha = 2.0 / (length + 1)
    series = values.astype("float64").copy()

    if len(series) < length:
        return pd.Series(np.nan, index=values.index, dtype="float64")

    # Затравка: первые length-1 значений неопределены, на length-1 стоит SMA.
    # ewm с adjust=False продолжает рекурсию от этой точки, ровно как ta.ema.
    seed = float(np.mean(series.to_numpy()[:length]))
    series.iloc[: length - 1] = np.nan
    series.iloc[length - 1] = seed
    return series.ewm(alpha=alpha, adjust=False).mean()


def add_signals(df: pd.DataFrame, fast_len: int = FAST_LEN, slow_len: int = SLOW_LEN) -> pd.DataFrame:
    """Добавляет EMA и флаги пересечений.

    ta.crossover(a, b) = a[1] < b[1] and a > b
    ta.crossunder(a, b) = a[1] > b[1] and a < b
    Сравнения строгие: равенство значений не считается пересечением, как и в Pine.
    """
    df = df.copy()
    df["ema_fast"] = pine_ema(df["close"], fast_len)
    df["ema_slow"] = pine_ema(df["close"], slow_len)

    prev_fast = df["ema_fast"].shift(1)
    prev_slow = df["ema_slow"].shift(1)
    valid = df["ema_fast"].notna() & df["ema_slow"].notna() & prev_fast.notna() & prev_slow.notna()

    df["buy"] = valid & (prev_fast < prev_slow) & (df["ema_fast"] > df["ema_slow"])
    df["sell"] = valid & (prev_fast > prev_slow) & (df["ema_fast"] < df["ema_slow"])
    return df


# --------------------------------------------------------------------------- бэктест


@dataclass
class Trade:
    entry_time: int
    entry_price: float
    exit_time: int
    exit_price: float
    pnl_pct: float
    pnl_usdt: float
    slippage: bool
    forced: bool


def run_backtest(df: pd.DataFrame) -> tuple[list[Trade], int, int]:
    """Long-only прогон: сигнал на закрытии бара T, сделка по open бара T+1.

    Возвращает сделки и количество сигналов, которые не удалось исполнить
    (сигнал на последнем баре, когда следующего бара ещё нет).
    """
    trades: list[Trade] = []
    in_position = False
    entry_price = 0.0
    entry_time = 0
    entry_slippage = False
    skipped = 0

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    starts = df["start"].to_numpy()
    buys = df["buy"].to_numpy()
    sells = df["sell"].to_numpy()

    def slippage_flag(signal_close: float, fill_price: float) -> bool:
        """Расхождение фактической цены с сигнальной больше 0.5% — повод предупредить."""
        return abs(fill_price - signal_close) / signal_close > SLIPPAGE_LIMIT

    for i in range(len(df)):
        if i + 1 >= len(df):
            # Сигнал на последнем закрытом баре: исполнять его уже не на чем.
            if buys[i] and not in_position:
                skipped += 1
            break

        fill_price = float(opens[i + 1])
        signal_close = float(closes[i])

        if buys[i] and not in_position:
            # Вход на open следующего бара. Сигнальная цена — close бара, где возникло пересечение.
            entry_price = fill_price
            entry_time = int(starts[i + 1])
            entry_slippage = slippage_flag(signal_close, fill_price)
            in_position = True

        elif sells[i] and in_position:
            gross_exit = (NOTIONAL_USDT / entry_price) * fill_price
            exit_fee = gross_exit * FEE_EXIT
            entry_fee = NOTIONAL_USDT * FEE_ENTRY
            net = gross_exit - exit_fee - (NOTIONAL_USDT + entry_fee)
            trades.append(
                Trade(
                    entry_time=entry_time,
                    entry_price=entry_price,
                    exit_time=int(starts[i + 1]),
                    exit_price=fill_price,
                    pnl_pct=net / (NOTIONAL_USDT + entry_fee) * 100,
                    pnl_usdt=net,
                    slippage=entry_slippage or slippage_flag(signal_close, fill_price),
                    forced=False,
                )
            )
            in_position = False
            entry_price = 0.0
            entry_slippage = False

    # Открытая позиция на конце данных: закрываем принудительно по последней цене.
    if in_position:
        last_price = float(closes[-1])
        gross_exit = (NOTIONAL_USDT / entry_price) * last_price
        exit_fee = gross_exit * FEE_EXIT
        entry_fee = NOTIONAL_USDT * FEE_ENTRY
        net = gross_exit - exit_fee - (NOTIONAL_USDT + entry_fee)
        trades.append(
            Trade(
                entry_time=entry_time,
                entry_price=entry_price,
                exit_time=int(starts[-1] + BAR_MS),
                exit_price=last_price,
                pnl_pct=net / (NOTIONAL_USDT + entry_fee) * 100,
                pnl_usdt=net,
                slippage=entry_slippage,
                forced=True,
            )
        )

    return trades, skipped, 0


# --------------------------------------------------------------------------- вывод


def to_utc(ms: int) -> str:
    return f"{pd.to_datetime(ms, unit='ms', utc=True):%Y-%m-%d %H:%M} UTC"


def print_clean_report(report: CleanReport) -> None:
    print("=" * 78)
    print("ОЧИСТКА ДАННЫХ")
    print("=" * 78)
    print(f"получено свечей от Bybit: {report.received}")
    print(f"дубликатов удалено: {report.duplicates}")
    print(f"битых цен (нули, отрицательные, NaN): {report.bad_prices}")
    print(f"битых баров (high < low, несогласованный OHLC): {report.bad_ohlc}")
    print(f"незакрытая текущая свеча отброшена: {report.unclosed}")
    print(f"пропусков минут (не заполнялись): {report.gaps}")
    print(f"осталось свечей в расчёте: {report.kept}")
    for line in report.details:
        print(f"  {line}")


def print_signals(df: pd.DataFrame) -> None:
    buys = int(df["buy"].sum())
    sells = int(df["sell"].sum())
    print("=" * 78)
    print("СИГНАЛЫ")
    print("=" * 78)
    print(f"EMA {FAST_LEN}/{SLOW_LEN}, баров: {len(df)}, пересечений вверх: {buys}, вниз: {sells}")


def print_trades(trades: list[Trade], skipped: int) -> None:
    print("=" * 78)
    print("СДЕЛКИ")
    print("=" * 78)
    if not trades:
        print("сделок нет")
    for n, t in enumerate(trades, start=1):
        flags = []
        if t.slippage:
            flags.append("проскальзывание > 0.5%")
        if t.forced:
            flags.append("закрыта принудительно")
        tail = f"  [{', '.join(flags)}]" if flags else ""
        print(
            f"#{n}  вход {to_utc(t.entry_time)} по {t.entry_price:.2f}  "
            f"выход {to_utc(t.exit_time)} по {t.exit_price:.2f}  "
            f"PnL {t.pnl_usdt:+.2f} USDT ({t.pnl_pct:+.3f}%){tail}"
        )
    if skipped:
        print(f"сигналов без исполнения (последний бар): {skipped}")


def print_summary(trades: list[Trade]) -> None:
    print("=" * 78)
    print("ИТОГО")
    print("=" * 78)
    total = len(trades)
    if total == 0:
        print("сделок нет, статистика пустая")
        return
    wins = sum(1 for t in trades if t.pnl_usdt > 0)
    total_pnl = sum(t.pnl_usdt for t in trades)
    print(f"сделок: {total}")
    print(f"прибыльных: {wins} ({wins / total * 100:.1f}%)")
    print(f"чистый PnL: {total_pnl:+.2f} USDT ({total_pnl / NOTIONAL_USDT * 100:+.3f}% на вложенные 1000)")
    print(f"комиссии учтены: вход {FEE_ENTRY * 100:.2f}%, выход {FEE_EXIT * 100:.2f}%")


# --------------------------------------------------------------------------- запуск


def now_ms() -> int:
    return int(time.time() * 1000)


async def load_data() -> tuple[pd.DataFrame, CleanReport]:
    async with aiohttp.ClientSession() as session:
        rows = await fetch_klines(session)
    return clean_klines(rows, now_ms())


async def main() -> int:
    try:
        df, report = await load_data()
    except Exception as exc:  # сеть, лимиты биржи, неожиданный формат ответа
        print(f"Не удалось получить данные: {exc}", file=sys.stderr)
        return 1

    print_clean_report(report)
    if df.empty:
        print("После очистки не осталось свечей, считать нечего.", file=sys.stderr)
        return 1

    df = add_signals(df)
    print_signals(df)

    trades, skipped, _ = run_backtest(df)
    print_trades(trades, skipped)
    print_summary(trades)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(asyncio.run(main()))
