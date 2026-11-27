"""Перенос стратегии TradingView «EMA Crossover» (Pine Script v5) на Python.

Этап 1: асинхронная загрузка минутных свечей BTCUSDT с Bybit и очистка данных.

Запуск: python solution.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field

import aiohttp
import pandas as pd

BYBIT_KLINE_URL = "https://api.bybit.com/v5/market/kline"
SYMBOL = "BTCUSDT"
CATEGORY = "spot"
INTERVAL = "1"  # 1 минута
LIMIT = 1000  # последние 1000 минутных свечей, пагинация в задании не требуется
BAR_MS = 60_000

COLUMNS = ["start", "open", "high", "low", "close", "volume", "turnover"]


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

    Каждый шаг нужен из-за конкретной особенности ответа Bybit, шаги и причины в комментариях.
    """
    report = CleanReport(received=len(rows))

    df = pd.DataFrame(rows, columns=COLUMNS)

    # 1. Bybit отдаёт свечи от новых к старым. Для расчёта EMA нужен строгий порядок по времени.
    df["start"] = df["start"].astype("int64")
    df = df.sort_values("start", kind="mergesort").reset_index(drop=True)

    # 2. Дубли по времени начала. На пагинации они появляются регулярно, здесь их быть не должно,
    #    но оставляю защиту: берём первое вхождение, данные в дублях идентичны.
    before = len(df)
    df = df.drop_duplicates(subset="start", keep="first").reset_index(drop=True)
    report.duplicates = before - len(df)

    # 3. Числовые типы. Строки из JSON приводим один раз, чтобы дальше не ловить TypeError.
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 4. Битые цены: NaN, нули и отрицательные значения. Такая свеча ломает EMA и делит на ноль.
    priced = df[["open", "high", "low", "close"]]
    bad_price_mask = priced.isna().any(axis=1) | (priced <= 0).any(axis=1)
    report.bad_prices = int(bad_price_mask.sum())
    df = df[~bad_price_mask].reset_index(drop=True)

    # 5. Нарушение логики бара: high < low, а также high ниже max(open, close) или low выше min(open, close).
    #    На споте такие бары не встречаются, но в задании просят обработать, поэтому проверяем строго.
    ohlc_bad = (
        (df["high"] < df["low"])
        | (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
    )
    report.bad_ohlc = int(ohlc_bad.sum())
    df = df[~ohlc_bad].reset_index(drop=True)

    # 6. Последняя свеча ещё формируется: её минута не закрыта. TradingView на закрытом баре
    #    и на живом показывает разные значения, поэтому незакрытый бар выбрасываем.
    #    Критерий: время начала + длина бара больше текущего времени.
    unclosed_mask = df["start"] + BAR_MS > now_ms
    report.unclosed = int(unclosed_mask.sum())
    df = df[~unclosed_mask].reset_index(drop=True)

    # 7. Пропуски минут. Bybit не отдаёт бары, в которых не было сделок, поэтому дыры возможны.
    #    Интерполяцию сознательно не делаю: дорисовка цены создаёт бары, которых не было на бирже,
    #    и расхождение с TradingView становится невозможно объяснить. Пропуски только считаю и печатаю.
    diffs = df["start"].diff().dropna()
    report.gaps = int((diffs > BAR_MS).sum())

    report.kept = len(df)
    report.details = [
        f"период: {pd.to_datetime(df['start'].iloc[0], unit='ms', utc=True):%Y-%m-%d %H:%M} — "
        f"{pd.to_datetime(df['start'].iloc[-1] + BAR_MS, unit='ms', utc=True):%Y-%m-%d %H:%M} UTC",
        f"шаг между свечами: {int(diffs.median()) if not diffs.empty else BAR_MS} мс",
    ]
    return df, report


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
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
