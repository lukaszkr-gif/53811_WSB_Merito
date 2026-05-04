"""
Nazwa modułu: backtest.py
Opis: Uproszczony backtest intraday dla projektu zaliczeniowego.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:14
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    """Przechowuje najwazniejsze metryki pojedynczego backtestu."""

    # Liczba zamkniętych transakcji, czyli ile razy model faktycznie wszedł w rynek.
    trade_count: int
    # Odsetek transakcji zakończonych zyskiem.
    win_rate: float
    # Suma wszystkich zysków i strat wyrażona w punktach/cenie.
    net_profit_usd: float
    # Stosunek zysków do strat, używany do oceny jakości strategii.
    profit_factor: float
    # Największe obsunięcie kapitału od lokalnego szczytu.
    max_drawdown_pct: float


def _calculate_exit_levels(
    direction: int,
    entry_price: float,
    atr_value: float,
    stop_loss_atr: float,
    take_profit_atr: float,
) -> tuple[float, float]:
    """
    Wyznacza poziomy stop loss i take profit dla nowej pozycji.

    Args:
        direction (int): Kierunek pozycji. `1` oznacza BUY, `-1` oznacza SELL.
        entry_price (float): Cena otwarcia pozycji.
        atr_value (float): Wartość ATR używana jako jednostka odległości.
        stop_loss_atr (float): Mnożnik ATR dla stop lossa.
        take_profit_atr (float): Mnożnik ATR dla take profitu.

    Returns:
        tuple[float, float]: Para `(stop_price, target_price)`.
    """
    # Pozycja długa zarabia na wzroście ceny, a krótka na jej spadku.
    if direction == 1:
        stop_price = entry_price - stop_loss_atr * atr_value
        target_price = entry_price + take_profit_atr * atr_value
    else:
        stop_price = entry_price + stop_loss_atr * atr_value
        target_price = entry_price - take_profit_atr * atr_value
    return stop_price, target_price


def _find_exit_price(
    data: pd.DataFrame,
    start_idx: int,
    direction: int,
    stop_price: float,
    target_price: float,
    session_cutoff: pd.Timestamp,
    default_exit_price: float,
) -> float:
    """
    Szuka ceny zamknięcia pozycji w kolejnych świecach.

    Args:
        data (pd.DataFrame): Dane wejściowe posortowane po czasie.
        start_idx (int): Indeks świecy, od której pozycja jest już aktywna.
        direction (int): Kierunek pozycji. `1` oznacza BUY, `-1` oznacza SELL.
        stop_price (float): Poziom stop lossa.
        target_price (float): Poziom take profitu.
        session_cutoff (pd.Timestamp): Czas wymuszonego zamknięcia pozycji.
        default_exit_price (float): Cena wyjścia używana, jeśli nie zostanie spełniony
            wcześniej warunek SL, TP lub cutoffu.

    Returns:
        float: Cena zamknięcia pozycji.
    """
    # Zakładamy, że pozycja na starcie nie ma jeszcze wymuszonego wyjścia.
    exit_price = default_exit_price

    for future_idx in range(start_idx, len(data)):
        candle = data.iloc[future_idx]
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])
        timestamp = pd.Timestamp(candle["timestamp"])

        # Kolejność warunków jest ważna, bo definiuje prosty model symulacji:
        # najpierw sprawdzamy ochronę kapitału, a dopiero potem zamknięcie sesji.
        if direction == 1 and low <= stop_price:
            exit_price = stop_price
            break
        if direction == 1 and high >= target_price:
            exit_price = target_price
            break
        if direction == -1 and high >= stop_price:
            exit_price = stop_price
            break
        if direction == -1 and low <= target_price:
            exit_price = target_price
            break
        if timestamp >= session_cutoff:
            exit_price = close
            break

    return exit_price


def _calculate_profit(entry_price: float, exit_price: float, direction: int) -> float:
    """
    Oblicza wynik pojedynczej transakcji.

    Args:
        entry_price (float): Cena wejścia.
        exit_price (float): Cena wyjścia.
        direction (int): Kierunek pozycji. `1` oznacza BUY, `-1` oznacza SELL.

    Returns:
        float: Wynik transakcji w punktach cenowych.
    """
    # W zależności od kierunku wynik liczymy odwrotnie, bo SELL zarabia na spadku.
    return (exit_price - entry_price) if direction == 1 else (entry_price - exit_price)


def run_backtest(
    frame: pd.DataFrame,
    *,
    trade_threshold: float,
    direction_threshold: float,
    stop_loss_atr: float,
    take_profit_atr: float,
    starting_capital: float,
) -> BacktestMetrics:
    """
    Uruchamia uproszczony backtest intraday na danych z predykcjami modelu.

    Args:
        frame (pd.DataFrame): Dane świecowe wraz z kolumnami predykcji modelu.
        trade_threshold (float): Minimalny próg dla klasy `TRADE`.
        direction_threshold (float): Minimalna pewność modelu kierunkowego.
        stop_loss_atr (float): Mnożnik ATR używany do stop lossa.
        take_profit_atr (float): Mnożnik ATR używany do take profitu.
        starting_capital (float): Kapitał początkowy symulacji.

    Returns:
        BacktestMetrics: Podsumowanie wyników backtestu.
    """
    # Dane muszą być uporządkowane czasowo, inaczej logika wejścia i wyjścia byłaby losowa.
    data = frame.sort_values("timestamp").reset_index(drop=True).copy()
    pnl_values: list[float] = []

    # Strategia wchodzi na otwarciu następnej świecy, więc ostatni wiersz nie ma już
    # "kolejnego" open i nie może wygenerować pełnej transakcji.
    for idx in range(len(data) - 1):
        row = data.iloc[idx]
        next_row = data.iloc[idx + 1]

        # Najpierw odrzucamy słabe sygnały, żeby nie otwierać transakcji przy niskiej pewności.
        trade_probability = float(row["trade_probability"])
        direction_confidence = float(row["direction_confidence"])
        if trade_probability < trade_threshold or direction_confidence < direction_threshold:
            continue

        # Kierunek pochodzi z modelu, ale wejście liczymy dopiero na open następnej świecy.
        direction = int(row["direction_prediction"])
        entry_price = float(next_row["open"])
        # ATR jest tu miarą lokalnej zmienności i służy do ustawienia poziomów SL/TP.
        atr_value = float(row["atr_normalized"])
        if not np.isfinite(entry_price) or not np.isfinite(atr_value) or atr_value <= 0:
            continue

        # Poziomy wyjścia są budowane symetrycznie względem ceny wejścia i zmienności rynku.
        stop_price, target_price = _calculate_exit_levels(
            direction=direction,
            entry_price=entry_price,
            atr_value=atr_value,
            stop_loss_atr=stop_loss_atr,
            take_profit_atr=take_profit_atr,
        )

        # Szukamy pierwszego momentu, w którym pozycja zamyka się przez SL, TP albo koniec sesji.
        exit_price = _find_exit_price(
            data=data,
            start_idx=idx + 1,
            direction=direction,
            stop_price=stop_price,
            target_price=target_price,
            session_cutoff=pd.Timestamp(row["session_cutoff"]),
            default_exit_price=float(next_row["close"]),
        )

        pnl_values.append(_calculate_profit(entry_price, exit_price, direction))

    # Brak transakcji oznacza brak sensownych danych do policzenia metryk.
    if not pnl_values:
        return BacktestMetrics(0, 0.0, 0.0, 0.0, 0.0)

    pnl_array = np.asarray(pnl_values, dtype=float)
    # Oddzielamy zyski od strat, aby policzyć profit factor w klasyczny sposób.
    gains = pnl_array[pnl_array > 0].sum()
    losses = -pnl_array[pnl_array < 0].sum()
    profit_factor = float(gains / losses) if losses > 0 else float("inf")

    # Krzywa kapitału pokazuje, jak saldo zmienia się po kolejnych transakcjach.
    equity_curve = starting_capital + np.cumsum(pnl_array)
    # Obsunięcie liczymy względem dotychczasowego maksimum equity.
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = np.where(running_peak > 0, (running_peak - equity_curve) / running_peak, 0.0)
    max_drawdown_pct = float(np.max(drawdowns)) if drawdowns.size else 0.0

    return BacktestMetrics(
        trade_count=int(len(pnl_array)),
        win_rate=float((pnl_array > 0).mean()),
        net_profit_usd=float(pnl_array.sum()),
        profit_factor=profit_factor,
        max_drawdown_pct=max_drawdown_pct,
    )
