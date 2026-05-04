"""
Nazwa modułu: benchmarks.py
Opis: Benchmarki porównawcze dla oceny dwuetapowego modelu ML.
Autor: Kryj Lukasz
Data utworzenia: 2026-05-01
Data i godzina modyfikacji: 2026-05-04 09:55
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest import BacktestMetrics, run_backtest


@dataclass
class BenchmarkSuite:
    """Przechowuje wyniki trzech benchmarków dla jednego foldu."""

    random_signal: BacktestMetrics
    buy_and_hold: BacktestMetrics
    no_filter: BacktestMetrics


def _random_signal_metrics(
    eval_frame: pd.DataFrame,
    trade_threshold: float,
    direction_threshold: float,
    stop_loss_atr: float,
    take_profit_atr: float,
    starting_capital: float,
    n_trials: int,
    seed: int,
) -> BacktestMetrics:
    """
    Uruchamia backtest ze losowymi kierunkami transakcji i uśrednia wyniki.

    Wejścia do handlu pozostają takie same jak w modelu (te same progi
    trade_probability i direction_confidence), ale kierunek BUY/SELL jest
    losowany niezależnie od modelu. To izoluje wartość samego modelu
    kierunkowego.
    """
    rng = np.random.default_rng(seed)
    results: list[BacktestMetrics] = []

    # Najpierw liczymy bazę porównawczą przy tym samym filtrze wejścia,
    # ale z przypadkową stroną transakcji BUY/SELL.
    for _ in range(n_trials):
        frame = eval_frame.copy()
        frame["direction_prediction"] = rng.choice([1, -1], size=len(frame))
        m = run_backtest(
            frame,
            trade_threshold=trade_threshold,
            direction_threshold=direction_threshold,
            stop_loss_atr=stop_loss_atr,
            take_profit_atr=take_profit_atr,
            starting_capital=starting_capital,
        )
        results.append(m)

    if not results:
        return BacktestMetrics(0, 0.0, 0.0, 0.0, 0.0)

    # Uśredniamy wiele losowań, żeby wynik był stabilniejszy niż pojedyncza próbka.
    finite_pf = [r.profit_factor for r in results if np.isfinite(r.profit_factor)]
    return BacktestMetrics(
        trade_count=int(round(np.mean([r.trade_count for r in results]))),
        win_rate=float(np.mean([r.win_rate for r in results])),
        net_profit_usd=float(np.mean([r.net_profit_usd for r in results])),
        profit_factor=float(np.mean(finite_pf)) if finite_pf else float("inf"),
        max_drawdown_pct=float(np.mean([r.max_drawdown_pct for r in results])),
    )


def _buyhold_metrics(test_df: pd.DataFrame, starting_capital: float) -> BacktestMetrics:
    """
    Oblicza wynik pasywnej strategii buy-and-hold dla okresu testowego.

    Symuluje zakup instrumentu na pierwszej świecy i sprzedaż na ostatniej.
    Wynik jest skalowany do kapitału początkowego, aby był porównywalny
    z wynikami backtestu modelu.
    """
    closes = test_df.sort_values("timestamp")["close"].to_numpy(dtype=float)
    if len(closes) < 2:
        return BacktestMetrics(0, 0.0, 0.0, 0.0, 0.0)

    # Jeśli pierwszy kurs jest niepoprawny, nie próbujemy sztucznie ratować wyniku.
    first_close = closes[0]
    if first_close <= 0:
        return BacktestMetrics(0, 0.0, 0.0, 0.0, 0.0)

    net_profit = (closes[-1] - first_close) / first_close * starting_capital

    running_peak = np.maximum.accumulate(closes)
    drawdowns = np.where(running_peak > 0, (running_peak - closes) / running_peak, 0.0)
    max_drawdown_pct = float(np.max(drawdowns))

    return BacktestMetrics(
        trade_count=1,
        win_rate=1.0 if net_profit > 0 else 0.0,
        net_profit_usd=float(net_profit),
        profit_factor=float("inf") if net_profit > 0 else 0.0,
        max_drawdown_pct=max_drawdown_pct,
    )


def _no_filter_metrics(
    eval_frame: pd.DataFrame,
    stop_loss_atr: float,
    take_profit_atr: float,
    starting_capital: float,
) -> BacktestMetrics:
    """
    Uruchamia backtest bez jakiejkolwiek selekcji sygnałów.

    Handluje na każdej świecy okresu testowego, używając kierunku z modelu
    kierunkowego. Pokazuje, czy etap TRADE/HOLD wnosi wartość: jeśli model
    bez filtra wypada gorzej, filtr jest uzasadniony.
    """
    # Zostawiamy kierunek modelu bez zmian, ale wyłączamy filtr TRADE/HOLD.
    frame = eval_frame.copy()
    frame["trade_probability"] = 1.0
    frame["direction_confidence"] = 1.0
    return run_backtest(
        frame,
        trade_threshold=0.0,
        direction_threshold=0.0,
        stop_loss_atr=stop_loss_atr,
        take_profit_atr=take_profit_atr,
        starting_capital=starting_capital,
    )


def run_benchmarks(
    eval_frame: pd.DataFrame,
    test_df: pd.DataFrame,
    trade_threshold: float,
    direction_threshold: float,
    stop_loss_atr: float,
    take_profit_atr: float,
    starting_capital: float,
    n_trials: int = 50,
    seed: int = 42,
) -> BenchmarkSuite:
    """
    Oblicza trzy benchmarki dla jednego foldu walk-forward.

    Args:
        eval_frame: Ramka z predykcjami obu modeli (wyjście z _train_fold).
        test_df: Surowe dane testowe (OHLC + kolumny wymagane przez dataset).
        trade_threshold: Próg dla modelu TRADE/HOLD.
        direction_threshold: Próg pewności modelu kierunkowego.
        stop_loss_atr: Mnożnik ATR dla stop lossa.
        take_profit_atr: Mnożnik ATR dla take profitu.
        starting_capital: Kapitał początkowy symulacji.
        n_trials: Liczba losowań dla benchmarku losowego sygnału.
        seed: Ziarno losowości dla powtarzalności wyników.

    Returns:
        BenchmarkSuite z wynikami wszystkich trzech benchmarków.
    """
    return BenchmarkSuite(
        random_signal=_random_signal_metrics(
            eval_frame=eval_frame,
            trade_threshold=trade_threshold,
            direction_threshold=direction_threshold,
            stop_loss_atr=stop_loss_atr,
            take_profit_atr=take_profit_atr,
            starting_capital=starting_capital,
            n_trials=n_trials,
            seed=seed,
        ),
        buy_and_hold=_buyhold_metrics(
            test_df=test_df,
            starting_capital=starting_capital,
        ),
        no_filter=_no_filter_metrics(
            eval_frame=eval_frame,
            stop_loss_atr=stop_loss_atr,
            take_profit_atr=take_profit_atr,
            starting_capital=starting_capital,
        ),
    )
