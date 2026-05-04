"""
Nazwa modułu: walkforward.py
Opis: Generowanie okien walidacji walk-forward dla projektu zaliczeniowego.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:18
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class FoldWindow:
    """Przechowuje granice czasowe pojedynczego foldu walk-forward."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_folds(
    timestamps: pd.Series,
    *,
    in_sample_days: int,
    out_sample_days: int,
    step_days: int,
) -> list[FoldWindow]:
    """
    Tworzy kolejne okna treningowe i testowe dla walidacji walk-forward.

    Args:
        timestamps (pd.Series): Szereg czasowy dostępnych obserwacji.
        in_sample_days (int): Długość okna treningowego w dniach.
        out_sample_days (int): Długość okna testowego w dniach.
        step_days (int): O ile dni przesuwane jest całe okno.

    Returns:
        list[FoldWindow]: Lista kolejnych foldów walk-forward.
    """
    ordered_timestamps = pd.to_datetime(timestamps, utc=True).sort_values().reset_index(drop=True)
    start = ordered_timestamps.min().normalize()
    end = ordered_timestamps.max().normalize()
    folds: list[FoldWindow] = []
    cursor = start

    # Walidacja porusza się tylko do przodu w czasie, aby nie mieszać informacji
    # z przyszłości do okresów treningowych.
    while True:
        train_start = cursor
        train_end = train_start + pd.Timedelta(days=in_sample_days)
        test_start = train_end
        test_end = test_start + pd.Timedelta(days=out_sample_days)
        if test_end > end:
            break

        folds.append(
            FoldWindow(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        cursor = cursor + pd.Timedelta(days=step_days)

    return folds
