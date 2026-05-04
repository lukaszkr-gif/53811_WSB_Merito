"""
Nazwa modułu: generate_labels.py
Opis: Generowanie etykiet triple-barrier dla datasetu WTI.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-05-04 09:55
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

AITRADE_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(AITRADE_ROOT))

from shared.ml.trading.labeler import TripleBarrierLabeler  # noqa: E402

import config  # noqa: E402


def main() -> None:
    """Generuje gotowy dataset z etykietami do dalszego treningu."""
    if not config.BASE_DATASET_PATH.exists():
        # Bez danych bazowych nie da się odtworzyć etapu etykietowania.
        print(f"Blad: plik bazowy nie istnieje: {config.BASE_DATASET_PATH}")
        sys.exit(1)

    # Wczytujemy wejściowy parquet z OHLC, cechami i kolumnami czasowymi.
    print(f"Wczytywanie datasetu bazowego: {config.BASE_DATASET_PATH}")
    df = pd.read_parquet(config.BASE_DATASET_PATH)
    print(f"  Zaladowano {len(df):,} rekordow, {len(df.columns)} kolumn")

    # Labeler triple-barrier zamienia surowe obserwacje w sygnały trade/direction.
    print("Uruchamianie etykietowania triple-barrier...")
    labeler = TripleBarrierLabeler(
        min_move_atr=config.LABELER_MIN_MOVE_ATR,
        dominance_atr=config.LABELER_DOMINANCE_ATR,
        max_adverse_excursion_atr=config.LABELER_MAX_ADVERSE_EXCURSION_ATR,
        horizon_mode="session_end",
        manifest_root=AITRADE_ROOT,
    )

    labeled_df, stats = labeler.label(df, symbol=config.SYMBOL)

    # Krótki podgląd statystyk pozwala szybko ocenić balans klas po etykietowaniu.
    buy = stats["buy_count"]
    sell = stats["sell_count"]
    hold = stats["hold_count"]
    total = stats["rows_valid"]
    print(f"  BUY:  {buy:,} ({100 * buy / total:.1f}%)")
    print(f"  SELL: {sell:,} ({100 * sell / total:.1f}%)")
    print(f"  HOLD: {hold:,} ({100 * hold / total:.1f}%)")

    # Zapisujemy tylko kolumny potrzebne później w treningu i backteście.
    output_cols = (
        ["timestamp", "open", "high", "low", "close", "atr_normalized", "session_cutoff",
         "trade_label", "direction_label"]
        + config.FEATURE_COLUMNS
    )
    output_df = labeled_df[output_cols]

    # Gotowy dataset trafia do katalogu data/, żeby kolejny etap nie musiał
    # ponownie liczyć etykiet.
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_df.to_parquet(config.DATASET_PATH, index=False)
    print(f"Zapisano dataset do: {config.DATASET_PATH}")
    print(f"  {len(output_df):,} rekordow, {len(output_df.columns)} kolumn")


if __name__ == "__main__":
    main()
