"""
Nazwa modułu: projekt_trading_ml.py
Opis: Główny punkt uruchomienia projektu zaliczeniowego.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:19
"""

from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
# Dodajemy katalog projektu do sys.path, żeby importy działały także przy
# uruchamianiu pliku bezpośrednio z terminala.
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import DATASET_PATH
from train_two_stage_model import main as train_main


def main() -> None:
    """
    Uruchamia pełny pipeline projektu zaliczeniowego.

    Najpierw sprawdza obecność gotowego datasetu, a następnie uruchamia
    trening modeli i generowanie raportu.
    """
    print("=" * 80)
    print("PROJEKT ZALICZENIOWY - DWUETAPOWY MODEL ML DLA SYGNALOW INTRADAY NA WTI")
    print("=" * 80)
    print("")

    # Na starcie upewniamy się, że wejściowe dane istnieją, bo bez nich nie ma
    # sensu uruchamiać treningu ani generowania raportu.
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Brak datasetu: {DATASET_PATH}. "
            "Uruchom najpierw etykietowanie: python generate_labels.py"
        )

    print(f"Uzywam datasetu: {DATASET_PATH}")
    print("")

    # Główna logika projektu jest zamknięta w module treningowym, więc ten plik
    # pełni rolę prostego punktu wejścia.
    print("Uruchamiam trening i raportowanie...")
    train_main()


if __name__ == "__main__":
    main()
