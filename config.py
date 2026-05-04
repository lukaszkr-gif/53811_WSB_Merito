"""
Nazwa modułu: config.py
Opis: Konfiguracja eksperymentu dla projektu zaliczeniowego.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:29
"""

from __future__ import annotations

# Pozwala uzywac adnotacji typow w bardziej elastyczny sposob.

from pathlib import Path

# `Path` sluzy do wygodnego budowania sciezek do katalogow i plikow.


PROJECT_DIR = Path(__file__).resolve().parent
# Katalog, w ktorym znajduje sie ten plik i caly projekt zaliczeniowy.

DATA_DIR = PROJECT_DIR / "data"
# Katalog przechowujacy dane wejsciowe do projektu.

REPORTS_DIR = PROJECT_DIR / "reports"
# Katalog, do ktorego zapisywane sa raporty koncowe.

MODELS_DIR = PROJECT_DIR / "artifacts"
# Katalog na dodatkowe artefakty modelu i pomocnicze pliki wynikowe.

BASE_DATASET_PATH = DATA_DIR / "wti_base_dataset.parquet"
# Plik parquet z danymi OHLC + cechy, bez etykiet (wejscie do generate_labels.py).

DATASET_PATH = DATA_DIR / "wti_intraday_dataset.parquet"
# Glowny plik parquet z przygotowanym datasetem do treningu (generowany przez generate_labels.py).

LABELER_MIN_MOVE_ATR = 1.0
# Minimalny ruch ceny (w jednostkach ATR) wymagany do przypisania etykiety TRADE.

LABELER_DOMINANCE_ATR = 0.0
# Minimalna przewaga jednego kierunku nad drugim (0.0 = brak wymogu dominacji).

LABELER_MAX_ADVERSE_EXCURSION_ATR = 1.0
# Maksymalny ruch przeciwny (w ATR) dopuszczalny przed osiagnieciem bariery docelowej.

SYMBOL = "WTICO_USD"
# Symbol instrumentu finansowego wykorzystywanego w projekcie.

TIMEFRAME = "M15"
# Interwal czasowy swiec: 15 minut.

TITLE = "Dwuetapowy model ML do sygnalow intraday na WTI"
# Tytul eksperymentu wykorzystywany w raportach.

DATA_START = "2021-01-04"
# Data poczatkowa zakresu danych wykorzystanych w projekcie.

DATA_END = "2026-04-07"
# Data koncowa zakresu danych wykorzystanych w projekcie.

IN_SAMPLE_DAYS = 365
# Dlugosc okna treningowego walk-forward w dniach.

OUT_SAMPLE_DAYS = 60
# Dlugosc okna testowego walk-forward w dniach.

STEP_DAYS = 30
# O ile dni przesuwane jest cale okno walk-forward.

MIN_TRAIN_ROWS = 1500
# Minimalna liczba rekordow potrzebna, aby trenowac model na foldzie.

MIN_TEST_ROWS = 250
# Minimalna liczba rekordow potrzebna, aby ocenic fold testowy.

TRADE_THRESHOLD = 0.60
# Minimalne prawdopodobienstwo klasy `TRADE`, aby rozwazyc otwarcie pozycji.

DIRECTION_THRESHOLD = 0.55
# Minimalna pewnosc modelu kierunkowego `BUY/SELL`.

STOP_LOSS_ATR = 2.5
# Odleglosc stop lossa liczona jako wielokrotnosc ATR.

TAKE_PROFIT_ATR = 2.0
# Odleglosc take profitu liczona jako wielokrotnosc ATR.

STARTING_CAPITAL = 1500.0
# Kapital poczatkowy wykorzystywany w backtescie.

# Zestaw cech odpowiada kolumnom zapisanym w gotowym parquetcie z katalogu data/.
FEATURE_COLUMNS = [
    "ret_1",
    "ret_4",
    "ret_16",
    "ret_64",
    "ret_96",
    "ret_384",
    "ret_1_lag1",
    "ret_1_lag3",
    "ret_1_lag5",
    "ret_1_lag10",
    "atr_ratio_14_50",
    "realized_vol_10d",
    "realized_vol_20d",
    "vol_regime",
    "rsi_14",
    "bb_width",
    "bb_pct_b",
    "high_low_ratio",
    "close_vs_high",
    "spread_abs",
    "spread_vs_atr",
    "ema_slope_20",
    "ema_slope_50",
    "ema_slope_200",
    "price_vs_ema_20",
    "price_vs_ema_50",
    "price_vs_ema_200",
    "ema_20_50_cross",
    "ema_50_200_cross",
    "ema_20_200_cross",
    "adx_14",
    "di_plus_14",
    "di_minus_14",
    "macd_hist",
    "macd_hist_lag1",
    "rsi_14_lag1",
    "stoch_k_14",
    "cci_20",
    "hh_count_20",
    "ll_count_20",
    "donchian_upper_pct",
    "donchian_lower_pct",
    "volume_ratio",
    "volume_trend",
    "ret_1_h4",
    "rsi_14_h4",
    "adx_14_h4",
    "atr_ratio_14_50_h4",
    "ema_slope_50_h4",
    "price_vs_ema_200_h4",
    "macd_hist_h4",
    "ret_1_h1",
    "rsi_14_h1",
    "adx_14_h1",
    "atr_ratio_14_50_h1",
    "ema_slope_50_h1",
    "price_vs_ema_200_h1",
    "macd_hist_h1",
    "ret_1_d",
    "rsi_14_d",
    "adx_14_d",
    "ema_slope_50_d",
    "price_vs_ema_200_d",
    "yield_2y",
    "yield_10y",
    "yield_10y_change_1d",
    "yield_10y_change_1w",
    "cpi_actual",
    "cpi_expected",
    "pce_actual",
    "pce_expected",
    "high_yield_spread",
    "high_yield_spread_change",
    "dxy_close",
    "dxy_change_1d",
    "vix_close",
    "vix_change_1d",
    "rvx_close",
    "rvx_change_1d",
    "rvx_change_5d",
    "rvx_ema_5d",
    "rvx_vix_ratio",
    "session_progress",
    "minutes_to_session_close_norm",
    "hour_of_day_sin",
    "hour_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_monday",
    "is_friday",
]

# Te kolumny musza byc zawsze obecne w datasecie, bo sa potrzebne
# do treningu, backtestu albo budowy etykiet.
REQUIRED_COLUMNS = [
    "timestamp",  # Znacznik czasu obserwacji.
    "open",  # Cena otwarcia swiecy.
    "high",  # Najwyzsza cena w ramach swiecy.
    "low",  # Najnizsza cena w ramach swiecy.
    "close",  # Cena zamkniecia swiecy.
    "atr_normalized",  # Znormalizowany ATR potrzebny do budowy SL i TP.
    "session_cutoff",  # Czas wymuszonego zamkniecia pozycji w backtescie.
    "trade_label",  # Etykieta docelowa dla modelu `TRADE/HOLD`.
    "direction_label",  # Etykieta docelowa dla modelu `BUY/SELL`.
]
