"""
Nazwa modułu: train_two_stage_model.py
Opis: Trening dwuetapowego modelu ML, walidacja walk-forward i raportowanie.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:35
"""

from __future__ import annotations

# Pozwala korzystac z adnotacji typow bez problemow z kolejnoscia definicji nazw.

import json
# Sluzy do zapisu podsumowan eksperymentu do plikow JSON.

import sys
# Umozliwia modyfikacje listy sciezek importu.

import warnings
# Pozwala kontrolowac i wyciszac wybrane ostrzezenia bibliotek.

from pathlib import Path
# `Path` sluzy do wygodnej pracy ze sciezkami plikow i katalogow.

import lightgbm as lgb
# LightGBM to glowny algorytm ML uzywany w projekcie.

import numpy as np
# `numpy` sluzy do obliczen numerycznych i pracy na tablicach.

import pandas as pd
# `pandas` sluzy do pracy z datasetem tabelarycznym.

import shap
# `shap` sluzy do interpretacji modelu i oceny waznosci cech.

from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
# Zestaw metryk potrzebnych do oceny jakosci klasyfikacji.

warnings.filterwarnings(
    "ignore",
    message="LightGBM binary classifier with TreeExplainer shap values output has changed to a list of ndarray",
    category=UserWarning,
)
# To ostrzezenie nie oznacza bledu w projekcie, dlatego jest wyciszane,
# aby wynik uruchomienia byl czytelniejszy podczas prezentacji.

CURRENT_DIR = Path(__file__).resolve().parent
# Katalog, w ktorym znajduje sie ten plik.

PROJECT_ROOT = CURRENT_DIR.parents[1]
# Katalog glowny repozytorium, potrzebny do importow lokalnych modulow projektu.

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
# Dodajemy biezacy katalog do sciezek importu, aby mozna bylo uruchamiac plik jako skrypt.

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# Dodajemy katalog repozytorium, aby dzialaly importy wspoldzielonych modulow.

from backtest import run_backtest
# Import uproszczonego backtestu uzywanego do ewaluacji decyzji modelu.

from benchmarks import BenchmarkSuite, run_benchmarks
# Import modułu z benchmarkami porównawczymi.

from config import (
    DATASET_PATH,
    DIRECTION_THRESHOLD,
    FEATURE_COLUMNS,
    IN_SAMPLE_DAYS,
    MIN_TEST_ROWS,
    MIN_TRAIN_ROWS,
    MODELS_DIR,
    OUT_SAMPLE_DAYS,
    REPORTS_DIR,
    STARTING_CAPITAL,
    STEP_DAYS,
    STOP_LOSS_ATR,
    SYMBOL,
    TAKE_PROFIT_ATR,
    TITLE,
    TRADE_THRESHOLD,
)
# Importujemy cala konfiguracje eksperymentu z osobnego pliku konfiguracyjnego.

from reporting import write_markdown_report
# Funkcja zapisujaca raport koncowy w formacie Markdown.

from walkforward import generate_folds
# Funkcja generujaca kolejne okna walidacji walk-forward.


def _build_lgbm_classifier() -> lgb.LGBMClassifier:
    """
    Tworzy bazową konfigurację klasyfikatora LightGBM.

    Returns:
        lgb.LGBMClassifier: Gotowy model klasyfikacyjny.
    """
    return lgb.LGBMClassifier(
        objective="binary",
        # Zadanie klasyfikacyjne jest binarne: TRADE vs HOLD albo BUY vs SELL.
        n_estimators=200,
        # Liczba drzew budowanych przez model.
        learning_rate=0.05,
        # Krok uczenia; nizszy learning rate zwykle poprawia stabilnosc.
        num_leaves=31,
        # Maksymalna zlozonosc pojedynczego drzewa.
        subsample=0.9,
        # Uzywa tylko czesci obserwacji w kazdym kroku, co pomaga ograniczac overfitting.
        colsample_bytree=0.9,
        # Uzywa tylko czesci cech w kazdym drzewie, co tez pomaga ograniczac overfitting.
        random_state=42,
        # Ustala powtarzalnosc wynikow.
        verbose=-1,
        # Wylacza zbedne logi LightGBM.
    )


def _compute_mean_abs_shap(
    model: lgb.LGBMClassifier,
    features: pd.DataFrame,
    sample_size: int = 200,
) -> pd.Series:
    """
    Oblicza średnie bezwzględne wartości SHAP dla próby danych.

    Args:
        model (lgb.LGBMClassifier): Wytrenowany model LightGBM.
        features (pd.DataFrame): Zbiór cech do objaśnienia.
        sample_size (int): Maksymalny rozmiar próby użytej do SHAP.

    Returns:
        pd.Series: Średnia bezwzględna wartość SHAP dla każdej cechy.
    """
    sample = features.sample(min(sample_size, len(features)), random_state=42)
    # Bierzemy losowa probe, aby obliczenia SHAP byly szybsze, ale nadal reprezentatywne.

    explainer = shap.TreeExplainer(model)
    # Tworzymy obiekt, ktory umie wyjasniac predykcje modelu drzewiastego.

    shap_values = explainer.shap_values(sample, check_additivity=False)
    # Liczymy wartosci SHAP dla probki danych.

    positive_class_values = shap_values[-1] if isinstance(shap_values, list) else shap_values
    # Dla klasyfikacji binarnej SHAP moze zwrocic liste; wybieramy wartosci dla klasy pozytywnej.

    mean_abs = np.abs(positive_class_values).mean(axis=0)
    # Srednia bezwzgledna wartosc SHAP pokazuje, jak silnie dana cecha wplywa na model globalnie.

    return pd.Series(mean_abs, index=sample.columns, dtype=float)
    # Zwracamy wynik jako Series z nazwami cech.


def _prepare_trade_predictions(
    trade_model: lgb.LGBMClassifier,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """
    Uczy model `TRADE/HOLD` i zwraca jego predykcje dla zbioru testowego.

    Args:
        trade_model (lgb.LGBMClassifier): Model do klasyfikacji `TRADE/HOLD`.
        train_df (pd.DataFrame): Dane treningowe.
        test_df (pd.DataFrame): Dane testowe.

    Returns:
        tuple[pd.Series, np.ndarray, np.ndarray]: Etykiety testowe, prawdopodobieństwa i klasy.
    """
    x_train = train_df[FEATURE_COLUMNS]
    # Wybieramy kolumny cech dla zbioru treningowego.

    x_test = test_df[FEATURE_COLUMNS]
    # Wybieramy te same cechy dla zbioru testowego.

    y_trade_train = train_df["trade_label"].astype(int)
    # Etykieta docelowa modelu TRADE/HOLD dla treningu.

    y_trade_test = test_df["trade_label"].astype(int)
    # Etykieta docelowa modelu TRADE/HOLD dla testu.

    trade_model.fit(x_train, y_trade_train)
    # Uczymy pierwszy model na danych treningowych.

    trade_prob = trade_model.predict_proba(x_test)[:, 1]
    # Pobieramy prawdopodobienstwo klasy pozytywnej, czyli `TRADE`.

    trade_pred = (trade_prob >= 0.5).astype(int)
    # Zamieniamy prawdopodobienstwo na konkretna klase 0/1.

    return y_trade_test, trade_prob, trade_pred
    # Zwracamy prawdziwe etykiety, prawdopodobienstwa i predykcje klas.


def _prepare_direction_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """
    Tworzy zbiory do klasyfikacji kierunku tylko dla obserwacji typu `TRADE`.

    Args:
        train_df (pd.DataFrame): Dane treningowe.
        test_df (pd.DataFrame): Dane testowe.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame] | None: Dane kierunkowe albo `None`,
        jeśli liczba obserwacji jest zbyt mała.
    """
    direction_train = train_df.loc[train_df["trade_label"] == 1].copy()
    # Dla modelu kierunku zostawiamy tylko te obserwacje, dla ktorych w ogole warto handlowac.

    direction_test = test_df.loc[test_df["trade_label"] == 1].copy()
    # To samo robimy dla zbioru testowego.

    if len(direction_train) < 200 or len(direction_test) < 50:
        return None
    # Jesli mamy zbyt malo obserwacji trade, fold jest za slaby do oceny modelu kierunkowego.

    return direction_train, direction_test
    # Zwracamy dane gotowe do drugiego etapu modelu.


def _summarize_fold_metrics(
    y_trade_test: pd.Series,
    trade_pred: np.ndarray,
    y_dir_test: pd.Series,
    direction_test_pred: np.ndarray,
    backtest,
    trade_model: lgb.LGBMClassifier,
    direction_model: lgb.LGBMClassifier,
    x_test: pd.DataFrame,
    x_dir_test: pd.DataFrame,
    benchmarks: BenchmarkSuite,
) -> dict:
    """
    Buduje komplet metryk dla pojedynczego foldu.

    Args:
        y_trade_test (pd.Series): Prawdziwe etykiety `TRADE/HOLD`.
        trade_pred (np.ndarray): Predykcje `TRADE/HOLD`.
        y_dir_test (pd.Series): Prawdziwe etykiety `BUY/SELL`.
        direction_test_pred (np.ndarray): Predykcje kierunku.
        backtest: Wynik funkcji `run_backtest`.
        trade_model (lgb.LGBMClassifier): Model `TRADE/HOLD`.
        direction_model (lgb.LGBMClassifier): Model `BUY/SELL`.
        x_test (pd.DataFrame): Cechy testowe dla `TRADE/HOLD`.
        x_dir_test (pd.DataFrame): Cechy testowe dla `BUY/SELL`.

    Returns:
        dict: Zestaw metryk i ważności cech dla jednego foldu.
    """
    return {
        "trade_hold_f1": float(f1_score(y_trade_test, trade_pred, zero_division=0)),
        # F1 dla decyzji TRADE/HOLD.
        "trade_hold_precision": float(precision_score(y_trade_test, trade_pred, zero_division=0)),
        # Precision dla TRADE/HOLD, czyli jak czesto sygnal trade jest trafny.
        "trade_hold_recall": float(recall_score(y_trade_test, trade_pred, zero_division=0)),
        # Recall dla TRADE/HOLD, czyli jak duzo prawdziwych okazji model znajduje.
        "trade_hold_balanced_accuracy": float(balanced_accuracy_score(y_trade_test, trade_pred)),
        # Balanced accuracy ogranicza problem nierownowagi klas.
        "buy_sell_f1": float(f1_score(y_dir_test, direction_test_pred, zero_division=0)),
        # F1 dla decyzji BUY/SELL.
        "buy_sell_precision": float(precision_score(y_dir_test, direction_test_pred, zero_division=0)),
        # Precision dla modelu kierunkowego.
        "buy_sell_recall": float(recall_score(y_dir_test, direction_test_pred, zero_division=0)),
        # Recall dla modelu kierunkowego.
        "buy_sell_balanced_accuracy": float(balanced_accuracy_score(y_dir_test, direction_test_pred)),
        # Balanced accuracy dla modelu BUY/SELL.
        "profit_factor": float(backtest.profit_factor),
        # Profit factor z uproszczonego backtestu.
        "net_profit_usd": float(backtest.net_profit_usd),
        # Laczny wynik backtestu na tym foldzie.
        "max_drawdown_pct": float(backtest.max_drawdown_pct),
        # Maksymalne obsuniecie kapitalu.
        "trade_count": int(backtest.trade_count),
        # Liczba transakcji wykonanych w backtescie.
        "trade_importance": trade_model.booster_.feature_importance(importance_type="gain"),
        # Waznosc cech dla modelu TRADE/HOLD wedlug gain importance.
        "direction_importance": direction_model.booster_.feature_importance(importance_type="gain"),
        # Waznosc cech dla modelu BUY/SELL wedlug gain importance.
        "trade_shap": _compute_mean_abs_shap(trade_model, x_test),
        # Globalny wplyw cech na pierwszy model wedlug SHAP.
        "direction_shap": _compute_mean_abs_shap(direction_model, x_dir_test),
        # Globalny wplyw cech na drugi model wedlug SHAP.
        "bm_random_trade_count": int(benchmarks.random_signal.trade_count),
        "bm_random_win_rate": float(benchmarks.random_signal.win_rate),
        "bm_random_net_profit_usd": float(benchmarks.random_signal.net_profit_usd),
        "bm_random_profit_factor": float(benchmarks.random_signal.profit_factor),
        "bm_random_max_drawdown_pct": float(benchmarks.random_signal.max_drawdown_pct),
        "bm_buyhold_net_profit_usd": float(benchmarks.buy_and_hold.net_profit_usd),
        "bm_buyhold_max_drawdown_pct": float(benchmarks.buy_and_hold.max_drawdown_pct),
        "bm_nofilter_trade_count": int(benchmarks.no_filter.trade_count),
        "bm_nofilter_win_rate": float(benchmarks.no_filter.win_rate),
        "bm_nofilter_net_profit_usd": float(benchmarks.no_filter.net_profit_usd),
        "bm_nofilter_profit_factor": float(benchmarks.no_filter.profit_factor),
        "bm_nofilter_max_drawdown_pct": float(benchmarks.no_filter.max_drawdown_pct),
    }


def _train_fold(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict | None:
    """
    Trenuje oba etapy modelu na jednym foldzie walk-forward.

    Args:
        train_df (pd.DataFrame): Dane treningowe dla bieżącego foldu.
        test_df (pd.DataFrame): Dane testowe dla bieżącego foldu.

    Returns:
        dict | None: Wyniki foldu albo `None`, jeśli danych jest zbyt mało.
    """
    if len(train_df) < MIN_TRAIN_ROWS or len(test_df) < MIN_TEST_ROWS:
        return None
    # Jesli fold jest za maly, pomijamy go, aby nie trenowac modelu na zbyt ubogich danych.

    trade_model = _build_lgbm_classifier()
    # Tworzymy model pierwszego etapu.

    y_trade_test, trade_prob, trade_pred = _prepare_trade_predictions(trade_model, train_df, test_df)
    # Uczymy pierwszy model i pobieramy jego wyniki dla zbioru testowego.

    direction_frames = _prepare_direction_frames(train_df, test_df)
    # Przygotowujemy dane dla drugiego etapu.

    if direction_frames is None:
        return None
    # Jesli nie ma wystarczajaco wielu obserwacji TRADE, fold jest pomijany.

    direction_train, direction_test = direction_frames
    # Rozpakowujemy zbiory dla modelu kierunkowego.

    x_dir_train = direction_train[FEATURE_COLUMNS]
    # Cechy treningowe dla modelu BUY/SELL.

    x_dir_test = direction_test[FEATURE_COLUMNS]
    # Cechy testowe dla modelu BUY/SELL.

    y_dir_train = (direction_train["direction_label"].astype(int) == 1).astype(int)
    # Etykieta kierunkowa dla treningu: 1 dla BUY, 0 dla SELL.

    y_dir_test = (direction_test["direction_label"].astype(int) == 1).astype(int)
    # Etykieta kierunkowa dla testu.

    direction_model = _build_lgbm_classifier()
    # Tworzymy model drugiego etapu.

    direction_model.fit(x_dir_train, y_dir_train)
    # Uczymy model BUY/SELL.

    x_test = test_df[FEATURE_COLUMNS]
    # Pelne cechy testowe potrzebne do zbudowania ramki do backtestu.

    direction_prob = direction_model.predict_proba(x_test)[:, 1]
    # Szacujemy prawdopodobienstwo klasy BUY dla wszystkich obserwacji testowych.

    direction_pred = np.where(direction_prob >= 0.5, 1, -1)
    # Zamieniamy prawdopodobienstwo na decyzje BUY albo SELL.

    direction_confidence = np.maximum(direction_prob, 1.0 - direction_prob)
    # Pewnosc modelu to wieksze z dwoch prawdopodobienstw: BUY albo SELL.

    eval_frame = test_df.copy()
    # Tworzymy osobna ramke do backtestu, aby nie modyfikowac oryginalnych danych.

    eval_frame["trade_probability"] = trade_prob
    # Dopisujemy prawdopodobienstwo klasy TRADE.

    eval_frame["trade_prediction"] = trade_pred
    # Dopisujemy decyzje modelu TRADE/HOLD.

    eval_frame["direction_probability_buy"] = direction_prob
    # Dopisujemy prawdopodobienstwo klasy BUY.

    eval_frame["direction_confidence"] = direction_confidence
    # Dopisujemy poziom pewnosci decyzji kierunkowej.

    eval_frame["direction_prediction"] = direction_pred
    # Dopisujemy konkretna decyzje BUY albo SELL.

    backtest = run_backtest(
        eval_frame,
        trade_threshold=TRADE_THRESHOLD,
        direction_threshold=DIRECTION_THRESHOLD,
        stop_loss_atr=STOP_LOSS_ATR,
        take_profit_atr=TAKE_PROFIT_ATR,
        starting_capital=STARTING_CAPITAL,
    )
    # Uruchamiamy uproszczony backtest na predykcjach obu modeli.

    fold_benchmarks = run_benchmarks(
        eval_frame=eval_frame,
        test_df=test_df,
        trade_threshold=TRADE_THRESHOLD,
        direction_threshold=DIRECTION_THRESHOLD,
        stop_loss_atr=STOP_LOSS_ATR,
        take_profit_atr=TAKE_PROFIT_ATR,
        starting_capital=STARTING_CAPITAL,
    )
    # Obliczamy trzy benchmarki porównawcze dla bieżącego foldu.

    direction_test_pred = (direction_model.predict_proba(x_dir_test)[:, 1] >= 0.5).astype(int)
    # Liczymy predykcje kierunku tylko dla faktycznych sytuacji TRADE, aby policzyc metryki klasyfikacyjne.

    return _summarize_fold_metrics(
        y_trade_test=y_trade_test,
        trade_pred=trade_pred,
        y_dir_test=y_dir_test,
        direction_test_pred=direction_test_pred,
        backtest=backtest,
        trade_model=trade_model,
        direction_model=direction_model,
        x_test=x_test,
        x_dir_test=x_dir_test,
        benchmarks=fold_benchmarks,
    )
    # Zwracamy komplet metryk, waznosci cech i podsumowan SHAP dla foldu.


def _build_summary(
    data: pd.DataFrame,
    results_df: pd.DataFrame,
    trade_importance_sum: pd.Series,
    direction_importance_sum: pd.Series,
    trade_shap_sum: pd.Series,
    direction_shap_sum: pd.Series,
) -> tuple[dict, dict]:
    """
    Buduje podsumowanie eksperymentu i pełne podsumowanie SHAP.

    Args:
        data (pd.DataFrame): Pełny dataset projektu.
        results_df (pd.DataFrame): Wyniki wszystkich poprawnych foldów.
        trade_importance_sum (pd.Series): Sumy gain importance dla `TRADE/HOLD`.
        direction_importance_sum (pd.Series): Sumy gain importance dla `BUY/SELL`.
        trade_shap_sum (pd.Series): Sumy SHAP dla `TRADE/HOLD`.
        direction_shap_sum (pd.Series): Sumy SHAP dla `BUY/SELL`.

    Returns:
        tuple[dict, dict]: Słownik `summary` i słownik `shap_summary`.
    """
    trade_top = trade_importance_sum.sort_values(ascending=False).head(10)
    # Bierzemy 10 najwazniejszych cech wedlug gain importance dla pierwszego modelu.

    direction_top = direction_importance_sum.sort_values(ascending=False).head(10)
    # Bierzemy 10 najwazniejszych cech wedlug gain importance dla drugiego modelu.

    trade_shap_top = trade_shap_sum.sort_values(ascending=False).head(10)
    # Bierzemy 10 najmocniejszych cech wedlug SHAP dla modelu TRADE/HOLD.

    direction_shap_top = direction_shap_sum.sort_values(ascending=False).head(10)
    # Bierzemy 10 najmocniejszych cech wedlug SHAP dla modelu BUY/SELL.

    summary = {
        "title": TITLE,
        # Tytul projektu.
        "symbol": SYMBOL,
        # Symbol instrumentu.
        "dataset_path": str(DATASET_PATH),
        # Lokalizacja datasetu treningowego.
        "dataset_rows": int(len(data)),
        # Liczba wszystkich rekordow.
        "dataset_start": str(data["timestamp"].min().date()),
        # Poczatkowa data w datasecie.
        "dataset_end": str(data["timestamp"].max().date()),
        # Koncowa data w datasecie.
        "feature_count": len(FEATURE_COLUMNS),
        # Liczba cech wejsciowych.
        "fold_count": int(len(results_df)),
        # Liczba poprawnie policzonych foldow.
        "starting_capital": STARTING_CAPITAL,
        # Kapital poczatkowy backtestu.
        "trade_threshold": TRADE_THRESHOLD,
        # Prog dla modelu TRADE/HOLD.
        "direction_threshold": DIRECTION_THRESHOLD,
        # Prog dla modelu kierunkowego.
        "stop_loss_atr": STOP_LOSS_ATR,
        # Mnoznik ATR dla stop lossa.
        "take_profit_atr": TAKE_PROFIT_ATR,
        # Mnoznik ATR dla take profitu.
        "mean_trade_hold_f1": float(results_df["trade_hold_f1"].mean()),
        # Sredni F1 dla modelu TRADE/HOLD.
        "mean_trade_hold_precision": float(results_df["trade_hold_precision"].mean()),
        # Sredni precision dla modelu TRADE/HOLD.
        "mean_trade_hold_recall": float(results_df["trade_hold_recall"].mean()),
        # Sredni recall dla modelu TRADE/HOLD.
        "mean_trade_hold_balanced_accuracy": float(results_df["trade_hold_balanced_accuracy"].mean()),
        # Srednia balanced accuracy dla modelu TRADE/HOLD.
        "mean_buy_sell_f1": float(results_df["buy_sell_f1"].mean()),
        # Sredni F1 dla modelu BUY/SELL.
        "mean_buy_sell_precision": float(results_df["buy_sell_precision"].mean()),
        # Sredni precision dla modelu BUY/SELL.
        "mean_buy_sell_recall": float(results_df["buy_sell_recall"].mean()),
        # Sredni recall dla modelu BUY/SELL.
        "mean_buy_sell_balanced_accuracy": float(results_df["buy_sell_balanced_accuracy"].mean()),
        # Srednia balanced accuracy dla modelu BUY/SELL.
        "mean_profit_factor": float(results_df["profit_factor"].replace([np.inf, -np.inf], np.nan).fillna(0.0).mean()),
        # Sredni profit factor z backtestu.
        "mean_net_profit_usd": float(results_df["net_profit_usd"].mean()),
        # Sredni wynik finansowy backtestu.
        "mean_max_drawdown_pct": float(results_df["max_drawdown_pct"].mean()),
        # Srednie maksymalne obsuniecie kapitalu.
        "mean_trade_count": float(results_df["trade_count"].mean()),
        # Srednia liczba transakcji na fold.
        "top_trade_features": [(str(idx), float(val)) for idx, val in trade_top.items()],
        # Top 10 cech dla pierwszego modelu wedlug gain importance.
        "top_direction_features": [(str(idx), float(val)) for idx, val in direction_top.items()],
        # Top 10 cech dla drugiego modelu wedlug gain importance.
        "top_trade_shap_features": [(str(idx), float(val)) for idx, val in trade_shap_top.items()],
        # Top 10 cech dla pierwszego modelu wedlug SHAP.
        "top_direction_shap_features": [(str(idx), float(val)) for idx, val in direction_shap_top.items()],
        # Top 10 cech dla drugiego modelu wedlug SHAP.
        "mean_bm_random_trade_count": float(results_df["bm_random_trade_count"].mean()),
        "mean_bm_random_win_rate": float(results_df["bm_random_win_rate"].mean()),
        "mean_bm_random_net_profit_usd": float(results_df["bm_random_net_profit_usd"].mean()),
        "mean_bm_random_profit_factor": float(
            results_df["bm_random_profit_factor"].replace([np.inf, -np.inf], np.nan).fillna(0.0).mean()
        ),
        "mean_bm_random_max_drawdown_pct": float(results_df["bm_random_max_drawdown_pct"].mean()),
        "mean_bm_buyhold_net_profit_usd": float(results_df["bm_buyhold_net_profit_usd"].mean()),
        "mean_bm_buyhold_max_drawdown_pct": float(results_df["bm_buyhold_max_drawdown_pct"].mean()),
        "mean_bm_nofilter_trade_count": float(results_df["bm_nofilter_trade_count"].mean()),
        "mean_bm_nofilter_win_rate": float(results_df["bm_nofilter_win_rate"].mean()),
        "mean_bm_nofilter_net_profit_usd": float(results_df["bm_nofilter_net_profit_usd"].mean()),
        "mean_bm_nofilter_profit_factor": float(
            results_df["bm_nofilter_profit_factor"].replace([np.inf, -np.inf], np.nan).fillna(0.0).mean()
        ),
        "mean_bm_nofilter_max_drawdown_pct": float(results_df["bm_nofilter_max_drawdown_pct"].mean()),
    }

    shap_summary = {
        "trade_hold": [(str(idx), float(val)) for idx, val in trade_shap_sum.sort_values(ascending=False).items()],
        # Pelna lista cech dla modelu TRADE/HOLD wedlug SHAP.
        "buy_sell": [(str(idx), float(val)) for idx, val in direction_shap_sum.sort_values(ascending=False).items()],
        # Pelna lista cech dla modelu BUY/SELL wedlug SHAP.
    }

    return summary, shap_summary
    # Zwracamy dwa slowniki: glowny raport i pelne podsumowanie SHAP.


def _save_outputs(results_df: pd.DataFrame, summary: dict, shap_summary: dict) -> None:
    """
    Zapisuje artefakty treningu do katalogu `reports`.

    Args:
        results_df (pd.DataFrame): Wyniki poszczególnych foldów.
        summary (dict): Główne podsumowanie eksperymentu.
        shap_summary (dict): Pełne podsumowanie SHAP.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Tworzymy katalog raportow, jesli jeszcze nie istnieje.

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Tworzymy katalog artefaktow, nawet jesli w tej wersji projektu jest uzywany symbolicznie.

    results_path = REPORTS_DIR / "fold_results.csv"
    # Sciezka do pliku z wynikami poszczegolnych foldow.

    summary_path = REPORTS_DIR / "summary.json"
    # Sciezka do glownych agregatow eksperymentu.

    shap_path = REPORTS_DIR / "shap_summary.json"
    # Sciezka do szczegolowego podsumowania SHAP.

    report_path = REPORTS_DIR / "ml_report.md"
    # Sciezka do raportu Markdown.

    results_df.to_csv(results_path, index=False)
    # Zapisujemy wyniki foldow do CSV.

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Zapisujemy glowny summary do JSON.

    shap_path.write_text(json.dumps(shap_summary, indent=2), encoding="utf-8")
    # Zapisujemy osobny plik z wynikami SHAP.

    write_markdown_report(summary, fold_results=results_df, output_path=report_path)
    # Generujemy raport koncowy dla czlowieka.

    print(f"Saved fold results to: {results_path}")
    # Informacja o zapisie wynikow foldow.

    print(f"Saved summary to: {summary_path}")
    # Informacja o zapisie summary.

    print(f"Saved SHAP summary to: {shap_path}")
    # Informacja o zapisie SHAP.

    print(f"Saved report to: {report_path}")
    # Informacja o zapisie raportu Markdown.

    print(json.dumps(summary, indent=2))
    # Wypisujemy summary na koncu uruchomienia, aby bylo widoczne w konsoli.


def _validate_dataset_columns(data: pd.DataFrame) -> None:
    """
    Sprawdza, czy dataset zawiera wszystkie kolumny potrzebne do treningu.

    Args:
        data (pd.DataFrame): Wczytany dataset z parquet.
    """
    required_columns = set(FEATURE_COLUMNS) | {"timestamp", "trade_label", "direction_label", "session_cutoff"}
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise RuntimeError(
            "Dataset nie ma wymaganych kolumn: "
            + ", ".join(missing_columns)
            + ". Sprawdz plik parquet w katalogu data/."
        )


def main() -> None:
    """
    Uruchamia pełny trening dwuetapowego modelu oraz generuje raport końcowy.
    """
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Brak datasetu: {DATASET_PATH}. Projekt zaklada gotowy plik parquet w katalogu data/."
        )

    data = pd.read_parquet(DATASET_PATH).sort_values("timestamp").reset_index(drop=True)
    # Wczytujemy dataset i porzadkujemy go rosnaco po czasie.

    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    # Upewniamy sie, ze glowny timestamp ma poprawny typ czasowy.

    data["session_cutoff"] = pd.to_datetime(data["session_cutoff"], utc=True)
    # Upewniamy sie, ze cutoff sesji tez ma poprawny typ czasowy.

    _validate_dataset_columns(data)
    # Przerywamy wczesniej, jesli dataset nie pasuje do oczekiwanego formatu.

    folds = generate_folds(
        data["timestamp"],
        in_sample_days=IN_SAMPLE_DAYS,
        out_sample_days=OUT_SAMPLE_DAYS,
        step_days=STEP_DAYS,
    )
    # Tworzymy liste foldow walk-forward na podstawie zakresu dat.

    results: list[dict] = []
    # Tu bedziemy zbierac wyniki kolejnych foldow.

    trade_importance_sum = pd.Series(0.0, index=FEATURE_COLUMNS, dtype=float)
    # Suma waznosci cech dla modelu TRADE/HOLD.

    direction_importance_sum = pd.Series(0.0, index=FEATURE_COLUMNS, dtype=float)
    # Suma waznosci cech dla modelu BUY/SELL.

    trade_shap_sum = pd.Series(0.0, index=FEATURE_COLUMNS, dtype=float)
    # Suma wartosci SHAP dla modelu TRADE/HOLD.

    direction_shap_sum = pd.Series(0.0, index=FEATURE_COLUMNS, dtype=float)
    # Suma wartosci SHAP dla modelu BUY/SELL.

    for index, fold in enumerate(folds):
        # Iterujemy po wszystkich wygenerowanych foldach.

        train_df = data.loc[(data["timestamp"] >= fold.train_start) & (data["timestamp"] < fold.train_end)].copy()
        # Wycinamy okres treningowy dla aktualnego foldu.

        test_df = data.loc[(data["timestamp"] >= fold.test_start) & (data["timestamp"] < fold.test_end)].copy()
        # Wycinamy okres testowy dla aktualnego foldu.

        fold_result = _train_fold(train_df, test_df)
        # Trenujemy oba modele na jednym foldzie i zbieramy metryki.

        if fold_result is None:
            continue
        # Jesli fold zostal odrzucony z powodu zbyt malej liczby danych, przechodzimy dalej.

        trade_importance_sum += pd.Series(fold_result.pop("trade_importance"), index=FEATURE_COLUMNS, dtype=float)
        # Dodajemy waznosci cech pierwszego modelu do sumy globalnej.

        direction_importance_sum += pd.Series(
            fold_result.pop("direction_importance"),
            index=FEATURE_COLUMNS,
            dtype=float,
        )
        # Dodajemy waznosci cech drugiego modelu do sumy globalnej.

        trade_shap_sum += fold_result.pop("trade_shap")
        # Dodajemy wartosci SHAP pierwszego modelu do sumy globalnej.

        direction_shap_sum += fold_result.pop("direction_shap")
        # Dodajemy wartosci SHAP drugiego modelu do sumy globalnej.

        results.append(
            {
                "fold": index,
                # Numer foldu.
                "train_start": str(fold.train_start.date()),
                # Data poczatku treningu.
                "train_end": str(fold.train_end.date()),
                # Data konca treningu.
                "test_start": str(fold.test_start.date()),
                # Data poczatku testu.
                "test_end": str(fold.test_end.date()),
                # Data konca testu.
                **fold_result,
                # Wszystkie pozostale metryki policzone na foldzie.
            }
        )
        # Dodajemy gotowy rekord z wynikiem jednego foldu do listy wynikow.

    results_df = pd.DataFrame(results)
    # Zamieniamy liste slownikow na DataFrame do dalszej agregacji.

    if results_df.empty:
        raise RuntimeError("Brak poprawnych foldow do treningu. Sprawdz dataset lub konfiguracje.")
    # Jesli nic nie zostalo policzone, przerywamy dzialanie z czytelnym komunikatem.

    summary, shap_summary = _build_summary(
        data=data,
        results_df=results_df,
        trade_importance_sum=trade_importance_sum,
        direction_importance_sum=direction_importance_sum,
        trade_shap_sum=trade_shap_sum,
        direction_shap_sum=direction_shap_sum,
    )
    # Budujemy koncowe agregaty eksperymentu.

    _save_outputs(results_df, summary, shap_summary)
    # Zapisujemy wszystkie artefakty projektu do plikow.


if __name__ == "__main__":
    main()
# Pozwala uruchamiac ten plik bezposrednio z wiersza polecen.
