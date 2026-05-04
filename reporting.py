"""
Nazwa modułu: reporting.py
Opis: Generowanie raportu Markdown dla projektu zaliczeniowego.
Autor: Kryj Lukasz
Data utworzenia: 2026-04-12
Data i godzina modyfikacji: 2026-04-12 16:20
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _safe_table(frame: pd.DataFrame) -> str:
    """
    Zamienia DataFrame na tabelę Markdown z bezpiecznym fallbackiem.

    Args:
        frame (pd.DataFrame): Dane do zapisania w formie tabeli.

    Returns:
        str: Tabela Markdown albo tekstowa reprezentacja danych.
    """
    # Najpierw probujemy wygodnej tabeli Markdown, a dopiero w razie problemu
    # przechodzimy do prostego bloku tekstowego.
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```text\n" + frame.to_string(index=False) + "\n```"


def _append_feature_block(lines: list[str], title: str, items: list[tuple[str, float]]) -> None:
    """
    Dodaje do raportu blok z listą najważniejszych cech.

    Args:
        lines (list[str]): Budowana lista linii raportu.
        title (str): Tytuł sekcji.
        items (list[tuple[str, float]]): Lista par `(nazwa_cechy, wartość)`.
    """
    # Kazdy blok ma ten sam schemat: tytul, lista cech i pusty wiersz po sekcji.
    lines.append(title)
    for name, value in items:
        lines.append(f"- `{name}`: `{value:.6f}`")
    lines.append("")


def write_markdown_report(summary: dict, fold_results: pd.DataFrame, output_path: Path) -> None:
    """
    Generuje końcowy raport Markdown dla projektu.

    Args:
        summary (dict): Agregaty i metadane eksperymentu.
        fold_results (pd.DataFrame): Wyniki poszczególnych foldów walk-forward.
        output_path (Path): Ścieżka docelowa pliku raportu.
    """
    # Raport budujemy jako liste linii, bo taki zapis jest prosty do czytania
    # i latwy do modyfikacji w kolejnych sekcjach.
    lines: list[str] = []
    # Naglowek od razu nadaje raportowi tytul pobrany z metadanych eksperymentu.
    lines.append(f"# {summary['title']}")
    lines.append("")
    # Sekcja celu tlumaczy, co projekt robi na poziomie biznesowym i modelowym.
    lines.append("## Cel projektu")
    lines.append(
        "Celem projektu jest zbudowanie dwuetapowego modelu uczenia maszynowego do generowania sygnalow intraday "
        "dla instrumentu WTI. Model nie prognozuje dokladnej przyszlej ceny, tylko podejmuje decyzje transakcyjne:"
    )
    lines.append("- etap 1: `TRADE` vs `HOLD` - czy warto otworzyc pozycje,")
    lines.append("- etap 2: `BUY` vs `SELL` - jesli tak, to w jakim kierunku.")
    lines.append("")
    # W tej sekcji pokazujemy, na jakich danych i cechach opiera sie caly pipeline.
    lines.append("## Dane i cechy")
    lines.append(f"- instrument: `{summary['symbol']}`")
    lines.append(f"- okres danych: `{summary['dataset_start']}` -> `{summary['dataset_end']}`")
    lines.append(f"- liczba rekordow: `{summary['dataset_rows']}`")
    lines.append(f"- liczba cech: `{summary['feature_count']}`")
    lines.append(
        "- grupy cech: momentum, trend, zmiennosc, wielointerwalowe sygnaly techniczne, makro oraz cechy czasowe"
    )
    lines.append("")
    # Metodologia wyjasnia, jak liczono wyniki i dlaczego sa one porownywalne w czasie.
    lines.append("## Metodologia")
    lines.append("- walidacja: `walk-forward`, czyli kolejne okna treningowe i testowe przesuwane w czasie")
    lines.append("- model bazowy: `LightGBMClassifier` dla obu etapow")
    lines.append(
        "- backtest: prosty backtest event-driven z wejciem na nastepnej swiecy i wyjsciem przez SL, TP albo cutoff sesji"
    )
    lines.append("- kapital poczatkowy w symulacji: `${:.2f}`".format(summary["starting_capital"]))
    lines.append("")
    lines.append("## Konfiguracja wykonania")
    lines.append(f"- trade_threshold: `{summary['trade_threshold']:.2f}`")
    lines.append(f"- direction_threshold: `{summary['direction_threshold']:.2f}`")
    lines.append(f"- stop_loss_atr: `{summary['stop_loss_atr']:.2f}`")
    lines.append(f"- take_profit_atr: `{summary['take_profit_atr']:.2f}`")
    lines.append(f"- liczba foldow: `{summary['fold_count']}`")
    lines.append("")
    # Najpierw pokazujemy skutecznosc klasyfikacji, a potem przeklad na wynik portfela.
    lines.append("## Wyniki srednie")
    lines.append("### Model `TRADE/HOLD`")
    lines.append(f"- F1: `{summary['mean_trade_hold_f1']:.4f}`")
    lines.append(f"- precision: `{summary['mean_trade_hold_precision']:.4f}`")
    lines.append(f"- recall: `{summary['mean_trade_hold_recall']:.4f}`")
    lines.append(f"- balanced_accuracy: `{summary['mean_trade_hold_balanced_accuracy']:.4f}`")
    lines.append("")
    lines.append("### Model `BUY/SELL`")
    lines.append(f"- F1: `{summary['mean_buy_sell_f1']:.4f}`")
    lines.append(f"- precision: `{summary['mean_buy_sell_precision']:.4f}`")
    lines.append(f"- recall: `{summary['mean_buy_sell_recall']:.4f}`")
    lines.append(f"- balanced_accuracy: `{summary['mean_buy_sell_balanced_accuracy']:.4f}`")
    lines.append("")
    lines.append("### Metryki backtestu")
    lines.append(f"- mean_profit_factor: `{summary['mean_profit_factor']:.4f}`")
    lines.append(f"- mean_net_profit_usd: `${summary['mean_net_profit_usd']:.2f}`")
    lines.append(f"- mean_max_drawdown_pct: `{summary['mean_max_drawdown_pct'] * 100:.2f}%`")
    lines.append(f"- mean_trade_count: `{summary['mean_trade_count']:.2f}`")
    lines.append("")
    # Sekcja benchmarków pokazuje, czy wyniki modelu są lepsze od prostych punktów odniesienia.
    lines.append("## Porownanie z benchmarkiem")
    lines.append(
        "Ponizsze wartosci to srednie po wszystkich foldach walk-forward. "
        "Dla kazdego benchmarku pytanie jest inne:"
    )
    lines.append("- **Losowy sygnal** — czy model kierunkowy BUY/SELL robi cos ponad losowe zgadywanie?")
    lines.append("- **Buy-and-hold** — czy aktywna strategia bije pasywne trzymanie instrumentu?")
    lines.append("- **Bez filtra** — czy etap TRADE/HOLD wnosi wartosc, czy mozna handlowac na kazdej swiecy?")
    lines.append("")
    bm_rows = [
        {
            "Metryka": "Profit factor",
            "Model ML": f"{summary['mean_profit_factor']:.2f}",
            "Losowy sygnal": f"{summary['mean_bm_random_profit_factor']:.2f}",
            "Buy-and-hold": "—",
            "Bez filtra": f"{summary['mean_bm_nofilter_profit_factor']:.2f}",
        },
        {
            "Metryka": "Net profit ($)",
            "Model ML": f"${summary['mean_net_profit_usd']:.2f}",
            "Losowy sygnal": f"${summary['mean_bm_random_net_profit_usd']:.2f}",
            "Buy-and-hold": f"${summary['mean_bm_buyhold_net_profit_usd']:.2f}",
            "Bez filtra": f"${summary['mean_bm_nofilter_net_profit_usd']:.2f}",
        },
        {
            "Metryka": "Win rate (backtest)",
            "Model ML": "—",
            "Losowy sygnal": f"{summary['mean_bm_random_win_rate'] * 100:.1f}%",
            "Buy-and-hold": "—",
            "Bez filtra": f"{summary['mean_bm_nofilter_win_rate'] * 100:.1f}%",
        },
        {
            "Metryka": "Max drawdown",
            "Model ML": f"{summary['mean_max_drawdown_pct'] * 100:.2f}%",
            "Losowy sygnal": f"{summary['mean_bm_random_max_drawdown_pct'] * 100:.2f}%",
            "Buy-and-hold": f"{summary['mean_bm_buyhold_max_drawdown_pct'] * 100:.2f}%",
            "Bez filtra": f"{summary['mean_bm_nofilter_max_drawdown_pct'] * 100:.2f}%",
        },
        {
            "Metryka": "Liczba transakcji",
            "Model ML": f"{summary['mean_trade_count']:.0f}",
            "Losowy sygnal": f"{summary['mean_bm_random_trade_count']:.0f}",
            "Buy-and-hold": "1",
            "Bez filtra": f"{summary['mean_bm_nofilter_trade_count']:.0f}",
        },
    ]
    lines.append(_safe_table(pd.DataFrame(bm_rows)))
    lines.append("")
    lines.append(
        "Jesli profit factor modelu ML jest wyzszy niz losowego sygnalu, "
        "model kierunkowy dodaje wartosc ponad przypadkowy wybor strony. "
        "Jesli wynik bez filtra jest gorszy, filtr TRADE/HOLD skutecznie eliminuje slabe momenty wejscia."
    )
    lines.append("")
    # Interpretacja pomaga czytelnikowi zobaczyc sens architektury, a nie tylko liczby.
    lines.append("## Interpretacja")
    lines.append(
        "Dwuetapowa architektura pozwala oddzielic decyzje o tym, czy warto handlowac, od decyzji kierunkowej. "
        "To zbliza projekt do realnego systemu transakcyjnego, gdzie najpierw filtruje sie moment wejscia, "
        "a dopiero potem wybiera strone pozycji."
    )
    lines.append("")
    # Bloki z cechami pokazuja, ktore zmienne model uznal za najbardziej informacyjne.
    _append_feature_block(
        lines,
        "## Najwazniejsze cechy wedlug gain importance (`TRADE/HOLD`)",
        summary["top_trade_features"],
    )
    _append_feature_block(
        lines,
        "## Najwazniejsze cechy wedlug gain importance (`BUY/SELL`)",
        summary["top_direction_features"],
    )
    _append_feature_block(
        lines,
        "## Najwazniejsze cechy wedlug SHAP (`TRADE/HOLD`)",
        summary["top_trade_shap_features"],
    )
    _append_feature_block(
        lines,
        "## Najwazniejsze cechy wedlug SHAP (`BUY/SELL`)",
        summary["top_direction_shap_features"],
    )
    lines.append("## Wyniki poszczegolnych foldow")
    lines.append("")
    lines.append(_safe_table(fold_results))
    lines.append("")
    # Ograniczenia przypominaja, gdzie raport jest mocny, a gdzie nadal uproszczony.
    lines.append("## Ograniczenia projektu")
    lines.append("- backtest jest uproszczony i nie uwzglednia calej zlozonosci mikrostruktury rynku")
    lines.append("- model zostal pokazany na jednym instrumencie, aby zachowac czytelnosc projektu")
    lines.append("- wyniki historyczne nie gwarantuja takich samych wynikow w przyszlosci")
    lines.append("")
    # Wniosek spina w jedna historie dane, model, walidacje i interpretacje.
    lines.append("## Wniosek koncowy")
    lines.append(
        "Projekt pokazuje kompletny pipeline ML dla systemu tradingowego: od danych i cech, przez etykietowanie, "
        "trening modeli, walidacje walk-forward, az po interpretacje wynikow przez SHAP. "
        "Taka architektura nadaje sie do dalszego rozwoju i testow dla innych instrumentow."
    )

    # Na koncu zapisujemy caly raport do pliku w katalogu docelowym.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
