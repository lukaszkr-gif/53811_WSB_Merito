# Projekt zaliczeniowy: Intraday ML dla WTI

Ten katalog zawiera uproszczona, dydaktyczna wersje modelu uzywanego w systemie tradingowym.

Projekt pokazuje pelny pipeline:
- przygotowanie cech z danych rynkowych,
- etykietowanie sygnalow transakcyjnych,
- trening dwuetapowego modelu ML,
- walidacje walk-forward,
- prosty backtest intraday,
- interpretacje modelu przez SHAP,
- generowanie raportu koncowego w Markdown.

## Co robi model

Model nie przewiduje dokladnej przyszlej ceny. Zamiast tego podejmuje decyzje transakcyjne:
- model 1: `TRADE` vs `HOLD` - czy warto otwierac pozycje,
- model 2: `BUY` vs `SELL` - jesli tak, to w jakim kierunku.

To podejscie lepiej odpowiada praktyce systemow tradingowych niz klasyczna prognoza pojedynczej ceny.

## Struktura projektu

- `config.py` - konfiguracja eksperymentu
- `generate_labels.py` - generowanie datasetu z etykietami triple-barrier
- `walkforward.py` - generowanie foldow walk-forward
- `backtest.py` - prosty backtest event-driven
- `benchmarks.py` - trzy benchmarki porownawcze (losowy sygnal, buy-and-hold, bez filtra)
- `train_two_stage_model.py` - trening, ewaluacja, SHAP i benchmarki
- `reporting.py` - generowanie raportu koncowego
- `projekt_trading_ml.py` - najprostszy punkt uruchomienia

## Dane

Plik z danymi:
- `data/wti_base_dataset.parquet` - bazowy dataset OHLC + cechy, bez etykiet
- `data/wti_intraday_dataset.parquet` - gotowy dataset po etykietowaniu, uzywany przez trening

Plik z metadanymi:
- `data/wti_intraday_dataset.json`

Jesli gotowy parquet juz istnieje, trening nie wymaga ponownego uruchamiania etapu etykietowania ani laczenia z baza danych.

## Uruchomienie

```bash
python3 .studia/PROJEKT/projekt_trading_ml.py
```

Skrypt:
1. sprawdza, czy gotowy dataset parquet juz istnieje,
2. jesli nie, nalezy najpierw uruchomic `python3 .studia/PROJEKT/generate_labels.py`,
3. uruchamia trening dwuetapowego modelu LightGBM na kolejnych foldach walk-forward,
4. dla kazdego foldu oblicza trzy benchmarki porownawcze,
5. zapisuje raport i pliki wynikowe do katalogu `reports/`.

## Benchmarki

Po uruchomieniu raport `ml_report.md` zawiera sekcje **Porownanie z benchmarkiem**
z tabela usrednionych wynikow dla trzech punktow odniesienia:

| Benchmark | Co mierzy |
|-----------|-----------|
| **Losowy sygnal** | Sredni wynik dla 50 niezaleznych losowan kierunku BUY/SELL na tych samych barach wejscia co model. Profit factor bliski 1.0 oznacza brak przewagi kierunkowej. |
| **Buy-and-hold** | Wynik pasywnego kupna instrumentu na poczatku okresu testowego i sprzedazy na koncu. Porownuje aktywna strategie z ekspozycja na ruch rynku. |
| **Bez filtra** | Wynik handlowania na kazdej swiecy bez filtra TRADE/HOLD, uzywajac kierunku z modelu. Pokazuje, czy pierwszy etap modelu rzeczywiscie poprawia selekcje momentu wejscia. |

## Wyniki

Po uruchomieniu projektu powstaja m.in.:
- `reports/ml_report.md`
- `reports/summary.json`
- `reports/shap_summary.json`
- `reports/fold_results.csv`

Jesli katalog `reports/` juz istnieje, pliki sa po prostu nadpisywane.

## Charakter dydaktyczny

Kod w tym katalogu jest celowo prostszy od wersji produkcyjnej:
- ma mniej warstw abstrakcji,
- jest krotszy,
- latwiej go omowic na zajeciach,
- ale zachowuje ten sam glowny pomysl modelowy co system tradingowy.
