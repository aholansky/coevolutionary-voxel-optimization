# Pomiar wykrywalności i kodera na siatce obszarów

Skrypty osadzają losowe wiadomości kanałem `mcstego.coal` w każdym obszarze stałej siatki i liczą oceniających E1–E4 oraz miary kosztu. Obszar domyślny to 256×64×256 (Y 0–63, krok 128, 9 obszarów na świat), zgodnie z `docs/PROTOKOL.md`. W każdym obszarze: klucze k1–k3 i wiadomości 4, 8 i 16 B, dla k1 także MAX i MAXFIT (jedna losowa wiadomość skracana, aż się zmieści). Obszary jednego świata zachodzą na siebie, więc przedziały ufności są bootstrapowane po całych światach.

Opis kanału: `docs/KANAL_WEGLA.md`. Przebieg zmian: `docs/HISTORIA_ZMIAN.md`. Porównania planerów według protokołu liczy `experiments/protokol/`.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `run.py` | przebieg: osadzenie, odczyt i kontrole w każdym obszarze, cechy dla oceniających |
| `summarize.py` | podsumowania: koder (miary kosztu), pojemność, oceniający E1–E4 (leave-one-world-out, bootstrap po światach) |
| `e3_control.py` | kontrola E3: skupiska przed ruchem i po nim wobec naturalnych nośników |
| `features.py` | cechy obszaru (E1, E4), artefakty gracza (E2), cechy skupiska (E3) |
| `evaluators.py` | grupy kolumn i wynik gracza E2 |
| `detect.py` | modele (LR, gradient boosting), wyniki leave-one-world-out, bootstrap AUC |
| `results/s256_*.csv` | 256×64×256, 30 światów, 270 obszarów, w tym kontrola E3 (`s256_e3_control_auc.csv`; kolumna `E3_b5` to wariant E3 z negatywami „wszystkie zakopane skupiska ≥ 5”) |

Tabele wyników: `*_coder_summary.csv` (według rozmiaru i długości wiadomości), `*_capacity*.csv` (pojemność MAXFIT: rozkład, według świata, według obszaru), `*_detection.csv` (AUC z przedziałami 95%). Duże tabele cech (obszary i skupiska, setki MB) nie są przechowywane; odtwarza je `run.py`. Wyniki dla mniejszych obszarów (128×64×128, 128³, 64³) są w `archive/test-rozszerzony-v4/`.

`features.py`, `evaluators.py` i `detect.py` zawierają funkcje z rund porównania metod (`archive/porownanie-metod/runda2/`) bez zmian w obliczeniach.

## Uruchomienie

Potrzebne: NumPy, pandas, SciPy, scikit-learn (`python -m pip install -e ".[experiments]"`) oraz zrzuty kodów bloków w `runs/cache/` (`scripts/dump_codes128.py`).

```bash
cd experiments/wykrywalnosc
MCSTEGO_WORLDS="train-001 train-002 ... extended-020" python run.py s256   # około 20 min na 4 rdzeniach
python summarize.py s256
python e3_control.py s256_e3_control_blobs.csv
```

Zmienne środowiskowe: `MCSTEGO_SIZES` wybiera rozmiary obszarów (domyślnie `S256`; dostępne też `S128h`, `S128`, `S64`), `MCSTEGO_WORLDS` światy (domyślnie train i validation), `MCSTEGO_CACHE` katalog zrzutów. `summarize.py` kończy się błędem, gdy w danych brakuje oczekiwanego rozmiaru, zamiast zapisać puste zestawienie. Odczyt właściwym kluczem, który zgłasza błąd, trafia do tabeli jako `decode_error` i nie przerywa przebiegu. Pliki wynikowe trafiają do bieżącego katalogu pod podanym prefiksem.
