# Rozszerzony test kanału v4 (30 światów)

Test obejmuje 30 światów: train-001..008, validation-001..002 i extended-001..020, Y 0–127, razem 4860 obszarów:

- S128h: 128×128×128 (Y 0–127);
- S128: 128×64×128 (Y 0–63);
- S64: 64³ (Y 0–63).

Siatka ma krok 64 w Z i X, więc obszary jednego rozmiaru zachodzą na siebie; przedziały ufności są bootstrapowane po całych światach. W każdym obszarze sprawdzono klucze k1–k3 i wiadomości 4, 8 i 16 B, a dla k1 także MAX i MAXFIT (jedna losowa wiadomość skracana, aż się zmieści).

Opis metody: `docs/COAL_V4.md`. Przebieg zmian i wnioski: `docs/HISTORIA_ZMIAN.md`.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `v4_extended.py` | przebieg: osadzenie, odczyt i kontrole w każdym obszarze, cechy dla oceniających |
| `v4_eval.py` | podsumowania: koder (E5), pojemność, oceniający E1–E4 (leave-one-world-out, bootstrap po światach) |
| `v4_e3_control.py` | kontrola E3: skupiska przed ruchem i po nim wobec naturalnych nośników |
| `features.py` | cechy obszaru (E1, E4), artefakty gracza (E2), cechy skupiska (E3) |
| `evaluators.py` | grupy kolumn i wynik gracza E2 |
| `detect.py` | modele (LR, gradient boosting), wyniki leave-one-world-out, bootstrap AUC |
| `results/ext30_*.csv` | wyniki v4.0 |
| `results/v41_*.csv` | wyniki v4.1 (obecna metoda; kolumna `E3_b5` to dawny wariant E3 z negatywami „wszystkie zakopane skupiska ≥ 5”) |
| `results/e3_control_auc.csv` | AUC kontroli E3 dla v4.0 |

Tabele wyników: `*_coder.csv` (jeden wiersz na próbę osadzenia), `*_coder_summary.csv` (według rozmiaru i długości wiadomości), `*_capacity*.csv` (pojemność MAXFIT: rozkład, według świata, według obszaru), `*_detection.csv` (AUC z przedziałami 95%). Duże tabele cech (obszary i skupiska, setki MB) nie są przechowywane; odtwarza je `v4_extended.py`.

`features.py`, `evaluators.py` i `detect.py` zawierają funkcje z rund porównania metod (`archive/porownanie-metod/runda2/`) bez zmian w obliczeniach. Na trzech obszarach (po jednym w każdym rozmiarze) obecne skrypty dają identyczne 443 wiersze wyników co wersja, która wyprodukowała tabele.

## Uruchomienie

Potrzebne: NumPy, pandas, SciPy, scikit-learn (`python -m pip install -e ".[experiments]"`) oraz zrzuty kodów bloków w `runs/v4-extended/cache/` (`scripts/dump_codes128.py`). Przebieg na 30 światach trwa około godziny na 4 rdzeniach.

```bash
cd experiments/v4_extended
V4_WORLDS="train-001 train-002 ... extended-020" python v4_extended.py v41
python v4_eval.py v41
python v4_e3_control.py e3_control_blobs.csv
```

`V4_CACHE` zmienia katalog zrzutów. Pliki wynikowe trafiają do bieżącego katalogu pod podanym prefiksem.
