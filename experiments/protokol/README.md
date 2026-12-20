# Pomiary według protokołu 1.1

Skrypty liczą wyniki kodera dla planerów kanału na wspólnej tabeli prób (`docs/PROTOKOL.md`, sekcje 4, 6 i 7). Oceniający E1–E4 i detektor D dochodzą w kolejnych etapach.

| Plik | Zawartość |
| --- | --- |
| `trials.py` | tabela prób: obszary 256×64×256 (Y 0–63, krok 128, 9 na świat), klucze k1–k3 z tymi samymi bajtami, 8 B, 16 B i MAXFIT (k1, prefiks wspólnej 128-bajtowej wiadomości); odmawia pracy na światach `test` |
| `run_trials.py` | przebieg: każda metoda na każdej próbie; wynik kodera (`ok`, `no_capacity`, `decode_error`, `decode_mismatch`), wynik złego klucza (`rejected`, `false_accept`), niezmienniki, koszt i `changed_chunk_y` |

Metody: `dp` (`coal_v4.embed`, punkt odniesienia) i `dp-repair` (`coal_v4.embed_repair`). Kolejne algorytmy dopisuje się do słownika `METHODS` w `run_trials.py`; wszystkie korzystają z tych samych nośników, stanów i sprawdzenia legalności (`coal_v4._apply`).

## Uruchomienie

```bash
cd experiments/protokol
python trials.py trials.csv                      # train-001..008, validation-001..002: 630 prób
python run_trials.py trials.csv wyniki.csv --workers 4
python run_trials.py trials.csv proba.csv --limit 4   # szybkie sprawdzenie na 4 obszarach
```

Tabelę prób tworzy się raz przed pomiarami i nie zmienia jej później. Potrzebne są NumPy i zrzuty kodów bloków w `runs/v4-extended/cache/` (`scripts/dump_codes128.py`; `V4_CACHE` zmienia katalog).
