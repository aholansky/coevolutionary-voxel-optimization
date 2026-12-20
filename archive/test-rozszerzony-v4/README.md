# Test rozszerzony v4.0 i v4.1 (mniejsze obszary)

Wyniki kanału na 30 światach (train, validation, extended) w obszarach 128×128×128 (Y 0–127), 128×64×128 i 64³ (Y 0–63), siatka z krokiem 64. Opis i wnioski: `docs/HISTORIA_ZMIAN.md`, etapy 4 i 5.

| Plik | Zawartość |
| --- | --- |
| `results/ext30_*.csv` | v4.0 (przed regułą odstępu 2 i krótszą ramką) |
| `results/e3_control_auc.csv` | kontrola E3 dla v4.0 |
| `results/v41_*.csv` | v4.1, czyli obecny kanał (`src/mcstego/coal.py`) |
| `scripts/v4_pilot.py` | dawny pilot kanału; zastąpiony przez `experiments/protokol/run_trials.py --limit` |

Tabele v4.1 odtwarza obecny skrypt: w `experiments/wykrywalnosc/` uruchomić `run.py` i `summarize.py` z `MCSTEGO_SIZES="S128h S128 S64"` i 30 światami w `MCSTEGO_WORLDS`. Tabele v4.0 wymagają kodu z commita `134a316`. Pilot importuje `mcstego.coal_v4` i działa w kopii roboczej z commita sprzed zmiany nazw (`git worktree add ../mcstego-przed-zmiana-nazw 6a96d71`).
