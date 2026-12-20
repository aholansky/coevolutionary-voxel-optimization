# Archiwum: poprzednie wersje i eksperymenty porównawcze

Tu leżą wcześniejsze etapy projektu. Nie są częścią bieżącego pakietu i nie są uruchamiane przez `python -m unittest discover -s tests`. Opis kolejnych etapów i ich wyników: `docs/HISTORIA_ZMIAN.md`.

| Katalog | Co zawiera | Zastąpione przez |
|---|---|---|
| `v1-v2-parzystosc-rl/` | kanały parzystości `voxel-parity-v1` i `v2`, koszt okien 8³, sampler kostek 32³, środowisko Gymnasium i pilotaż PPO, ich testy, skrypty i opisy | kanał `coal.py`; środowisko RL do przebudowy na ten kanał |
| `v3-pary-wegla/` | kanał v3.1 (zamiany w parach), pilot v3, pomiar węgla na 8 światach (`pomiary_wegla/`), próba przesuwania skupisk pod v3 (`porownanie_wegla/`), porównanie obszarów 64³ i 128×64×128 (`porownanie-rozmiarow/`) | kanał `coal.py` |
| `porownanie-metod/` | runda 1 (warianty V0–V5, uniwersalny detektor) i runda 2 (14 metod, oceniający E1–E5) z tabelami wyników | `experiments/wykrywalnosc/` (ci sami oceniający) |
| `test-rozszerzony-v4/` | tabele v4.0 (`ext30_*`, `e3_control_auc.csv`) i v4.1 (`v41_*`) dla obszarów 128×64×128, 128³ i 64³ na 30 światach oraz dawny skrypt pilota | `experiments/wykrywalnosc/` (obszar 256×64×256) i `experiments/protokol/` |

## Jak uruchomić archiwalny kod

Pliki przeniesiono bez zmian treści, więc ich importy i ścieżki odpowiadają dawnemu układowi (np. `from mcstego import coal_v3`, `src/mcstego/rl_env.py`). Aby uruchomić je dokładnie w tamtym stanie, najprościej zrobić osobną kopię roboczą z commita sprzed porządków:

```bash
git worktree add ../mcstego-przed-porzadkami 134a316
cd ../mcstego-przed-porzadkami
python -m unittest discover -s tests -v
```

Skrypty w `porownanie-metod/` mają wpisane ścieżki do danych (`SRC`, `CACHE` na początku `stego_variants.py`); przed uruchomieniem trzeba je wskazać na `src/` z commita `134a316` i na zrzuty w `runs/`.
