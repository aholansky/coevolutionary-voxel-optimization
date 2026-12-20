# MCStego: ukrywanie danych w rozmieszczeniu rudy węgla (Minecraft Java 1.21.5)

Repozytorium pracy magisterskiej. Projekt rozwija kod z pracy inżynierskiej (oryginał w `legacy/`) i porównuje algorytmy ukrywania informacji w rozmieszczeniu węgla w świeżo wygenerowanych światach.

## Stan obecny

- **Kanał ukrywania: v4.1 (ROT+V2h)**, `src/mcstego/coal_v4.py`. Całe zakopane skupisko węgla jest przesuwane o 1 blok w poziomie albo obracane lub odbijane względem osi pionowej; każde skupisko niesie do 3 bitów. Opis: `docs/COAL_V4.md`.
- **Wyniki na 30 światach**: wszystkie 15 366 wiadomości odczytane poprawnie. Oceniający uczeni na cechach obszaru (E1) osiągają AUC 0,48–0,52; dla 256×64×256 i MAXFIT regresja logistyczna ma 0,516 z przedziałem 0,507–0,525, czyli mały, ale mierzalny sygnał. E2 i E4 (0,500) potwierdzają, że kanał zachowuje liczbę węgla na każdym Y i nie zostawia artefaktów, ale z definicji nie są niezależnymi detektorami. E3 (do 0,59) mierzy głównie to, które skupiska planer wybiera, a nie ślad ruchu. Szczegóły i tabele: `experiments/v4_extended/`.
- **Baseline B0** z pracy inżynierskiej: `src/mcstego/strategies/b0.py`, test zapisu w prawdziwym świecie: `docs/B0_ROUNDTRIP.md`.
- **Jak do tego doszło**: `docs/HISTORIA_ZMIAN.md` (od B0 przez kanały parzystości, pary węgla i porównanie 14 metod do v4.1, z pomiarami).
- **Przegląd kodu i otwarte sprawy**: `docs/PRZEGLAD_KODU.md`.
- **Protokół porównania algorytmów** (obszar, funkcja kosztu, zbiór testowy, miary): `docs/PROTOKOL.md`.

## Układ repozytorium

```text
src/mcstego/
  coal_v4.py        kanał v4.1 (ROT+V2h)
  blocks.py         kody bloków [Y, Z, X] i odczyt obszaru świata do tablicy kodów
  strategies/       B0
  core/             typy, granice obszaru, nawigacja B0
  adapters/         nośniki danych (pamięć, Amulet)
  experiments/      metryki B0 i dane z inżynierki
  worldgen/         generator światów, manifesty, kontrola Anvil
  voxels/           odczyt Anvil (tylko do odczytu) i kostki MCVX
scripts/            uruchamialne narzędzia (generacja światów, import, B0, pilot v4, zrzut kodów)
experiments/
  v4_extended/      rozszerzony test v4 na 30 światach: skrypty, oceniający E1–E4, miary kosztu, tabele wyników
  protokol/         pomiary według docs/PROTOKOL.md: tabela prób i wspólny przebieg dla planerów
tests/              testy bieżącego kodu (bez Minecrafta)
docs/               dokumentacja bieżącej wersji, historia zmian, przegląd kodu
archive/            poprzednie wersje kanału i eksperymenty porównawcze (patrz archive/README.md)
legacy/             niezmieniony kod z pracy inżynierskiej
data/legacy/        niezmienione dane wejściowe B0 i metadane
config/             przypięty toolchain i publiczne rejestry seedów
windows/worldgen/   skrypty PowerShell do generacji światów
runs/, worlds/, runtime/   dane lokalne (niewersjonowane)
```

## Szybki start

Testy (potrzebny NumPy):

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Dodatkowe zależności: `.[experiments]` (pandas, SciPy, scikit-learn) dla `experiments/v4_extended`, `.[minecraft]` dla adaptera Amulet, `.[legacy]` dla kodu z inżynierki.

Generacja światów na Windows (pełna instrukcja: `docs/WORLD_GENERATION.md`):

```powershell
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\00-doctor.ps1
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\01-bootstrap.ps1 -AcceptEula
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\02-generate.ps1 -Split train
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\02-generate.ps1 -Split validation
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\03-verify.ps1 -Split train
powershell -ExecutionPolicy Bypass -File .\windows\worldgen\03-verify.ps1 -Split validation
py -3 scripts\worldgen_extended.py generate
py -3 scripts\worldgen_extended.py verify
```

Nie generować splitu `test` przed zamrożeniem algorytmu, hiperparametrów i procedury ewaluacji.

Zrzut kodów bloków i pilot v4.1:

```powershell
python scripts\dump_codes128.py . runs\v4-extended\cache train-001 train-002
python scripts\v4_pilot.py --height 128 --side 128 --bytes 0
```

Import kostki MCVX (`docs/VOXEL_IMPORT.md`):

```powershell
python .\scripts\voxel_import.py inspect --world .\worlds\train\train-001
python .\scripts\voxel_import.py extract --world .\worlds\train\train-001 `
  --output .\runs\voxels\train-001-x-16-y-48-z-16-s32.mcvx --origin -16 -48 -16 --size 32
```

Importer najpierw sprawdza sumy SHA-256 coveru i nigdy go nie zapisuje.

## Dane i podziały

- `train` (8 światów) i `validation` (2) z `config/seeds.public.json`; `test` (3) zapieczętowany.
- `extended` (20 światów) z `config/seeds.extended.json`, wyłącznie do pomiaru metod ukrywania, nie do strojenia RL.
- Światy cover są niemutowalne; wszystkie kanały pracują na kopiach w pamięci.

## Ważna interpretacja B0

B0 jest baseline'em historycznym, a nie metodą uznaną z góry za statystycznie niewykrywalną. Jeśli naturalna częstość rudy wynosi `p`, slot jest wybierany z częstością `q`, a zaszyfrowany payload zawiera około 50% jedynek, to oczekiwana częstość rudy po osadzeniu wynosi:

```text
p_after = (1 - q) * p + q * 0.5
```

W historycznej konfiguracji `q = p`, więc `p_after = 1.5p - p²`. Efekt trzeba mierzyć empirycznie, a nie zakładać.
