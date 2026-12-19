# Pierwszy epizod wokselowy — bez uczenia

B0 umie już zapisać i odczytać bity po ponownym otwarciu zapisu Minecrafta.
Teraz testujemy inne pytanie: czy nadawca może wybrać **który blok zmieni**,
a odbiorca nadal odzyska wiadomość, nie znając tej decyzji? Ten dodatek do
v0.3.0 sprawdza taki kontrakt na wokselach w pamięci. B0 pozostaje bez zmian.

## 1. Jak działa wspólna reguła

Dzielimy kostkę `32 × 32 × 32` na rozłączne podkostki o boku 4. W każdej
obie strony biorą pierwsze cztery dozwolone w kolejności X, Y, Z (Z zmienia się
najszybciej). Podkostkę z mniej niż czterema dozwolonymi pomijamy. Dozwolone są
tylko pary pełnych stanów: `stone ↔ coal_ore` oraz pionowy
`deepslate[axis=y] ↔ deepslate_coal_ore`, wszystkie z przestrzeni `minecraft:`.
Każda poprawna zmiana zamienia jeden dozwolony stan na inny **dozwolony**,
więc z perspektywy odbiorcy te same współrzędne nadal należą do grupy.

Jeden bit to parzystość liczby rud w grupie: parzysta to `0`, nieparzysta to `1`.
Załóżmy, że grupa to `kamień, kamień, ruda, kamień`. Czyta się jako `1`. Żeby
zapisać `0`, można usunąć rudę (będzie ich 0) albo zmienić jeden kamień w rudę
(będzie ich 2). Odbiorca nie musi wiedzieć, która zamiana zaszła. Jeśli grupa
już reprezentuje właściwy bit, akcją jest pozostawienie jej bez zmian.

Odbiorca dostaje wyłącznie kostkę po zmianach, wersję reguły i oczekiwaną
liczbę bitów. Nie dostaje oryginalnej kostki, pozycji zmian ani seedu wiadomości.
Długość jest tu wspólnym parametrem eksperymentu. Nie mamy nagłówka,
szyfrowania ani kodu korekcyjnego. Zmiana niedozwolona (np. zniszczenie bloku
przez gracza) może zmienić skład lub kolejność grup; odporność to inny test.

## 2. Gdzie jest tu epizod?

Jedna próba to jedna kostka i jedna wiadomość. `ParityEpisode(...)` rozpoczyna
próbę. `observe()` pokazuje numer i wartość bieżącego bitu, cztery pozycje,
ich stany, aktualną parzystość i legalne akcje. `step()` wykonuje jedną decyzję,
po czym przechodzi do następnego bitu. `-1` oznacza brak zmiany, `0–3` wybiera
kandydata. Po ostatnim bicie `stego()` zwraca świeży obiekt kostki bez planu
modyfikacji. `decode()` odtwarza grupy od zera. Nie ma tu nagrody, sieci, PPO
ani detektora Eve.

| Plik | Od czego zacząć czytanie |
|---|---|
| `src/mcstego/voxel_episode.py` | `groups()` i `decode()` to kontrakt odczytu; `observe()` i `step()` to kontrakt decyzji nadawcy. |
| `src/mcstego/episode_sampler.py` | `ranked_origins()` ustala kolejność kostek; `sample_cover()` odczytuje pierwszą o wystarczającej pojemności. |
| `scripts/episode_smoke.py` | `run()` spina sampler, strategię regułową i kontrole. `decode` da się uruchomić niezależnie. |
| `tests/test_voxel_episode.py` | Testy dwóch różnych decyzji, nielegalnych akcji, braku pojemności, kierunku zamiany rudy, seedu bitów i samplera. |

Sampler porządkuje siatkę SHA-256 na podstawie ID świata, seedu samplera i
numeru epizodu. W pilocie bierze tylko początki Y `-64, -32, 0, 32`, a na
osiach X/Z trzyma się granic analizy z manifestu. Sprawdza do 24 kandydatów
i pokazuje próby z ich pojemnością. Siatka nie nakłada się przestrzennie,
ale różne numery epizodu mogą wybrać tę samą komórkę. To nie jest jeszcze
zamrożona polityka do treningu lub porównania metod. W trybie pilota pracujemy
na wskazanym świecie **train**; validation i test nie są używane.

## 3. Uruchomienie

Rozpakuj dodatek w katalogu projektu v0.3.0. W PowerShellu uruchom:

```powershell
python .\scripts\episode_smoke.py run --episode-id 0
python .\scripts\episode_smoke.py run --episode-id 0 --policy last
```

Świat domyślny to `worlds/train/train-001`; możesz podać inny katalog tego
świata przez `--world`. Działają oba warianty bez uruchamiania Minecrafta i
bez instalowania nowych bibliotek. Wynik to JSON na standardowym wyjściu.

Opcjonalnie uruchom zapis artefaktu i odczytaj go w osobnym procesie:

```powershell
python .\scripts\episode_smoke.py run --episode-id 0 --stego-out .\runs\voxels\episode-0-first.mcvx
python .\scripts\episode_smoke.py decode --stego .\runs\voxels\episode-0-first.mcvx --bits 32
```

Zapisuje się tylko nowy artefakt `.mcvx`, nie świat gry. Program nie nadpisuje
domyślnie istniejącej kostki, a wynik nie może trafić do źródłowego świata ani
projektowego `worlds/`. Przy identycznym świecie i parametrach powtarza się
`origin`, wiadomość i hash kostki (hash geometrii, palety i bajtów wokseli,
nie samego archiwum ZIP). Testy jednostkowe z katalogu głównego:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## 4. Wynik referencyjny i następny krok

Dla `train-001`, seedu samplera `12345`, seedu bitów `54321` i epizodu `0`
oba warianty wybrały `origin: [32,-32,192]`, znalazły 499 grup, odczytały
32/32 bity i zmieniły po 16 bloków, ale dały różne kostki wynikowe. Sprawdzenie
plików źródłowych objętych manifestem przeszło po obu próbach. `499` opisuje
kanał parzystości w tym wycinku; nie jest porównywalne z liczbą 264 slotów B0
zmierzonych w innym wycinku i innym protokole.

Między `first` a `last` różni się **pozycja** zmian, a nie liczba błędów ani
liczba zmienionych bloków. Wszystkie legalne akcje zapisują tę samą parzystość,
a przy niezgodności dokładnie jeden blok musi się zmienić. Gdyby nagradzać
tylko poprawny odczyt i małą liczbę zmian, agent nie mógłby nauczyć się
rozróżniać tych dwóch decyzji. Następny krok to ustalenie kosztu zależnego od
pozycji i prostej strategii odniesienia. Przy niezależnych kosztach wystarczy
wybór najlepszego kandydata w każdej grupie. Pełne RL warto porównać wtedy, gdy
decyzje wpływają na siebie, np. przy ocenie łącznego wzorca zmian w kostce.
