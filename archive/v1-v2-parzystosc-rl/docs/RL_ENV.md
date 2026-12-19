# MCStego • Środowisko Gymnasium i pierwszy pilotaż PPO

**Wynik techniczny.** Greedy w Gymnasium wykonał te same 510 decyzji co w pierwotnym
kodzie. W 32 próbach odczytano poprawnie 1024 bity. Po 32 768 krokach PPO uzyskał
koszt o 4,92% wyższy od Greedy. Na tej próbie wygrywa beam search.

## Uruchomienie w Windows

Rozpakuj dodatek do katalogu głównego projektu, obok `README.md`. Z istniejących
plików aktualizuje tylko `pyproject.toml`. Dodaje opcjonalne zależności `rl`
i uzgadnia wersję pakietu z `mcstego.__version__` (0.3.0). Jeśli później zmieniałeś
ten plik, zachowaj własne wpisy. Kod kanału, samplera, kosztu i poprzedniego
benchmarku pozostaje bez zmian. Potrzebny jest lokalny Python 3.10+ oraz
wcześniej wygenerowane światy. Do sprawdzenia środowiska wystarczy `train-001`.
Ponowny trening używa też `train-002`. Nie trzeba uruchamiać serwera.

W PowerShellu, z katalogu projektu, wykonaj poniższe polecenia. Jeśli masz już
aktywne środowisko wirtualne, możesz pominąć tworzenie nowego i używać `python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[rl]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\scripts\rl_env_smoke.py
```

Oczekiwane wyniki to 55 testów bez błędów, `status = pass`,
`episodes_matched = 32`, `decisions = 510`, `mean_cost_greedy = 9331.875`,
`bit_errors = 0` i `source_still_verified = true`. Opcja `--details` pokazuje
wyniki każdej kostki. Przy innym położeniu świata wskaż katalog przez `--world`.
Skrypt sprawdza sumy kontrolne świata. Pole `same_manifest_as_reference` wskazuje,
czy użyto dokładnie tego samego manifestu co przy tworzeniu wzorca.

Aby powtórzyć pilotaż, wykonaj poniższe polecenie. Skrypt sam ponawia kontrolę
środowiska przed uczeniem. Po błędzie przerywa pracę.

```powershell
.\.venv\Scripts\python.exe .\scripts\train_ppo.py
```

Każde uruchomienie tworzy osobny katalog `runs/ppo-pilot-…/` z modelem
`model.zip` i raportem `report.json`. Wyniki dołączone do dodatku są w
`runs/ppo-pilot-reference/`. W raporcie `reference` opisuje kontrolę Greedy,
`mean_cost` zawiera średnie, a `cases` pozwala porównać metody parami. W każdym
wierszu `ppo_actions` to decyzje po treningu, a `greedy_reward_sum` dotyczy Greedy.

## Jak przebiega epizod

1. Skrypt sprawdza podział i integralność świata, pobiera kostki 32³ i tworzy
   pary (kostka, wiadomość). Środowisko operuje w pamięci na przygotowanej puli.
2. `VoxelParityEnv.reset(seed=…)` losuje parę z puli z powtórzeniami.
   `reset(options={"episode_id": i})` odtwarza wskazaną pozycję. Grupy już kodujące
   wymagany bit są pomijane. Gdy cała wiadomość pasuje, koszt wynosi 0 i para
   nie trafia do losowania. Wymuszenie takiego indeksu zgłasza błąd. W zamrożonym
   zestawie wszystkie pary wymagają decyzji.
3. Dla 32 bitów agent otrzymuje 512 liczb `float32`. Każdy z 32 wierszy zawiera
   cztery opcje `(x/31, y/31, z/31, znak)`. Znak +1 oznacza dodanie rudy, −1 jej
   usunięcie. Najpierw jest bieżąca grupa, później kolejne grupy, uzupełnienie
   zerami i historia. W historii pozostaje tylko wybrana opcja w swojej kolumnie.
   Wpis o znaku 0 jest pusty. Agent widzi przyszłe możliwości, ponieważ nadawca
   zna całą wiadomość. Nie dostaje wyniku Greedy, optimum ani identyfikatora świata.
4. `step(0…3)` dopisuje wybór i zwraca nagrodę równą kosztowi przed ruchem
   pomniejszonemu o koszt po ruchu. Przy `gamma=1` suma surowych nagród wynosi
   dokładnie minus koszt końcowy. Tylko na wejściu do PPO dzielimy nagrodę
   przez 512, czyli wkład pojedynczej izolowanej zmiany w oknach 8³.
   Stały dodatni dzielnik zachowuje kolejność wyników. Raport podaje koszty
   w oryginalnych jednostkach.
5. Ostatni ruch kończy epizod przez `terminated=True`. Środowisko odtwarza
   kostkę w pamięci, liczy rzeczywiście zmienione bloki i sprawdza odczyt
   przez `decode_v2`. Przy rozbieżności zgłasza błąd. Światy pozostają bez zmian.

## Co sprawdziliśmy

Wzorzec `tests/fixtures/train_001_greedy.json` powstał z pierwotnego
`scripts/episode_benchmark.py` przed integracją. Zawiera współrzędne, rzeczywiste
ciągi bitów, liczbę zmian i koszt każdego przypadku przy ziarnach 12345 i 54321.
Skrypt sprawdzający odtwarza z obserwacji pozycje i znaki, oblicza cztery możliwe
przyrosty kosztu i przy remisie wybiera pierwszy indeks. Sprawdza też kolejne
nagrody, moment zakończenia i ścieżkę decyzji. Obie biblioteki zaliczyły
`check_env()`. Test jednostkowy sprawdza wszystkie 16 sekwencji dwóch decyzji przez
bezpośrednie zliczanie okien, w tym przypadek dodatniej nagrody.

Pilotaż uczył sieć MLP na CPU na 128 parach z `train-002` (126 różnych kostek,
ziarna samplera i wiadomości 12345 oraz 54322). Użyto ziarna PPO 42, 512 kroków
na aktualizację, partii po 64 i 10 epok na aktualizację. Wyniki przed i po
treningu dotyczą deterministycznych decyzji na tych samych 32 parach z `train-001`.
Oba światy należą do zbioru treningowego. Zbiory walidacyjny i testowy pozostały
niewykorzystane. Czas `training_seconds` obejmuje samo `learn()`.
Po zapisie i wczytaniu model odtworzył pełne sekwencje akcji oraz koszty.
Powtórzenie uczenia z tym samym ziarnem na tym samym środowisku dało identyczne
wagi zapisane w `policy.pth` i te same 510 decyzji. To kontrola powtarzalności
jednego eksperymentu. Nie zastępuje badań z różnymi ziarnami.

Przebiegi wykonano na Linuxie z Pythonem 3.12.16, Gymnasium 1.4.0,
Stable-Baselines3 2.9.2, PyTorch 2.16.0 oraz NumPy 2.3.5. Instalacja dodatku
dopuszcza zgodne wersje bibliotek. Przy innym systemie lub wersji biblioteki
wynik treningu może się różnić. Kontrola kosztu Greedy jest dokładna.

| Strategia | Średni koszt ↓ | W ilu epizodach PPO po treningu miało niższy koszt |
|---|---:|---:|
| Beam search, szerokość 16 | 9276,8125 | 1/32 |
| Greedy | 9331,8750 | 2/32 |
| PPO po treningu | 9790,6250 | — |
| PPO przed treningiem | 9794,5625 | 14/32 |
| Random, jak w pierwotnym benchmarku | 9817,2500 | 14/32 |

PPO poprawiło własną średnią o 3,9375 punktu (0,04%). W 14 epizodach wynik się
poprawił, w 16 pogorszył, a w 2 pozostał taki sam. Jedno ziarno treningu i jeden
świat porównawczy nie wystarczają do wykazania przewagi nad strategią losową.
Również stały wybór pierwszego bloku ze starego benchmarku (9755,75) dał niższą
średnią. Beam search w tym projekcie ma dodatkowe zabezpieczenie w postaci wyniku
Greedy. Optimum z poprzedniego benchmarku dotyczy tylko 20 przypadków.

## Najważniejsze uwagi do magisterki

**Cel optymalizacji.** W 320 z 510 stanów odwiedzonych przez Greedy wszystkie akcje
miały taki sam koszt natychmiastowy. Wybór może wówczas wpłynąć na późniejsze ruchy.
W 133 grupach nie było żadnego oddziaływania z innymi grupami. W takich grupach
wszystkie akcje dają ten sam koszt końcowy przy pozostałych decyzjach ustalonych.
W 505 grupach można było wyłącznie dodać rudę. Badamy więc głównie rozmieszczenie
dodanych bloków. Liczba zmian jest narzucona przez parzystość początkową i wiadomość.

**Wykrywalność.** Przy publicznej regule v2, znanym początku kostki i długości
wiadomości można policzyć jedynki bez oryginału. Przed zmianami 30 kostek miało
w odczycie 0 jedynek, dwie miały po 1. Po osadzeniu wszystkie mają dokładnie 16,
bo generator tworzy idealnie zbilansowane wiadomości. W tej próbce samo zliczenie
jedynek rozdziela oryginały od kostek po zmianach niezależnie od strategii.
Wniosek dotyczy wyłącznie badanej próbki. Niezależny test detektora pozostaje do wykonania.

**Następny eksperyment.** Zachowaj bieżące wyniki jako kontrolę techniczną.
Przed zwiększeniem budżetu PPO porównaj kilka ziaren na identycznych parach.
Przy badaniu wykrywalności ustal, co zna obserwator, uwzględnij prosty punkt
odniesienia oparty na parzystości i sprawdź osobno wiadomości z niezależnymi
losowymi bitami. Zmiana generatora wiadomości wymaga ponownego porównania
wszystkich metod. Sama zmiana generatora może nie usunąć różnicy w liczbie jedynek.

## Dokumentacja bibliotek

- [Gymnasium • interfejs środowiska](https://gymnasium.farama.org/api/env/)
- [Gymnasium • przekształcenia nagrody](https://gymnasium.farama.org/api/wrappers/reward_wrappers/)
- [Stable-Baselines3 • własne środowiska](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)
- [Stable-Baselines3 • PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
