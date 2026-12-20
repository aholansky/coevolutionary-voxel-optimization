# Kanał v4 (ROT+V2h): przesuwanie i obracanie całych zakopanych skupisk węgla

Moduł `src/mcstego/coal_v4.py` realizuje metodę ROT+V2h, zwycięzcę rundy 2 porównania metod ukrywania. Kanał ma identyfikator `coal-blob-v4.1-rot-v2h` (wersja v4.1; zmiany względem v4.0 opisuje sekcja „v4.1” niżej). B0, v1, v2 i v3.1 zostają bez zmian, więc wcześniejsze wyniki da się odtworzyć.

Kanał działa w pamięci na tablicy kodów bloków w kolejności osi [Y, Z, X] (kody z `mcstego.blocks`) i nie zapisuje świata Minecrafta. Poprzednie kanały (B0 w `src/`, v1–v3.1 w `archive/`) pozostają bez zmian, więc wcześniejsze wyniki da się odtworzyć.

## Jak to działa

1. **Nośniki.** Nośnikiem jest skupisko `coal_ore`, czyli spójna przez ściany grupa bloków, która spełnia cztery warunki:
   - ma co najmniej 5 bloków i nie zawiera `deepslate_coal_ore`;
   - leży co najmniej 2 bloki od każdego brzegu obszaru;
   - cała jego otoczka (sąsiedzi przez ścianę) to `stone`;
   - jego kształt jest w obszarze jedyny;
   - (v4.1) w promieniu 2 bloków (sześcian 5×5×5 wokół każdego bloku skupiska) nie ma innego węgla.

   Za ten sam kształt uznajemy kształt po przesunięciu albo po jednym z 8 obrotów i odbić wokół osi pionowej. Skupiska o powtarzającym się kształcie są pomijane, bo odbiorca nie umiałby ich jednoznacznie uporządkować.
2. **Stany.** Każdy nośnik ma do 16 stanów:
   - stan obecny;
   - 8 przesunięć o 1 blok w poziomie;
   - 7 obrotów o 90, 180 i 270° lub odbić wokół pionowej osi przez zaokrąglony środek.

   Położenie powtarzające się w tej liście (np. obrót symetrycznego skupiska równy przesunięciu albo samemu skupisku) występuje raz, więc żadne położenie nie ma większej szansy wyboru tylko z powodu symetrii. Na wynik DP nie ma to wpływu: ten sam zbiór bloków ma ten sam symbol i koszt (sprawdzone: 216 zapisów identycznych bit w bit przed zmianą i po niej).

   Stan jest dozwolony tylko wtedy, gdy nowe bloki zajmują wyłącznie `stone` (albo stare miejsca tego skupiska) i cała nowa otoczka to `stone`, a (v4.1) w promieniu 2 bloków od nowego położenia nie ma innego węgla. Wysokość Y, kształt, rozmiar i liczba węgla na każdym poziomie Y się nie zmieniają.
3. **Kolejność.** Nośniki są ułożone według HMAC-SHA256(klucz, „order”, klucz kształtu). Kolejność zależy więc tylko od klucza i kształtów, a nie od położenia.
4. **Symbol.** Wartość nośnika to HMAC-SHA256(klucz, nonce, bezwzględne współrzędne jego bloków) mod 9. Wartości 0–7 niosą 3 bity. Wartość 8 oznacza „pomiń” i działa jak mokry papier (wet paper): nośnik, który nie umie przyjąć potrzebnej wartości, staje się pominięciem.
5. **Ramka.** Ramka składa się z długości wiadomości (varint: 1 bajt do 127 B, 2 bajty z ustawionym najwyższym bitem do 32767 B), samej wiadomości i CRC-16/CCITT. Ramkę dzieli się na symbole 3-bitowe. Narzut wynosi 24 bity dla krótkich wiadomości (w v4.0: 32 bity).
6. **Planowanie.** Dla każdego z 16 nonce'ów programowanie dynamiczne wybiera dla każdego nośnika „nieś następny symbol” albo „pomiń”. Wybór minimalizuje liczbę zmienionych bloków przy założeniu, że wybory dla różnych nośników są niezależne. Plan wykonuje się w kolejności klucza i każdy ruch sprawdza się ponownie na mapie z wcześniejszymi ruchami (`_apply`), bo dwa przesunięte skupiska mogą znaleźć się zbyt blisko siebie. `embed` odrzuca wtedy cały plan danego nonce'a; `embed_repair` naprawia go metodą podziału i ograniczeń (bez wcześniejszego albo bez późniejszego z kolidujących wyborów, ponowne DP, budżet 50 uruchomień DP na nonce) i, jeśli budżet nie zostanie wyczerpany, zwraca najtańszy poprawny plan całej procedury. Nadawca bierze nonce z najmniejszym kosztem. Testy porównują DP i przeszukiwanie z pełnym przeglądem małych przypadków. W 216 próbach kontrolnych (S256, 8 B) `embed_repair` był tańszy w 3 próbach (łącznie 44 z 106 320 bloków).
7. **Odczyt.** Odbiorca znajduje te same nośniki, porządkuje je kluczem i czyta symbole, pomijając ósemki. Przyjmuje pierwszy nonce, dla którego długość pasuje i zgadza się CRC. Zły klucz albo zły początek obszaru daje `ValueError`.

## Dlaczego odbiorca znajdzie te same nośniki

Zmiana stanu zachowuje kształt, rozmiar i Y skupiska. Zachowuje też jego kamienną otoczkę i margines od brzegu. Zamienia wyłącznie stare miejsca skupiska oraz kamień, którego otoczka nie dotyka niczego poza kamieniem, w kamień lub węgiel. Żadne inne skupisko nie dotyka zmienianych bloków, więc zbiór nośników, ich klucze kształtu i kolejność są takie same przed osadzeniem i po nim. Rozszerzony test sprawdza to na każdym osadzeniu.

## API

```python
from mcstego import coal_v4 as v4
stego, report = v4.embed(codes, origin, key, b"wiadomosc")   # CapacityError, gdy się nie mieści
stego, report = v4.embed_repair(codes, origin, key, b"wiadomosc")  # z naprawą konfliktów; report.budget_hit
assert v4.extract(stego, origin, key) == b"wiadomosc"         # ValueError przy złym kluczu
v4.max_message_bytes(codes, origin, key)  # empiryczna pojemność (zależy trochę od treści wiadomości)
v4.changed_cells(codes, stego)            # zmienione bloki; błąd, jeśli coś poza coal_ore <-> stone
```

`prepare(codes, key)` liczy nośniki i ich dozwolone stany raz. Wynik można podać jako `_prepared` do kilku wywołań `embed` i `embed_repair`. Oba planery zapisują wiadomość w tym samym kanale i czyta ją ten sam `extract`.

## Uruchomienie

Testy jednostkowe (potrzebny NumPy):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest tests.test_coal_v4 -v
```

Pilot na zrzuconych światach (`runs/v4-extended/cache/*.npz`, tworzone przez `scripts/dump_codes128.py`):

```powershell
.\.venv\Scripts\python.exe scripts\v4_pilot.py --height 128 --side 128 --bytes 0
```

`--bytes 0` oznacza najdłuższą wiadomość, jaka się zmieści.

## Dodatkowe światy (split „extended”)

`scripts/worldgen_extended.py` generuje 20 dodatkowych światów tym samym zamrożonym toolchainem co pilot (Minecraft 1.21.5, Fabric, Chunky, te same ustawienia serwera i ten sam obszar chunków):

- seedy są w `config/seeds.extended.json`, wylosowane CSPRNG bez oglądania światów;
- światy trafiają do `worlds/extended/`;
- logi trafiają do `runs/worldgen-extended/`.

Splity train, validation i test pozostają nietknięte. Split „extended” służy wyłącznie do pomiaru metod ukrywania i nie powinien wpływać na wybór hiperparametrów RL.

```powershell
py -3 scripts\worldgen_extended.py generate
py -3 scripts\worldgen_extended.py verify
```

## Zmiany v4.1 i wyniki (obecna wersja)

Zmiany względem v4.0:

- reguła odstępu 2 (`CLEARANCE = 2`) przed ruchem i po nim; zbiór nośników pozostaje niezmienny;
- krótsza ramka (varint długości, 24 bity narzutu);
- 13 testów jednostkowych (nowe: reguła odstępu, odstęp po ruchu, kodowanie długości).

Wyniki na tych samych 30 światach (`experiments/v4_extended/results/v41_*`):

- **Poprawność.** 15 366 osadzeń: wszystkie odczytane poprawnie, nośniki niezmienne, tylko `coal_ore` ↔ `stone`, 0 bloków przy powietrzu lub wodzie. Zły klucz odrzucony w 15 365 z 15 366 przypadków; jeden przypadek to kolizja CRC-16 (16 losowych bajtów z pasującą sumą, nonce 5), czego należy się spodziewać z częstością około 16·2⁻¹⁶ na odczyt. Silniejszy znacznik (np. 32-bitowy HMAC) to otwarta opcja (`docs/PRZEGLAD_KODU.md`, punkt 1).
- **Pojemność (MAXFIT, k1).** 128×128×128: 10,2 B (mediana 7 B); 128×64×128: 4,7 B; 64³: 0,1 B (w 93% obszarów nic się nie mieści). Około 9,6–10,4 zmienionego bloku na bit.
- **Wykrywalność (AUC).** E1 LR 0,507–0,514 (w v4.0 0,52–0,54); nierównowaga układów „węgiel–kamień–węgiel” spadła z −0,28 do 0,00. E2 i E4: 0,500. E3 względem naturalnych nośników metody: 0,504–0,589 (najwyżej przy 128×128×128 i 8 B, prawdopodobnie efekt doboru tanich skupisk). Kontrola dla v4.1 w obszarach 256×64×256 przy 8 B: skupiska przed ruchem 0,597, po ruchu 0,597, przed ruchem wobec po ruchu 0,497, czyli efekt wyboru, a nie ślad ruchu (`experiments/v4_extended/results/s256_e3_control_auc.csv`).

## Wyniki v4.0 (30 światów, 4860 obszarów; dla porównania)

Tabele: `experiments/v4_extended/results/ext30_*`. Opis testu: `experiments/v4_extended/README.md`.

- **Poprawność.** Wszystkie 16 516 osadzeń, które się zmieściły, zostały odczytane poprawnie. Każde zostało odrzucone przy złym kluczu, nie zmieniło zbioru ani kolejności nośników i zmieniło tylko `coal_ore` ↔ `stone`. Żaden zmieniony blok nie leżał przy powietrzu ani wodzie.
- **Pojemność (MAXFIT, klucz k1).** Średnio na obszar:
  - 128×128×128 (Y 0–127): 13,5 B, mediana 8 B;
  - 128×64×128: 5,4 B;
  - 64³: 0,1 B (w 96% obszarów nic się nie mieści).

  Koszt to 7–12 zmienionych bloków na bit wiadomości.
- **Wykrywalność (AUC, leave-one-world-out).**
  - Gracz E2 i statystyk E4: 0,500.
  - Analityk E1: 0,50–0,54. Słaby sygnał daje ubywanie układów „węgiel–kamień–węgiel”; kandydat do poprawki w v4.1.
  - X-ray E3 przy właściwej grupie porównawczej: 0,51–0,58. Porównanie „to samo skupisko przed ruchem i po nim” daje 0,50.
