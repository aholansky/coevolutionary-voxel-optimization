# Kanał ROT+V2h: przesuwanie i obracanie całych zakopanych skupisk węgla

Moduł `src/mcstego/coal.py` realizuje metodę ROT+V2h, zwycięzcę rundy 2 porównania metod ukrywania. Kanał ma identyfikator `coal-blob-rot-v2h` (stała `CHANNEL`). Jak powstał i czym różnił się od wcześniejszych kanałów, opisuje `docs/HISTORIA_ZMIAN.md` (tam oznaczony jako v4.1); kod wcześniejszych kanałów jest w `archive/`.

Kanał działa w pamięci na tablicy kodów bloków w kolejności osi [Y, Z, X] (kody z `mcstego.blocks`) i nie zapisuje świata Minecrafta.

## Jak to działa

1. **Nośniki.** Nośnikiem jest skupisko `coal_ore`, czyli spójna przez ściany grupa bloków, która spełnia cztery warunki:
   - ma co najmniej 5 bloków i nie zawiera `deepslate_coal_ore`;
   - leży co najmniej 2 bloki od każdego brzegu obszaru;
   - cała jego otoczka (sąsiedzi przez ścianę) to `stone`;
   - jego kształt jest w obszarze jedyny;
   - w promieniu 2 bloków (sześcian 5×5×5 wokół każdego bloku skupiska) nie ma innego węgla.

   Za ten sam kształt uznajemy kształt po przesunięciu albo po jednym z 8 obrotów i odbić wokół osi pionowej. Skupiska o powtarzającym się kształcie są pomijane, bo odbiorca nie umiałby ich jednoznacznie uporządkować.
2. **Stany.** Każdy nośnik ma do 16 stanów:
   - stan obecny;
   - 8 przesunięć o 1 blok w poziomie;
   - 7 obrotów o 90, 180 i 270° lub odbić wokół pionowej osi przez zaokrąglony środek.

   Położenie powtarzające się w tej liście (np. obrót symetrycznego skupiska równy przesunięciu albo samemu skupisku) występuje raz, więc żadne położenie nie ma większej szansy wyboru tylko z powodu symetrii. Na wynik DP nie ma to wpływu: ten sam zbiór bloków ma ten sam symbol i koszt (sprawdzone: 216 zapisów identycznych bit w bit przed zmianą i po niej).

   Stan jest dozwolony tylko wtedy, gdy nowe bloki zajmują wyłącznie `stone` (albo stare miejsca tego skupiska) i cała nowa otoczka to `stone`, a w promieniu 2 bloków od nowego położenia nie ma innego węgla. Wysokość Y, kształt, rozmiar i liczba węgla na każdym poziomie Y się nie zmieniają.
3. **Kolejność.** Nośniki są ułożone według HMAC-SHA256(klucz, „order”, klucz kształtu). Kolejność zależy więc tylko od klucza i kształtów, a nie od położenia.
4. **Symbol.** Wartość nośnika to HMAC-SHA256(klucz, nonce, bezwzględne współrzędne jego bloków) mod 9. Wartości 0–7 niosą 3 bity. Wartość 8 oznacza „pomiń” i działa jak mokry papier (wet paper): nośnik, który nie umie przyjąć potrzebnej wartości, staje się pominięciem.
5. **Ramka.** Ramka składa się z długości wiadomości (varint: 1 bajt do 127 B, 2 bajty z ustawionym najwyższym bitem do 32767 B), samej wiadomości i CRC-16/CCITT. Ramkę dzieli się na symbole 3-bitowe. Narzut wynosi 24 bity dla krótkich wiadomości.
6. **Planowanie.** Dla każdego z 16 nonce'ów programowanie dynamiczne wybiera dla każdego nośnika „nieś następny symbol” albo „pomiń”. Wybór minimalizuje liczbę zmienionych bloków przy założeniu, że wybory dla różnych nośników są niezależne. Plan wykonuje się w kolejności klucza i każdy ruch sprawdza się ponownie na mapie z wcześniejszymi ruchami (`_apply`), bo dwa przesunięte skupiska mogą znaleźć się zbyt blisko siebie. `embed` odrzuca wtedy cały plan danego nonce'a; `embed_repair` naprawia go metodą podziału i ograniczeń (bez wcześniejszego albo bez późniejszego z kolidujących wyborów, ponowne DP, budżet 50 uruchomień DP na nonce) i, jeśli budżet nie zostanie wyczerpany, zwraca najtańszy poprawny plan całej procedury. Nadawca bierze nonce z najmniejszym kosztem. Testy porównują DP i przeszukiwanie z pełnym przeglądem małych przypadków. W 216 próbach kontrolnych (S256, 8 B) `embed_repair` był tańszy w 3 próbach (łącznie 44 z 106 320 bloków).
7. **Odczyt.** Odbiorca znajduje te same nośniki, porządkuje je kluczem i czyta symbole, pomijając ósemki. Przyjmuje pierwszy nonce, dla którego długość pasuje i zgadza się CRC. Zły klucz albo zły początek obszaru daje `ValueError`.

## Dlaczego odbiorca znajdzie te same nośniki

Zmiana stanu zachowuje kształt, rozmiar i Y skupiska. Zachowuje też jego kamienną otoczkę i margines od brzegu. Zamienia wyłącznie stare miejsca skupiska oraz kamień, którego otoczka nie dotyka niczego poza kamieniem, w kamień lub węgiel. Żadne inne skupisko nie dotyka zmienianych bloków, więc zbiór nośników, ich klucze kształtu i kolejność są takie same przed osadzeniem i po nim. Rozszerzony test sprawdza to na każdym osadzeniu.

## API

```python
from mcstego import coal
stego, report = coal.embed(codes, origin, key, b"wiadomosc")   # CapacityError, gdy się nie mieści
stego, report = coal.embed_repair(codes, origin, key, b"wiadomosc")  # z naprawą konfliktów; report.budget_hit
assert coal.extract(stego, origin, key) == b"wiadomosc"         # ValueError przy złym kluczu
coal.max_message_bytes(codes, origin, key)  # empiryczna pojemność (zależy trochę od treści wiadomości)
coal.changed_cells(codes, stego)            # zmienione bloki; błąd, jeśli coś poza coal_ore <-> stone
```

`prepare(codes, key)` liczy nośniki i ich dozwolone stany raz. Wynik można podać jako `_prepared` do kilku wywołań `embed` i `embed_repair`. Oba planery zapisują wiadomość w tym samym kanale i czyta ją ten sam `extract`.

## Uruchomienie

Testy jednostkowe (potrzebny NumPy):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest tests.test_coal -v
```

Szybkie sprawdzenie na zrzuconych światach (`runs/cache/*.npz`, tworzone przez `scripts/dump_codes128.py`): `experiments/protokol/run_trials.py trials.csv proba.csv --limit 4` (opis w `experiments/protokol/README.md`).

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

## Wyniki

Obszar 256×64×256, Y 0–63, 30 światów, 270 obszarów (`experiments/wykrywalnosc/results/s256_*`):

- **Poprawność.** Wszystkie 2767 osadzeń, które się zmieściły (z 2969 prób dla 4, 8 i 16 B, MAX i MAXFIT), odczytano poprawnie. Nośniki niezmienne, tylko `coal_ore` ↔ `stone`, 0 bloków przy powietrzu lub wodzie, zły klucz odrzucony.
- **Pojemność (MAXFIT, k1).** Średnio 23,0 B (mediana 24 B, 10. percentyl 14 B); 8 B mieści się w 99,0% obszarów, 16 B w 82,8%. Około 7,3 zmienionego bloku na bit.
- **Wykrywalność (AUC, leave-one-world-out).** E1 LR 0,506 przy 8 B i 0,516 (0,507–0,525) przy MAXFIT, czyli mały, ale mierzalny sygnał; E1 GB 0,48. E2 i E4: 0,500, bo kanał z definicji zachowuje liczbę węgla na każdym Y i nie zostawia artefaktów (testy niezmienników, nie niezależne detektory). E3 przy 8 B 0,594, ale te same skupiska przed ruchem dają wobec nośników 0,597, a skupisk przed ruchem i po ruchu nie da się odróżnić (0,497): to efekt wyboru skupisk przez planer, a nie ślad ruchu (`s256_e3_control_auc.csv`).
- **Planery.** W 216 próbach kontrolnych (8 światów `train`, 8 B, k1–k3) `embed_repair` był tańszy od `embed` w 3 próbach (łącznie 44 z 106 320 zmienionych bloków); pozostałe wyniki identyczne.

Pomiary na mniejszych obszarach (128×64×128, 128³, 64³; 15 366 osadzeń, wszystkie odczytane; jedna kolizja CRC-16 przy złym kluczu, zgodnie z oczekiwaną częstością około 16·2⁻¹⁶ na odczyt) są w `archive/test-rozszerzony-v4/`. Ograniczenie CRC-16 opisuje `docs/PRZEGLAD_KODU.md`, punkt 1.
