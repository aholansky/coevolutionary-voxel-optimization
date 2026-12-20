# Historia zmian metody ukrywania

Dokument opisuje, jak doszło do obecnej metody (kanał ROT+V2h, w tej historii oznaczony jako v4.1; w kodzie i nazwach plików występuje bez numeru wersji): co zmieniano, dlaczego i co pokazały pomiary na każdym etapie. Pomiary są oddzielone od hipotez. Kod i wyniki wcześniejszych etapów są w `archive/`, a stan repozytorium sprzed porządków w commicie `134a316`.

Wszystkie światy to Minecraft Java 1.21.5 z zamrożonego toolchainu (`docs/WORLD_GENERATION.md`). Split `test` (13 światów: 3 + 10 zarejestrowanych 2026-12-20) nie został wygenerowany ani użyty.

## Spis etapów

| Etap | Kanał | Co ukrywa informację | Główny wniosek | Kod |
|---|---|---|---|---|
| 0 | B0 | stan bloku w slotach wybranych regułą z inżynierki | działa w prawdziwym zapisie świata; baseline | `src/mcstego/strategies/b0.py` |
| 1 | v1, v2 | parzystość liczby rud w grupach 4 bloków | nadawca może wybierać zmiany; PPO nie pokonał prostych metod | `archive/v1-v2-parzystosc-rl/` |
| 2 | v3, v3.1 | zamiana węgla z kamieniem w parach sąsiednich bloków | poprawny odczyt, ale łatwo wykrywalny (AUC do 0,96) | `archive/v3-pary-wegla/` |
| 3 | porównanie metod | 14 metod, 5 oceniających | całe skupiska przesuwane lub obracane są niewykrywalne | `archive/porownanie-metod/` |
| 4 | v4.0 | przesunięcie lub obrót całego zakopanego skupiska | poprawne na 30 światach; słaby sygnał E1 | commit `134a316`, `archive/test-rozszerzony-v4/results/ext30_*` |
| 5 | v4.1 | jak v4.0 + odstęp 2 bloków od innego węgla, krótsza ramka | sygnał E1 usunięty; obecna metoda | `src/mcstego/coal.py` (do 2026-12-20 `coal_v4.py`), `archive/test-rozszerzony-v4/results/v41_*` |

## Etap 0: B0, baseline z pracy inżynierskiej

- **Co to jest.** Algorytm z pracy inżynierskiej przeniesiony do `src/` bez zmiany reguł. Sloty wybiera warstwa Y i spirala kwadratowa, a model `P(coal | Y)` decyduje, które bloki są slotami.
- **Pomiar.** Test integracyjny na kopii `train-001` (`docs/B0_ROUNDTRIP.md`): 256 bitów zapisanych serwerem vanilla i odczytanych z plików `.mca` po zamknięciu procesu.
- **Wniosek.** B0 jest punktem odniesienia, a nie metodą uznaną za niewykrywalną. Oczekiwana częstość rudy po osadzeniu to `p_after = (1 - q) p + q / 2`, więc w historycznej konfiguracji (`q = p`) węgla przybywa.

## Etap 1: kanały parzystości v1 i v2 oraz pilotaż RL

- **v1 (`voxel-parity-v1`).** Kostka 32³ dzielona na podkostki 4³; w każdej pierwsze 4 dozwolone bloki tworzą grupę, a bit to parzystość liczby rud. Dozwolone zamiany: `stone ↔ coal_ore`, `deepslate ↔ deepslate_coal_ore`. Każda zamiana zachowuje zbiór grup, więc odbiorca nie musi znać decyzji nadawcy.
- **Dlaczego v2.** W v1 pierwsze grupy leżały po jednej stronie kostki (0/32 epizodów pokrywało wszystkie osiem oktantów). v2 bierze grupy na zmianę z ośmiu oktantów (32/32).
- **Koszt.** Suma kwadratów zmian liczby rud w oknach 8³ (`window_cost.py`), liczona dokładnie przez wkłady pojedynczych zmian i par.
- **Pomiar (train-001, 32 epizody po 32 bity).** 0 błędnych bitów we wszystkich metodach. W pilotażu PPO (32 768 kroków) koszt był o 4,92% wyższy niż greedy; najlepszy był beam search (`archive/v1-v2-parzystosc-rl/docs/`).
- **Wniosek.** Problem decyzyjny przy tym koszcie jest mały i lokalny, więc dokładne lub zachłanne przeszukanie wystarcza. RL ma sens dopiero przy celu nielokalnym, np. z detektorem. Sama parzystość dodaje i usuwa pojedyncze rudy, co zmienia statystyki węgla.

## Etap 2: zamiany w parach (v3 i v3.1)

- **Pomiar wyjściowy (`pomiary_wegla/`).** 8 światów treningowych: rozkład węgla według Y, rozmiary skupisk, pojemność par. Reguły generatora 1.21.5 opisuje `docs/REGULY_WEGLA_JAVA_1.21.5.md` (parametry `ore_coal_upper` i `ore_coal_lower` sprawdzone z danymi gry). Dla Y 0–63 działa tylko `ore_coal_lower` (50% odrzuceń przy kontakcie z powietrzem).
- **v3.** Węgiel przesuwany o 1 blok w poziomie w obrębie pary kamień–węgiel; liczba węgla na każdym Y każdego chunka bez zmian. Odczyt: 516 obszarów, 10 256 bitów, 0 błędów.
- **Przegląd v3 i v3.1.** Znalezione problemy i poprawki:
  - opuszczone miejsce mogło stać się „dziurą z kamienia” w granicie lub innej rudzie (generator stawia węgiel po skałach, a przed żelazem itd.); v3.1 dopuszcza tylko sąsiadów kamień lub węgiel;
  - wszystkie pary leżały wzdłuż jednej osi; v3.1 używa szachownicy chunków X/Z i kolejności z klucza.
  - Mimo poprawek losowe akcje v3 zmniejszały liczbę styków ruda–ruda w 390 z 391 kostek (średnio −10,4 z 1961). Pilot v3.1 (8 światów, 64³, 16 bitów): koszt J dla random 32,2, greedy 19,2, exact 15,5.
- **Porównanie rozmiaru obszaru (`porownanie-rozmiarow/`).** 128×64×128 wygrało z 64³: obszar użyteczny w 100% wobec 58,6%, 0 błędów w 4918 zapisach, AUC prostego detektora 0,579 wobec 0,646.
- **Kluczowy pomiar.** W naturalnych parach ruda leży po stronie z większą liczbą sąsiadów węgla w 83,7% przypadków (remis 15,0%, słabsza strona 1,3%). Zamiany przenoszą rudę na słabszą stronę (greedy 56%, random 83%). Detektor „słabej strony”, który nie zna klucza, osiąga AUC 0,958 (64³) i 0,864 (128×64×128).
- **Wniosek.** Przesuwanie pojedynczych bloków zostawia lokalny ślad, którego nie usuwa wybór kosztu. Trzeba zmienić jednostkę zmiany.

## Etap 3: porównanie metod

- **Model zagrożenia (decyzja 2026-12-19).** Obserwator nie zna seedu świata. Rozmieszczenie ma wyglądać naturalnie dla gracza, który bada świat. Liczba węgla może się zmieniać. Praca porównuje algorytmy ukrywania, więc ocenia je kilku oceniających o różnych potrzebach.
- **Oceniający** (te same od tego etapu):
  - E1 analityk: uczenie maszynowe na około 99 cechach obszaru (LR i gradient boosting, leave-one-world-out);
  - E2 gracz: zliczenie rzeczy, które gracz może zauważyć przy kopaniu (bez uczenia);
  - E3 prześwietlenie: klasyfikator pojedynczego skupiska;
  - E4 statystyk: bezwzględne gęstości i profil Y;
  - E5 koszt: pojemność, zmienione bloki na bit, czas.
- **Runda 1 (`archive/porownanie-metod/runda1/`).** Pary v3.1 (AUC 0,77 przy 128 i 16 bitach, 0,87 przy 64³), przesuwanie całych skupisk V2/V2h, regeneracja skupisk kopią generatora, pełna przebudowa (wyzerowanie i ponowne rozmieszczenie węgla według reguł). V2h, czyli przesunięcie zakopanego skupiska o 1 blok w poziomie: AUC ≤ 0,519 we wszystkich wariantach, zbiór nośników niezmienny 800/800. Przebudowa z regułami: AUC 0,84; z kształtami z biblioteki vanilla 0,69; z dopasowaniem rozmiaru i wysokości 0,61.
- **Runda 2 (`archive/porownanie-metod/runda2/`).** 14 metod. Zwycięzca ROT+V2h: przesunięcie o 1 blok albo obrót lub odbicie względem osi pionowej, 15 stanów i 3 bity na skupisko, AUC 0,48–0,52 u wszystkich oceniających, 88 bitów na obszar 128×64×128 (V2h: 64). Złagodzone reguły łapie E3 (0,73), dodawanie i usuwanie skupisk łapie E4 (0,92–0,95), wzrost skupisk i pary v3.1 łapie E3 (0,90).
- **Wniosek.** Zmiana, która przenosi całe naturalne skupisko w kamieniu bez zmiany kształtu, Y i liczby bloków, nie zostawia śladu widocznego dla żadnego z oceniających.

## Etap 4: v4.0, wdrożenie ROT+V2h

- **Co powstało.** `coal_v4.py` z prawdziwym koderem: nośniki to zakopane skupiska `coal_ore` ≥ 5 z kamienną otoczką, marginesem 2 i jedynym w obszarze kształtem; kolejność z HMAC klucza; symbol to HMAC(klucz, nonce, położenie) mod 9 z wartością 8 jako „pomiń” (wet paper); 16 nonce'ów i dokładny planer DP.
- **Dane.** 20 nowych światów (split `extended`, seedy z CSPRNG), razem 30 światów i 4860 obszarów w trzech rozmiarach.
- **Pomiar.** 16 516 zapisów: wszystkie odczytane, zbiór nośników niezmienny, zmiany tylko węgiel↔kamień, 0 zmian przy powietrzu lub wodzie. Pojemność MAXFIT: 128×128×128 średnio 13,5 B, 128×64×128 5,4 B, 64³ 0,1 B (w 96% obszarów nic się nie mieści). E2 = E4 = 0,500. E1 LR 0,52–0,54, z przedziałem ufności powyżej 0,5.
- **Diagnoza E1.** Ubywało układów węgiel–kamień–węgiel (nierównowaga −0,28), bo ruch w stronę sąsiedniego skupiska był zabroniony, a ruch od niego nie.
- **Diagnoza E3.** E3 0,58–0,68 okazało się artefaktem testu: negatywy obejmowały skupiska, których metoda nigdy nie wybiera. Kontrola: to samo skupisko przed ruchem i po nim 0,504; po ruchu wobec naturalnych nośników 0,517.

## Etap 5: v4.1, obecna metoda

- **Zmiany.**
  - Reguła odstępu 2: w sześcianie 5×5×5 wokół każdego bloku skupiska nie ma innego węgla, przed ruchem i po nim.
  - Krótsza ramka: długość jako varint (1 bajt do 127 B), 24 bity narzutu zamiast 32.
  - E3 porównuje z naturalnymi nośnikami tej samej metody.
- **Pomiar (te same 30 światów).** 15 366 zapisów, wszystkie odczytane. Zły klucz odrzucony w 15 365 przypadkach; jeden to kolizja CRC-16. MAXFIT: 128×128×128 10,2 B (mediana 7), 128×64×128 4,7 B, 64³ 0,1 B. E1 LR 0,507–0,514, nierównowaga węgiel–kamień–węgiel 0,00. E2 = E4 = 0,500. E3 0,504–0,589 (najwyżej przy 128×128×128 i 8 B; hipoteza: efekt wyboru najtańszych skupisk, kontrola dla v4.1 niewykonana).
- **Koszt poprawki.** Pojemność spadła o około jedną czwartą.

## Etap 6: protokół porównania i niezależna kontrola

- **Obszar i protokół (2026-12-20).** Obszar 256×64×256, Y 0–63, 9 obszarów na świat; `docs/PROTOKOL.md`.
- **Kontrola kodu i 216 prób (8 światów `train`, S256, 8 B, k1–k3).** 209 zapisów, wszystkie odczytane. Planer DP okazał się optymalny tylko przy niezależnych wyborach: przy kolizji dwóch przesuniętych skupisk odrzucał cały nonce. W 20 próbach wystąpił taki konflikt, w 3 istniał tańszy poprawny plan (502 → 488, 454 → 428, 536 → 532 bloków).
- **Zmiany (protokół 1.1).** Nowy planer `embed_repair` (podział i ograniczenia na konfliktach) jako osobny punkt odniesienia obok dotychczasowego DP; lista stanów bez powtórzeń (wyniki DP bez zmian bit w bit); wspólna funkcja legalności ruchu; tabela prób z tymi samymi bajtami dla k1–k3; D_skupiska uczone na parach przed/po ruchu; λ = 0,5 ustalone z góry; kontrola, czy detektor stabilnie rozróżnia plany o równym koszcie, przed treningiem PPO; zobowiązania dla 10 dodatkowych światów testowych.
- **Porządki.** Bieżące pliki bez numerów wersji: `coal_v4.py` → `coal.py`, `docs/COAL_V4.md` → `docs/KANAL_WEGLA.md`, `experiments/v4_extended/` → `experiments/wykrywalnosc/`; tabele v4.0 i v4.1 dla mniejszych obszarów i pilot → `archive/test-rozszerzony-v4/`.

## Otwarte sprawy

- Suma kontrolna ramki: zostaje CRC-16 (decyzja 2026-12-19). Ograniczenie: zły klucz daje losowe bajty w około 1 na 4000 odczytów, a dobry klucz błędny odczyt w do około 1 na 10 000 wiadomości (`docs/PRZEGLAD_KODU.md`, punkt 1).
- Porównanie algorytmów wyboru (losowy, DP, DP-naprawa, greedy, beam, algorytm ewolucyjny, PPO) według `docs/PROTOKOL.md`.
