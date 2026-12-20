# Protokół badań: porównanie algorytmów ukrywania w kanale przesuwania skupisk węgla

Wersja 1.1, 2026-12-20 (zmiany względem 1.0 w historii wersji na końcu). Dokument zamraża ustawienia porównania algorytmów ukrywania przed rozpoczęciem prac nad algorytmami i przed otwarciem splitu `test`. Każda późniejsza zmiana trafia na koniec dokumentu jako nowa wersja z datą, opisem i powodem. Po pierwszym użyciu splitu `test` protokołu nie wolno już zmieniać; zmiany po teście opisuje się w pracy jako analizy dodatkowe.

Pomiary, na których opierają się decyzje, są wymienione z plikami źródłowymi. Przewidywania są oznaczone jako hipotezy.

## 1. Pytanie badawcze i model obserwatora

- **Pytanie.** Który algorytm wyboru zmian (losowy, DP, greedy, beam search, algorytm ewolucyjny, PPO) daje najmniej wykrywalne osadzenie przy tym samym kanale, tych samych obszarach i tych samych wiadomościach, i jakim kosztem w liczbie zmienionych bloków.
- **Obserwator.** Gracz lub analityk, który ogląda albo mierzy rozmieszczenie węgla w świecie i nie zna ziarna świata ani klucza. Obserwator znający ziarno (mogący odtworzyć oryginalny świat) jest poza zakresem pracy.
- **Charakter pracy.** Porównanie algorytmów ukrywania z użyciem kilku oceniających o różnych założeniach, a nie dowód bezpieczeństwa steganograficznego.

## 2. Światy i ich role

Wszystkie światy: Minecraft Java 1.21.5 z zamrożonego toolchainu (`docs/WORLD_GENERATION.md`). Jednostką podziału jest świat.

| Split | Światy | Do czego | Czego nie wolno |
|---|---|---|---|
| `train` | 8 (`config/seeds.public.json`) | trening RL, detektora w koszcie i detektorów z etapu 4 | wyciągać końcowych wniosków |
| `validation` | 2 (`config/seeds.public.json`) | wybór λ, hiperparametrów, szerokości beam, wczesne zatrzymanie | trenować |
| `extended` | 20 (`config/seeds.extended.json`) | porównania w trakcie pracy, przedziały ufności, analiza błędów | dobierać hiperparametry |
| `test` | 3 zapieczętowane + 10 nowych (`test-004..013`, zobowiązania w `config/seeds.public.json`) | jedna końcowa ewaluacja | używać przed zamrożeniem algorytmów |

**Rozszerzenie zbioru testowego (decyzja z 2026-12-19).** Przy 3 światach przedziały ufności liczone po światach byłyby bardzo szerokie: średnia liczba nośników na świat różni się między światami kilkukrotnie (pomiar w obszarach 128×64×128: od 14 do 33). Dlatego do 3 zarejestrowanych światów `test` dochodzi 10 nowych:

1. Seedy losuje się z CSPRNG systemu (`secrets.randbits(64)`), odrzucając tylko zero, duplikaty i seedy innych splitów, bez oglądania światów.
2. W repozytorium zapisuje się wyłącznie zobowiązania SHA-256 (schemat `mcstego-test-seed-commitment-v1`, jak dla `test-001..003`), a seedy trafiają do pliku prywatnego poza repozytorium (`scripts/add_test_commitments.py`; zarejestrowane 2026-12-20). Wpisy nowego pliku prywatnego dołącza się do pliku prywatnego `test-001..003`, bo odblokowanie testu wymaga wszystkich identyfikatorów w jednym pliku.
3. Światy generuje się dopiero po zamrożeniu algorytmów (punkt 9), tą samą procedurą co `test-001..003`, z jawną flagą odblokowania testu.

## 3. Obszar

- **Rozmiar: 256×64×256 bloków (X×Y×Z), Y 0–63.**
- **Ewaluacja:** stała siatka w regionie świata X, Z ∈ [−256, 256), krok 128 w X i Z, czyli 9 obszarów na świat (obszary zachodzą na siebie; dlatego bootstrap jest po całych światach).
- **Trening:** dopuszczalne obszary w losowych położeniach, wyłącznie w światach `train`.

Uzasadnienie (pomiary obecnego kanału na 30 światach, klucz k1, MAXFIT; `experiments/wykrywalnosc/results/` i `archive/test-rozszerzony-v4/results/`):

| Obszar | Pojemność: średnia (mediana; 10. percentyl) | CV między światami | Zmiany na bit | E1 LR przy MAXFIT |
|---|---|---|---|---|
| 128×64×128, Y 0–63 | 4,7 B (5; 1) | 0,34 | 10,4 | 0,511 |
| 128×128×128, Y 0–127 | 10,2 B (7; 1) | 0,72 | 9,6 | 0,514 |
| **256×64×256, Y 0–63** | **23,0 B (24; 14)** | **0,24** | **7,3** | **0,516 (0,507–0,525)** |

W obszarach o wysokości 128 około 39% nośników leży w Y 64–127, a ich liczba ma korelację 0,97 z liczbą bloków stałych w tej warstwie, więc pojemność wysokich obszarów zależy od gór. Obszar 256×64×256 ma pojemność w każdym z 270 obszarów (minimum 7 B) i nie jest bardziej wykrywalny niż mniejsze obszary (sekcja 7).

## 4. Kanał i metody

- **Kanał: ROT+V2h** (w historii zmian: v4.1), `src/mcstego/coal.py`, opis `docs/KANAL_WEGLA.md`. Parametry kanału (definicja nośnika, do 15 różnych stanów alternatywnych, symbol HMAC mod 9 z „pomiń”, ramka 24-bitowa z CRC-16, 16 nonce’ów) są zamrożone. Algorytmy różnią się wyłącznie tym, jak wybierają nonce i stan każdego nośnika spośród stanów dających wymagany symbol albo „pomiń”.
- **Wspólne zasady dla wszystkich algorytmów.** Lista stanów nośnika nie zawiera powtórzeń: stany o tym samym zbiorze bloków (np. obrót symetrycznego skupiska równy przesunięciu) liczy się raz (`states`). Legalność ruchu sprawdza jedna funkcja (`_apply`): każdy ruch jest sprawdzany na mapie z już wykonanymi wcześniejszymi ruchami, a kolizja dwóch przesuniętych skupisk wskazuje oba nośniki. Każdy algorytm kończy pełnym odczytem i kontrolą niezmienników (sekcja 7).
- **Punkty odniesienia:**
  - *losowy dopuszczalny*: losowy stan spośród dopuszczalnych, pierwszy nonce, dla którego przypisanie istnieje;
  - *DP-zmiany* (`embed`): programowanie dynamiczne minimalizuje liczbę zmian przy niezależnych możliwościach wyboru dla poszczególnych nośników. Konflikty przestrzenne między przesuniętymi skupiskami sprawdza się po planowaniu; plan z konfliktem jest odrzucany. Procedura zwraca najtańszy zweryfikowany plan spośród 16 nonce’ów i nie gwarantuje minimum globalnego. Pozostaje punktem odniesienia, a wyniki uzyskane nim wcześniej zachowują ważność;
  - *DP-naprawa* (`embed_repair`): ta sama procedura, ale plan z konfliktem jest naprawiany metodą podziału i ograniczeń. Każdy poprawny plan nie zawiera co najmniej jednego z dwóch kolidujących wyborów, więc przeszukuje się obie gałęzie (bez wcześniejszego i bez późniejszego wyboru) i ponownie uruchamia DP. Koszt DP w gałęzi jest dolnym ograniczeniem, więc gałęzie, które nie mogą poprawić najlepszego planu, są pomijane. Budżet: 50 uruchomień DP na nonce. Jeśli żaden nonce nie wyczerpie budżetu (`budget_hit` = fałsz), wynik jest najtańszym poprawnym planem całej procedury przy danych nośnikach i stanach. Raportuje się liczbę uruchomień DP i czas;
  - *B0*: algorytm z pracy inżynierskiej w nowej wersji działającej na tablicy kodów bloków w pamięci (nowy plik; `src/mcstego/strategies/b0.py` zostaje bez zmian). B0 ma inny kanał, więc porównuje się go na poziomie kanału: te same obszary, te same wiadomości, ci sami oceniający. Wersja na tablicy kodów musi dawać te same sloty i bity co obecne B0 na wspólnym przykładzie.
- B0 ma inny kanał, więc jego wynik pokazuje różnicę między całymi metodami i raportuje się go oddzielnie. Wkład algorytmów wyboru (w tym RL) ocenia się wyłącznie wewnątrz kanału ROT+V2h.
- **Algorytmy porównywane:** greedy, beam search, algorytm ewolucyjny, PPO, wszystkie minimalizujące koszt J (sekcja 5) przy tym samym budżecie liczby ocen J na obszar.

## 5. Funkcja kosztu

Koszt „liczba zmienionych bloków” jest sumą po skupiskach z wyjątkiem rzadkich konfliktów przestrzennych, a DP-naprawa znajduje dla niego minimum całej procedury (pomiar: w 216 próbach kontrolnych DP-zmiany było droższe w 3 próbach, łącznie o 44 z 106 320 zmienionych bloków, najwyżej o 5,7% w jednej próbie). Inne algorytmy mogłyby co najwyżej powtórzyć ten wynik. Dlatego koszt ma składnik, który nie rozkłada się na sumę po skupiskach:

```text
J = λ · C + (1 − λ) · D
C = (zmienione bloki / bity wiadomości) / C_ref
D = wynik detektora zastępczego dla obszaru po zmianie, w [0, 1]
```

- `C_ref` to średnia liczba zmian na bit planera DP-zmiany na światach `train` (dla 8 B), ustalona raz.
- **Detektor zastępczy D** to średnia z dwóch modeli regresji logistycznej, trenowanych tylko na `train` i zamrożonych przed etapem 3:
  - *D_obszar*: cechy obszaru oceniającego E1; negatywy to obszary bez wiadomości, pozytywy to osadzenia losowe i DP-zmiany;
  - *D_skupiska*: średni wynik modelu na cechach skupiska E3 dla skupisk zmienionych przez algorytm; model uczy się na parach tych samych skupisk przed ruchem (negatywy) i po ruchu (pozytywy), z osadzeń losowych i DP-zmiany. Mierzy więc ślad przesunięcia, a nie to, które skupiska wybrano. Obserwator nie wie, które skupiska zmieniono, więc nagradzanie wyboru „typowych” skupisk nie zmniejszałoby realnej wykrywalności (kontrola: skupiska przed ruchem i po ruchu nie różnią się, AUC 0,497).
- **Warianty D.** Porównuje się dwa warianty: *D_obszar* samodzielnie oraz średnią *D_obszar* i *D_skupiska*. Wariant główny to średnia; wariant z samym D_obszar pokazuje, czy składnik skupisk pomaga. Ostateczny detektor (etap 4) ocenia cały obserwowany obszar bez informacji o liście zmian.
- **λ = 0,5**, ustalone z góry dla wszystkich algorytmów. Analiza wrażliwości: λ = 0,25 i 0,75 dla wszystkich algorytmów. Raportuje się rozrzut obu składników (odchylenie standardowe C i D na `train` dla osadzeń losowych i DP-zmiany), żeby było widać, jaką część J faktycznie kontroluje każdy składnik.
- **Kontrola przed algorytmami optymalizującymi J (przed treningiem PPO).** Na mapach rozwojowych dla każdego obszaru zbiera się kilka poprawnych planów o identycznym koszcie C (DP-naprawa z wymuszoną inną decyzją, zachowującą symbol i koszt). Sprawdza się, czy D różni te plany stabilnie: modele D uczone na różnych podzbiorach światów `train` (ponowne uczenie, nie powtórzenie predykcji tego samego modelu) powinny podobnie porządkować alternatywy w tym samym obszarze. Miara: korelacja rang ocen alternatyw między modelami oraz rozrzut D między alternatywami w porównaniu z rozrzutem między modelami. Jeśli różnice mieszczą się w niepewności modelu, optymalizacja J nie ma czego poprawiać względem DP i wynik ten raportuje się przed decyzją o pełnym treningu PPO.
- **Hipoteza:** optymalizacja D obniży AUC względem DP-zmiany niewiele, bo DP-zmiany jest już blisko 0,5 dla E1; różnice mogą być widoczne dopiero wobec silnego detektora z etapu 4.

Detektor w koszcie nie może być jedynym sprawdzianem: algorytm może nauczyć się jego słabości. Dlatego D jest trenowany raz i zamrożony, końcowe wyniki podaje się dla wszystkich oceniających, a E1 LR, najbliższy D, traktuje się jako miarę pomocniczą.

## 6. Wiadomości i klucze

- **Tabela prób.** Przed pomiarami zapisuje się raz plik `trials.csv` (`experiments/protokol/trials.py`): identyfikator próby, świat, obszar, klucz, długość, treść (hex). Każda metoda i każda kontrola (także E3) czyta wiadomości wyłącznie z tej tabeli. Treść pochodzi z licznika SHA-256 o ziarnie `(protokol-1.1, świat, z, x, długość)`, niezależnie od kolejności wierszy i innych losowań; losowanie skupisk do analizy cech ma osobny generator.
- Długości: **8 B** (porównanie główne; mieści się w 99,0% obszarów), **16 B** (wspólna długość przy dużym obciążeniu) oraz **MAXFIT** (pojemność: najdłuższy prefiks wspólnej 128-bajtowej wiadomości, który dana metoda zmieści, szukany skracaniem o 1 B).
- Klucze: k1, k2, k3 dla 8 i 16 B, z **tymi samymi bajtami** dla trzech kluczy w obszarze; k1 dla MAXFIT.
- Wyniki z przebiegów przed wersją 1.1 (`experiments/wykrywalnosc/results/`, `archive/test-rozszerzony-v4/results/`) zachowuje się bez zmian jako wyniki historyczne; porównania według wersji 1.1, także dla DP-zmiany, liczy się od nowa na tabeli prób.
- Osadzenie, które się nie mieści, zapisuje się jako brak pojemności i nie zastępuje innym obszarem. Przy MAXFIT obszar bez zapisu ma długość 0 i pozostaje w mianowniku.

## 7. Oceniający i miary

Oceniający są zdefiniowani w `experiments/wykrywalnosc/` (`features.py`, `evaluators.py`, `detect.py`):

| Oceniający | Co mierzy | Model |
|---|---|---|
| E1 analityk | około 99 cech obszaru (histogramy skupisk, układy węgla, rozkład w Y) | LR i gradient boosting, leave-one-world-out |
| E2 gracz | liczby artefaktów widocznych dla gracza (dziury w skale i przy późniejszych rudach, drobne skupiska, wypustki, węgiel w innej skale); test niezmienników | bez uczenia |
| E3 x-ray | cechy pojedynczego zmienionego skupiska wobec naturalnych nośników metody | gradient boosting, leave-one-world-out |
| E4 statystyk | gęstość węgla i jej rozkład w Y; test niezmienników | LR i gradient boosting |
| silny detektor (etap 4) | do ustalenia w etapie 4 na `train` i `validation`; zamrażany przed testem | — |

E2 i E4 mierzą własności, które kanał zachowuje z definicji (liczba węgla na każdym Y, brak artefaktów), więc wynik 0,500 potwierdza zachowanie tych własności, a nie jest niezależnym dowodem niewykrywalności. Jako detektory w ścisłym sensie traktuje się E1, E3 i silny detektor. Dawny „oceniający E5” to miary kosztu (niżej).

Miary dla każdego algorytmu (`experiments/protokol/run_trials.py` zapisuje jeden wiersz na próbę i metodę):

- **wynik kodera dla właściwego klucza**, w trzech kategoriach: brak pojemności, błąd odczytu (odczyt zgłasza błąd albo zwraca inne bajty), poprawny odczyt (wymagane: brak błędów odczytu);
- **wynik dla błędnego klucza**: odrzucenie albo błędna akceptacja (wymagane 0 błędnych akceptacji w próbie; znany wyjątek CRC-16, sekcja 10);
- **niezmienniki**: zmiany tylko węgiel ↔ kamień, ta sama lista nośników i ich kolejność, ta sama liczba węgla na każdym Y, 0 zmian przy powietrzu lub wodzie;
- **koszt**: J, zmiany na bit, liczba dostępnych nośników, użytych symboli, pominięć i przesuniętych skupisk, czas całej procedury, liczba uruchomień DP i ocen J;
- **miara dodatkowa** `changed_chunk_y`: liczba liczników węgla chunk × Y, które się zmieniły (skupisko przekraczające granicę chunka przenosi węgiel między chunkami; obserwator bez ziarna nie zna liczników sprzed zmiany, więc nie jest to warunek kanału);
- AUC każdego oceniającego z 95% przedziałem (bootstrap po światach, 500 powtórzeń).

**Agregacja.** Wynik główny przy 8 B: AUC na wszystkich trzech kluczach razem, z bootstrapem po światach. Odsetek powodzeń liczy się na wszystkich próbach; jakość (koszt, AUC) parami na próbach udanych dla obu porównywanych metod. Wszystkie miary podaje się też według świata. Trudniejszych światów nie usuwa się. Przy małej liczbie światów (np. 2 w `validation`) przedziały oznacza się jako orientacyjne; obniżenie progu liczby prób nie zwiększa liczby niezależnych światów.

**Porównania.** Każdy algorytm parami z DP-zmiany na tych samych obszarach i wiadomościach; test permutacyjny po światach (10 000 permutacji) dla różnicy AUC i różnicy zmian na bit; korekta Holma dla wszystkich porównań jednej miary. **Miara główna:** AUC silnego detektora przy 8 B. Pozostałe miary są drugorzędne.

**Punkt wyjścia (pomiar, 256×64×256, 30 światów, k1, DP-zmiany):**

| Wiadomość | E1 LR | E1 GB | E2 | E3 | E4 |
|---|---|---|---|---|---|
| 8 B | 0,506 (0,502–0,510) | 0,481 | 0,500 | 0,594 (0,587–0,601) | 0,500 |
| MAXFIT | 0,516 (0,507–0,525) | 0,476 | 0,500 | 0,502 (0,499–0,505) | 0,500 |

E3 przy 8 B jest skutkiem wyboru skupisk, a nie śladu ruchu: te same skupiska przed przesunięciem, bez żadnej zmiany, dają wobec nośników 0,597, a skupisk przed ruchem i po ruchu nie da się odróżnić (0,497). Wyniki E3 interpretuje się zawsze razem z tą kontrolą (`experiments/wykrywalnosc/e3_control.py`). Wszystkie 2767 osadzeń, które się zmieściły (z 2969 prób dla 4, 8 i 16 B, MAX i MAXFIT), odczytano poprawnie.

## 8. Etapy

1. Zamrożenie protokołu (ten dokument) i zarejestrowanie zobowiązań dla 10 nowych seedów testowych (wykonane 2026-12-20).
2. Punkty odniesienia: losowy, DP-zmiany, DP-naprawa, B0 na tablicy kodów; detektor zastępczy D (oba warianty) i `C_ref`; kontrola rozróżniania alternatyw o równym koszcie (sekcja 5).
3. Greedy, beam search, algorytm ewolucyjny i PPO dla J; hiperparametry i budżet ocen J ustalane na `validation` i dopisywane do protokołu jako kolejna wersja przed porównaniem na `extended`.
4. Silny detektor trenowany na wynikach wszystkich algorytmów z `train`, oceniany na `validation` i `extended`; zamrożenie.
5. Koewolucja: na przemian algorytm ukrywania optymalizuje J z bieżącym detektorem, a detektor uczy się na nowych przykładach, 5–10 rund. Raportuje się AUC bieżącego detektora, detektora z rundy 0, oceniających E1–E4 i miary kosztu.
6. Końcowa ewaluacja na `test` (punkt 9).

## 9. Końcowa ewaluacja

Przed otwarciem testu muszą być zamrożone i zapisane w repozytorium: implementacje wszystkich algorytmów, λ, `C_ref`, detektor D, hiperparametry, checkpointy PPO, silny detektor, budżet ocen J, skrypty ewaluacji i ten protokół. Modele oceniających (cechy, skalowanie, wytrenowane modele) i statystyki referencyjne E2 zapisuje się do plików po etapie 4. Na teście wolno tylko wczytać te pliki i liczyć predykcje; procedura leave-one-world-out (`detect.oof_scores`), która uczy model na pozostałych światach przekazanej tabeli, służy wyłącznie analizie rozwojowej i nie jest uruchamiana na teście. Następnie:

1. generacja `test-001..003` i 10 nowych światów testowych z weryfikacją zobowiązań;
2. jedno uruchomienie wszystkich algorytmów na stałej siatce obszarów (sekcja 3) z wiadomościami z sekcji 6;
3. raport wszystkich miar z sekcji 7, bez zmian po obejrzeniu wyników.

## 10. Znane ograniczenia

- **CRC-16 w ramce.** Zły klucz może zostać przyjęty z prawdopodobieństwem około 16 · 2⁻¹⁶ ≈ 2,4 · 10⁻⁴ na odczyt (1 przypadek w 15 366 próbach w teście na 30 światach). Ramka zostaje bez zmian; ograniczenie opisuje `docs/PRZEGLAD_KODU.md`.
- **Ślepa uliczka DP.** Nośnik z kilkoma dozwolonymi stanami wcześnie w kolejności klucza może uniemożliwić osadzenie dla wszystkich 16 nonce’ów mimo wielu nośników. Zależy to też od treści wiadomości (obszar train-006 z 81 nośnikami: 0 B dla jednej wiadomości, 11 B dla innej).
- **Efekt wyboru w E3.** Planer wybiera skupiska o innych cechach niż przeciętny nośnik. Kontrola pokazuje, że to cecha wybranych skupisk, a nie ślad zmiany, ale algorytmy różniące się wyborem skupisk będą miały różne E3 z tego powodu.
- **DP-zmiany nie jest optimum globalnym.** W 216 próbach kontrolnych (8 światów `train`, S256, 8 B, k1–k3) 20 prób miało co najmniej jeden plan z konfliktem, a w 3 próbach DP-naprawa znalazła tańszy plan: 502 → 488, 454 → 428 i 536 → 532 zmienionych bloków. Te trzy przypadki są testami regresji (`tests/test_coal_v4.py`).
- **Liczba światów.** 30 światów rozwojowych i 13 testowych; obszary jednego świata zachodzą na siebie, więc efektywną liczbą obserwacji jest liczba światów.

## 11. Odtwarzanie pomiarów z sekcji 3 i 7

Wyniki dla 256×64×256 (`experiments/wykrywalnosc/results/s256_*`) odtwarzają skrypty z `experiments/wykrywalnosc/` z domyślnym rozmiarem S256 (`MCSTEGO_SIZES`, opis w `experiments/wykrywalnosc/README.md`). `v4_eval.py` kończy się błędem, jeśli w danych brakuje wierszy dla oczekiwanego rozmiaru. Pomiary według wersji 1.1 wykonuje `experiments/protokol/` (`trials.py`, `run_trials.py`).

## Historia wersji

| Wersja | Data | Zmiana |
|---|---|---|
| 1.0 | 2026-12-20 | pierwsza wersja: obszar 256×64×256, koszt J, test 3 + 10 światów, B0 na tablicy kodów |
| 1.1 | 2026-12-20 | nazwy plików bez numerów wersji (`coal.py`, `experiments/wykrywalnosc/`); po niezależnej kontroli kodu i 216 prób: DP-zmiany opisany jako optimum przy niezależnych wyborach, nie globalne; nowy punkt odniesienia DP-naprawa; wspólne zasady legalności i stany bez powtórzeń; D_skupiska uczone na parach przed/po ruchu; dwa warianty D; λ = 0,5 ustalone z góry (wrażliwość 0,25 i 0,75) zamiast wyboru pod algorytm ewolucyjny; kontrola rozróżniania alternatyw o równym koszcie przed PPO; tabela prób z tymi samymi bajtami dla k1–k3, 16 B jako wspólne obciążenie, MAXFIT z zerami; kategorie wyników kodera; E2 i E4 jako testy niezmienników, E5 jako miary kosztu; zamrożone modele na teście; zarejestrowane zobowiązania `test-004..013` |
