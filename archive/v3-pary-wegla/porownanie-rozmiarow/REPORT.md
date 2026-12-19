# Kanał v3.1: kostka 64³ czy obszar 128 × 64 × 128 przy 16 bitach

Stan na 19 grudnia 2026 r. Wszystko w pamięci, klucz deweloperski `mcstego-dev-key-1`, wagi kosztu λ = μ = 1, Y = 0–63.

## Werdykt

**Wygrywa obszar 128 × 64 × 128.** Przy tej samej wiadomości (16 bitów) i tej samej liczbie zmian daje się użyć w każdym miejscu każdego świata, a jego ślad statystyczny jest wyraźnie słabszy. Płaci za to czterokrotnie mniejszą gęstością zapisu na jednostkę powierzchni. Czas działania nie rozstrzyga, bo w obu wariantach jest pomijalny. Odporność na uszkodzenia jest słaba w obu wariantach i bez korekcji błędów nie powinna być argumentem za żadnym z nich.

## Co dokładnie zrobiłem

- Światy: 8 treningowych i 2 walidacyjne. Test końcowy pozostał zamknięty. Bloki wczytałem istniejącym czytnikiem z `scripts/v3_pilot.py` i sprawdziłem sumy kontrolne światów przed i po odczycie.
- Podział każdego świata (512 × 512 bloków w poziomie): 64 kostki 64³ albo 16 obszarów 128 × 64 × 128. Każdy duży obszar zawiera dokładnie cztery małe kostki, co pozwala porównywać je parami.
- Kod kanału bez zmian (`src/mcstego/coal_v3.py`). Nowe są tylko skrypty eksperymentu obok.
- Dla każdego obszaru z wystarczającą pojemnością: 3 losowe wiadomości po 16 bitów, strategie `random`, `greedy` i `exact` (optimum, gdy 4^m ≤ 2^20). Razem 4918 zapisów.
- Dla każdego zapisu: odczyt z samej tablicy stego, sprawdzenie zachowanych wielkości (`same_invariants`), zmiany kosztu, styków i cech widocznych dla obserwatora, czasy.
- Odporność: uszkodzenia stego po zapisie strategią `greedy` (wykopanie losowych rud, czyli zamiana na powietrze, oraz tunel 1 × 2 przez cały obszar), potem odczyt.

## Pomiary

### 1. Pojemność i zapas

| | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| Obszary z pojemnością ≥ 16 bitów, trening | 300/512 (58,6%) | 128/128 (100%) |
| To samo, walidacja | 105/128 (82,0%) | 32/32 (100%) |
| Mediana liczby grup (bitów), trening | 17 | 77,5 |
| 10. percentyl liczby grup, trening | 8 | 40 |
| Minimum liczby grup, trening | 1 | 21 |

- Udział użytecznych kostek 64³ silnie zależy od świata: od 87,5% (train-001) do 25,0% (train-007) i 9,4% (train-008). Obszary 128 × 64 × 128 mają 100% w każdym świecie.
- W 23 ze 160 dużych obszarów żadna z czterech kostek 64³ w środku nie miała pojemności, choć sam duży obszar ją miał. We wszystkich czterech kostkach pojemność była w 54 ze 160.
- Duży obszar ma średnio 1,044 razy więcej par niż suma jego czterech kostek (mniej strat na brzegach).
- Wynik 300/512 zgadza się z poprzednim pilotem v3.1 zapisanym w notatkach projektu.

### 2. Poprawność odczytu

| | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| Zapisy (wszystkie strategie, trening + walidacja) | 3529 | 1389 |
| Błędne bity | 0 | 0 |
| Zapisy z naruszoną zachowaną wielkością | 0 | 0 |

### 3. Ślad zapisu

Średnie na zapis, trening i walidacja razem.

| Strategia `greedy` | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| Grupy do odwrócenia m | 8,04 | 8,07 |
| Zmienione bloki | 16,08 | 16,14 |
| Koszt J | 19,13 | 19,62 |
| Zmiana liczby styków ruda–ruda | −5,57 | −5,96 |
| Ta sama zmiana względem wszystkich styków w obszarze | −0,270% | −0,093% |
| Odsetek par kandydujących, które niosą wiadomość | 72,4% | 23,6% |

- Strategia `exact`: J = 15,85 (64³) i 16,57 (128 × 64 × 128). Na wspólnych zapisach `greedy` było gorsze od optimum w 89,4% i 85,3% przypadków.
- Strategia `random`: J = 31,69 i 32,35.
- Liczba styków spadła w 99% zapisów `greedy` w obu wariantach. To znane z wcześniejszego przeglądu przesunięcie kanału. Większy obszar go nie usuwa, tylko rozcieńcza.

### 4. Wykrywalność: proste cechy, bez prawdziwego detektora

Dla każdej cechy liczę przesunięcie po zapisie podzielone przez naturalny rozrzut tej cechy między obszarami tego samego rozmiaru (d, z 95% przedziałem bootstrap), a także AUC pojedynczej cechy: okładki vs stego, jedna wiadomość na obszar, trening.

Najsilniejsza cecha to `pair_ore_deg`: średnia liczba węglowych sąsiadów rudy w parach kandydujących. Obserwator, który zna regułę kanału, ale nie zna klucza, może ją policzyć (sprawdza obie możliwe fazy szachownicy).

| Cecha, strategia | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| `pair_ore_deg`, `greedy`: d | −0,48 [−0,51; −0,45] | −0,28 [−0,32; −0,25] |
| `pair_ore_deg`, `greedy`: AUC | 0,646 [0,632; 0,664] | 0,579 [0,570; 0,597] |
| `pair_ore_deg`, `exact`: AUC | 0,607 [0,594; 0,622] | 0,563 [0,554; 0,582] |
| `pair_ore_deg`, `random`: AUC | 0,767 [0,748; 0,790] | 0,657 [0,634; 0,687] |
| styki na rudę, `greedy`: d | −0,17 | −0,09 |
| odsetek rud z jednym sąsiadem, `greedy`: d | +0,33 | +0,18 |
| udział styków w osi X, `greedy`: d | 0,00 | 0,00 |
| odsetek samotnych rud | bez zmian | bez zmian |

Walidacja potwierdza kierunek: d dla `pair_ore_deg` (`greedy`) wynosi −0,47 dla 64³ i −0,19 dla 128 × 64 × 128.

### 5. Czas (mediany, trening, jeden rdzeń)

| | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| Wyznaczenie par | 0,011 s | 0,046 s |
| Strategia `greedy` | 0,021 s | 0,057 s |
| Strategia `exact` (maksimum) | 0,057 s (1,56 s) | 0,086 s (1,60 s) |
| Odczyt | 0,012 s | 0,046 s |
| Cały zapis `greedy` | 0,045 s | 0,150 s |

### 6. Odporność na uszkodzenia po zapisie

Odsetek zapisów odczytanych bezbłędnie. „Utracone” oznacza, że odbiorca nie znalazł nawet 64 par.

Ta sama bezwzględna szkoda (3 wiadomości × 4 losowania na obszar, trening + walidacja):

| Uszkodzenie | 64³ | 128 × 64 × 128 |
|---|---:|---:|
| 1 wykopana ruda | 77,4% | 91,0% |
| 5 rud | 30,1% | 62,4% |
| 20 rud | 1,0% (11,5% utraconych) | 18,3% (0% utraconych) |
| 1 tunel przez obszar | 88,4% | 91,1% |

Ta sama gęstość szkody na objętość (8 losowań na obszar):

| 64³ | wynik | 128 × 64 × 128 | wynik |
|---|---:|---|---:|
| 1 ruda | 77,7% | 4 rudy | 70,1% |
| 5 rud | 29,4% | 20 rud | 20,2% |
| 20 rud | 1,0% | 80 rud | 0,2% |
| 1 tunel | 89,5% | 2 tunele | 85,3% |

## Interpretacja i hipotezy (do sprawdzenia, nie pomiary)

1. **Słabszy ślad dużego obszaru wynika z rozcieńczenia.** Te same około 16 zmian trafia do czterokrotnie większej objętości i ginie wśród czterokrotnie większej liczby par (76% par to przynęty zamiast 28%). Prosty model uśredniania przewiduje spadek d około √4 = 2 razy. Zmierzyłem 1,7 razy dla `pair_ore_deg`. Ta przewaga istnieje, jeśli obserwator analizuje obszar o rozmiarze z protokołu. Zgodnie z zasadą Kerckhoffsa zakładam, że zna ten rozmiar i siatkę. Jeżeli przeszukuje cały świat albo łączy wiele obszarów, różnica może się zmniejszyć. Rozstrzygnie to dopiero detektor.
2. **Kruchość obu wariantów ma wspólną przyczynę.** Pary są uporządkowane według skrótu z klucza, a wiadomość zajmuje 64 pierwsze. Gdy uszkodzenie usunie albo doda parę przed końcem tego fragmentu, kolejne grupy się przesuwają i odczyt rozjeżdża się do końca. Duży obszar wypada lepiej przy tej samej bezwzględnej szkodzie, bo zniszczona para rzadziej trafia do 64 pierwszych. Przy tej samej gęstości szkody wypada nieco gorzej, bo zbiera więcej uszkodzeń.
3. **Przy tej samej strategii zadanie decyzyjne jest prawie takie samo.** Liczba odwracanych grup i koszty są niemal równe. Dla przyszłego PPO zmiana rozmiaru nie powinna więc ułatwiać ani utrudniać samego wyboru akcji. Duży obszar daje natomiast więcej otoczenia do obserwacji.

## Dlaczego 128 × 64 × 128

- **Dostępność (pomiar):** 100% obszarów wobec 58,6% na treningu. Najmniejszy zapas wynosi 21 grup przy potrzebnych 16. Kostki 64³ prawie nie działają w ubogich światach (train-008: 9,4%). To ważne, bo porównanie strategii ma się odbywać na wspólnych obszarach, a wybieranie tylko bogatych kostek 64³ samo w sobie zawęża i zniekształca próbę.
- **Ślad (pomiar dla prostych cech):** przy tej samej liczbie zmian efekt jest 1,7–2 razy mniejszy, a AUC najsilniejszej cechy spada z 0,646 do 0,579 (`greedy`).
- **Koszt (pomiar):** ta sama liczba zmian i prawie ten sam J, więc nie płacimy więcej zniekształceń.
- **Cena (pomiar):** 16 bitów na 64 chunki zamiast na 16, czyli czterokrotnie mniejsza gęstość. Jeśli ważna jest przepustowość na powierzchnię, ten wybór oznacza świadomą rezygnację z niej na rzecz dostępności i mniejszego śladu.
- **Czas i odporność:** nie rozstrzygają.

## Ograniczenia

- Wykrywalność mierzyłem prostymi, pojedynczymi cechami. Prawdziwy detektor, łączący cechy, wypadnie co najmniej tak dobrze. Liczby AUC są więc dolnym ograniczeniem.
- Jeden klucz deweloperski. Od klucza zależą kolejność par i faza szachownicy, więc pojemność dla innego klucza może się nieco różnić.
- Tylko Y = 0–63, tylko zapis w pamięci, bez ponownego otwarcia świata w grze.
- Uszkodzenia są uproszczone (losowe rudy, proste tunele). To nie są modele zachowania prawdziwego gracza.
- Dla dużego obszaru próba jest mniejsza (128 obszarów treningowych zamiast 300 kostek). Przedziały ufności to uwzględniają.

## Proponowane kolejne kroki

1. Przyjąć 128 × 64 × 128 jako obszar dla integracji z Gymnasium i pierwszego PPO na v3.1.
2. Usunąć systematyczną utratę styków (np. pary symetryczne), bo występuje w obu rozmiarach i to ona daje najsilniejszą cechę.
3. Dodać korekcję błędów albo przypisywanie par do grup, które nie przesuwa całej reszty po utracie jednej pary.
4. Zbudować prosty detektor na cechach `pair_ore_deg`, odsetku rud z jednym sąsiadem i stykach na rudę, a potem powtórzyć to porównanie z nim.

## Pliki

W `mcstego-v3/size-compare/`:

- `dump_codes.py`: odczyt kodów bloków ze światów do `runs/v3-size-compare/cache/` (tylko odczyt).
- `size_compare.py`: eksperyment główny (pojemność, zapis, odczyt, cechy, odporność).
- `robust_density.py`: odporność przy tej samej gęstości szkody.
- `analysis.py`: analiza, z której pochodzą wszystkie liczby w tym raporcie.
- `units.csv` (800 obszarów), `episodes.csv` (4918 zapisów), `robustness_density.csv` (18 080 prób).
