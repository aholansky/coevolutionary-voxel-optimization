# Ruda węgla w Minecraft Java 1.21.5

**Reguły generatora, pomiar na ośmiu światach i propozycja eksperymentu przed RL**  
Projekt MCStego · 19 grudnia 2026 · Overworld, zwykła generacja terenu

**Rekomendacja.** Zamrozić dotychczasowe v2 jako punkt odniesienia. W kolejnym eksperymencie przesuwać istniejący blok rudy o jedno miejsce w obrębie tego samego skupiska, na tym samym poziomie Y. Do pierwszej integracji z Gymnasium wybrać 16 bitów w kostce 64³. Wariant z 32 bitami w obszarze 128 × 64 × 128 zachować jako osobny eksperyment. Te decyzje wynikają z pomiaru pojemności. Gra nie narzuca takich wielkości.

## 1. Jak powstaje węgiel

Parametry poniżej pochodzą z danych serwera 1.21.5 dostarczonego z projektem. Skrót SHA-1 pliku jest identyczny z identyfikatorem serwera podlinkowanego przez Mojang [1]. Oficjalny opis zmian rozkładu rud [2] i Minecraft Wiki [3–5] pomagają interpretować te dane. Zestawienie dotyczy zwykłych światów bez dodatkowych paczek zmieniających generację.

### Dwa losowania wysokości

| Właściwość | Dolna seria | Górna seria |
|---|---|---|
| Nazwa w danych | `ore_coal_lower` | `ore_coal_upper` |
| Konfiguracja skupiska | `ore_coal_buried` | `ore_coal` |
| Liczba prób na chunk | 20 | 30 |
| Y punktu startowego | 0–192 włącznie | 136–319 włącznie |
| Rozkład | Trójkątny, maksimum przy Y = 96 | Jednostajny |
| Parametr `size` | 17 | 17 |
| Szansa odrzucenia rozważanego bloku przy powietrzu | 50% | 0% |

Obie serie występują w tych samych 54 definicjach biomów zwykłego Overworldu w badanej wersji. Modyfikator `in_square` losuje położenie poziome w obrębie chunka, a `biome` sprawdza, czy dana próba jest włączona w biomie. W przedziale 136–192 nakładają się obie serie. Dodatkowa górska seria opisywana dla Bedrock Edition nie występuje w badanej Java Edition.

**50 prób w chunku nie gwarantuje 50 skupisk.** Trafienie wysoko nad równiną zwykle przypada w powietrzu. W górach na tej samej wysokości może występować skała. Przy liczeniu efektu końcowego znaczenie mają też jaskinie, inne bloki oraz przecięcia skupisk. Skupisko może przekroczyć granicę chunka.

**Y = 320 to górna granica świata.** W Overworldzie `min_y = −64` i `height = 384` dają najwyższą pozycję bloku Y = 319. W górnej serii zapisano `below_top = 0`. W dolnej serii `trapezoid` bez dodatniej szerokości płaskiego szczytu daje trójkąt. Rozkład punktów startowych nie jest histogramem wszystkich końcowych bloków.

### Skała, sąsiedztwo i kształt

| Blok zastępowany w zwykłym skupisku | Wariant rudy, który powstaje |
|---|---|
| Kamień, granit, dioryt, andezyt | `minecraft:coal_ore` |
| Łupek `deepslate` lub tuf | `minecraft:deepslate_coal_ore` |

- Wariant wynika z zastanego materiału. Sama wysokość nie rozstrzyga, który blok wolno umieścić. Obie odmiany mogą współtworzyć jedno skupisko. Z gotowej rudy nie można jednoznacznie odtworzyć wcześniejszego rodzaju skały.
- Zwykła ruda zajmuje nieregularną bryłę. Po sprawdzeniu skały i ekspozycji część pozycji może odpaść. Fragment bryły może znaleźć się poniżej Y = 0, chociaż dolna seria nie losuje tam punktu startowego.
- Kontrola powietrza działa podczas generowania na poszczególne rozważane bloki. Woda nie jest powietrzem. Ustawienie 0,5 nie określa udziału odsłoniętych bloków w gotowym świecie. Końcowy odczyt sąsiadów jest pomiarem stanu po generacji.
- `size = 17` steruje geometrią. Wiki [3] podaje 0–37 bloków dla pojedynczej próby węgla. W gotowym świecie kilka brył może się stykać, a jedna próba może pozostawić oddzielone fragmenty. Odrzucanie każdej spójnej grupy powyżej 37 bloków wprowadziłoby błąd.
- Nie ma warunku, że każdy blok rudy musi mieć sąsiada tego samego rodzaju. W analizie przyjąłem styk przez jedną z sześciu ścian. Kontakt tylko krawędzią lub narożnikiem pomijam. To jawna definicja pomiarowa.
- Duże, wydłużone żyły powstające osobnym mechanizmem dotyczą miedzi i żelaza [2]. Węgiel tworzy zwykłe skupiska. Nazwa „żyła” używana potocznie nie pozwala ustalić mechanizmu powstania.

### Wyjątek związany ze skamieniałościami

W biomach `desert`, `swamp` i `mangrove_swamp` występuje też `fossil_upper`. Filtr przepuszcza próbę z szansą 1/64 na chunk, wysokość startowa mieści się w przedziale 0–319. Dalsze warunki umieszczenia mogą ją zatrzymać. Szablony kości i nałożonej rudy mają odpowiednio `integrity` 0,9 i 0,1. To losowe zachowanie poszczególnych pozycji szablonu. Dolna wersja, `fossil_lower`, ma własny filtr 1/64, zakres startowy −64…−8 i zamienia rudę w szablonie na `deepslate_diamond_ore` [5].

W samych końcowych stanach bloków nie ma etykiety, z której próby powstała konkretna ruda. W pomiarze ujęto cały węgiel. Prototyp nie klasyfikuje pochodzenia pojedynczego bloku ze skamieniałości. Wariant konserwatywny może dodatkowo zamrażać sąsiedztwo `bone_block`. Taki filtr wymaga ponownego pomiaru pojemności.

## 2. Co widać w światach projektu

Przeskanowano `train-001` do `train-008`. W każdym świecie odczytano 1024 pełne chunki z X i Z od −256 do 255 oraz Y od −64 do 319. To 8192 chunki i 805 306 368 pozycji. Sprawdzono wersję, seed, manifest i sumy kontrolne plików. Światy walidacyjne i testowe pozostały poza pomiarem.

**Liczba bloków i częstość względem skały odpowiadają na różne pytania.** Najwięcej bloków znaleziono na Y = 43. Było ich 13 147, czyli 0,82% lokalnej puli. Na Y = 96 znaleziono 2640 bloków, ale stanowiły 1,80% puli. Wysoko w badanych światach było mniej skały. Obu wartości nie należy uogólniać na wszystkie seedy.

| Zakres Y | Zwykła ruda | Ruda w łupku | Łącznie | Udział w puli danego zakresu |
|---|---:|---:|---:|---:|
| −64 do −4 | 0 | 0 | 0 | 0% |
| −3 do −1 | 84 | 633 | 717 | 0,0135% |
| 0 do 31 | 180 299 | 5552 | 185 851 | 0,3321% |
| 32 do 63 | 368 923 | 0 | 368 923 | 0,8736% |
| 64 do 95 | 135 077 | 0 | 135 077 | 1,4237% |
| 96 do 127 | 30 215 | 0 | 30 215 | 1,5385% |
| 128 do 135 | 1126 | 0 | 1126 | 1,2537% |
| 136 do 171 | 3877 | 0 | 3877 | 2,2377% |
| 172 do 319 | 0 | 0 | 0 | 0% przy zaledwie 60 blokach puli |
| **Razem** | **719 601** | **6185** | **725 786** | **0,3266%** |

Pula to suma bloków obu odmian węgla i sześciu dopuszczalnych rodzajów skał w już wygenerowanym świecie. Udział wyliczono ze zsumowanych liczników i mianowników. To przybliżony opis gęstości w zachowanych skałach. Nie odtwarza on dokładnej liczby kandydatów w momencie generacji. Przy małej liczbie skał wynik silnie zależy od pojedynczych skupisk.

**Granice zaobserwowane w próbie.** Obie odmiany wystąpiły łącznie od Y = −3 do 171, łupkowa od −3 do 7. Na Y = −3, −2 i −1 było odpowiednio 36, 170 i 511 bloków. Razem poniżej zera leżało 0,0988% całego węgla. Y = 171 nie jest sufitem gry, a Y = −3 nie stanowi dowodu dolnej granicy generatora.

### Ile bloków występuje samotnie

Do pomiaru bezpośredniego sąsiedztwa włączono 720 056 bloków mających komplet sześciu sąsiadów w badanym regionie. Pominięto zewnętrzne ściany regionu, a wewnętrzne granice chunków sprawdzono normalnie.

| Właściwość | Liczba bloków | Udział |
|---|---:|---:|
| Brak sąsiada będącego którąkolwiek odmianą rudy węgla | 3082 | 0,4280% |
| Kontakt z co najmniej jednym blokiem powietrza, w tym jaskiniowego | 10 057 | 1,3967% |
| Kontakt z co najmniej jednym blokiem `water` | 12 951 | 1,7986% |

Powyższe kategorie mogą się nakładać. Woda oznacza blok `water`, bez wnioskowania o blokach nasiąkniętych wodą. Najczęściej blok węgla miał trzech węglowych sąsiadów. Dotyczyło to 290 711 bloków.

Po odrzuceniu całych skupisk dotykających granicy badanego regionu zostało **38 866 spójnych skupisk** zawierających 710 642 bloki. Mediana wyniosła 20 bloków, środkowa połowa miała od 14 do 24, największe liczyło 117. Powyżej 37 bloków było 1127 skupisk. Pojedyncze bloki to 7,93% **skupisk** i 0,43% **bloków z pełnym sąsiedztwem**. Te odsetki mają różne mianowniki.

## 3. Proponowana reguła v3 i jej uzasadnienie

W poprzednim audycie v2 na 32 kostkach `train-001` agent PPO zwiększył liczbę rud z 2452 do 2958 (+20,64%). Aż 506 z 508 dodanych bloków było samotnych. W 473 z 510 wymaganych decyzji każda dostępna opcja prowadziła do izolowanego dodatku. W tym zestawie minimalny możliwy przyrost netto dla dowolnej polityki wynosił 500. Zmiana nagrody nie usuwa tego ograniczenia zbioru akcji.

### Przykład jednej decyzji

Dwa leżące obok siebie bloki mają stany `[ruda, kamień]`. W sąsiednim rzędzie na obu odpowiadających pozycjach znajdują się nieruchome bloki węgla. Po zmianie na `[kamień, ruda]` węgiel przesuwa się o jeden blok i wciąż dotyka dawnego skupiska. Zmieniły się dwa woksele. Liczba rud na tym Y pozostała taka sama. Trzeba jeszcze wykluczyć pozycje, w których ruch mógłby rozciąć skupisko lub połączyć dwa różne.

### Dokładny filtr użyty w próbie

1. **Siatka.** W obszarze Y = 0–63 wyznacz rozłączne, sąsiednie pary wzdłuż X. Każdy rząd zaczyna się parami o lokalnych współrzędnych X równych (0, 1), (2, 3) itd. Pomiń pary dotykające zewnętrznej ściany badanego obszaru. Zachowaj możliwość czytania tej ściany jako otoczenia.
2. **Materiał.** W parze musi być dokładnie jeden `stone` i jeden `coal_ore` w dowolnej kolejności. Zamroź inne materiały, w tym rudę łupkową. W pomiarze spójności uwzględniaj obie odmiany węgla.
3. **Stałe oparcie.** W jednym z czterech sąsiednich rzędów, w kierunku Y lub Z, na obydwu odpowiadających pozycjach musi leżeć `coal_ore`. Taka para z dwiema rudami nigdy nie podlega zamianie. Wyklucz parę, jeżeli którakolwiek pozycja styka się ścianą z powietrzem lub blokiem `water`. Jest to zaostrzenie na potrzeby pilotażu.
4. **Spójność.** Tymczasowo wyłącz obie pozycje wszystkich wstępnie wybranych par. Ponumeruj spójne skupiska pozostałej rudy. Osobno połącz stykające się ścianami wyłączone pozycje w obszary. Dopuść cały taki obszar tylko wtedy, gdy sąsiaduje z dokładnie jednym ponumerowanym skupiskiem. Filtr wykonaj raz. W ten sposób odrzucisz także ryzykowne kombinacje ruchów.
5. **Grupy.** Uporządkuj dopuszczone pary według stałej funkcji ich lokalnej pozycji, niezależnej od kierunku ułożenia rudy i od wiadomości. W próbie użyto `stable_digest("coal-pilot-1", [y,z,x])` dla lewego końca. Każde cztery kolejne pary tworzą grupę. Pomijamy niepełny koniec. Pojemność wynosi liczbę pełnych grup.
6. **Bit.** Parzysta liczba rud po lewej stronie czterech par oznacza 0, nieparzysta oznacza 1. Jeżeli wartość jest dobra, pomiń grupę. W przeciwnym razie wybierz jedną z czterech par i zamień miejscami jej dwa bloki. Każda z czterech akcji odwraca bit. Długość wiadomości i granice obszaru są wspólne dla obu stron.

**Dlaczego odbiorca odnajdzie te same pary?** Zamiana zachowuje skład każdej pary. Nie przesuwa nieruchomych par zawierających dwie rudy, powietrza ani wody. Po tymczasowym usunięciu obu pozycji wszystkich wstępnych par odbiorca dostaje dokładnie tę samą mapę stałych skupisk. Może więc wyliczyć identyczną listę grup z samego wyniku. Nie wolno uzależnić tej listy od zmiennej liczby sąsiadów po stronie źródła lub celu.

**Co jest zachowane?** Każda dopuszczona pozycja rudy pozostaje połączona z tym samym nieruchomym skupiskiem. Obszary mogące łączyć odrębne skupiska są wyłączone. Zachowane są liczby bloków w poszczególnych skupiskach, pozycje pojedynczych rud oraz liczby rud na każdym Y. W badanej siatce początki obszarów są wyrównane do chunków, a pary nie przekraczają granicy chunka. Zachowany jest więc również licznik rudy na każdym Y osobno w każdym chunku. Żadna edytowana pozycja nie przylega do powietrza ani do bloku wody.

**Co wciąż może się zmienić?** Kształt i powierzchnia skupiska, liczba styków ruda–ruda, kierunek tych styków oraz rozkład w lokalnych oknach. Ograniczenie do jednej osi może pozostawić ślad kierunkowy. Konieczny jest osobny pomiar wykrywalności. Odtworzenie bitów nie oznacza odtworzenia oryginalnego świata.

## 4. Próba pojemności i odczytu bez uczenia

Dla każdego rozmiaru podzielono poziomy 0–63 wszystkich ośmiu regionów treningowych na rozłączne obszary. Przy 32³ są to dwie warstwy kostek. W mianowniku pozostawiono też obszary z powietrzem lub bez węgla. Poszczególne rozmiary obejmują ten sam teren, więc nie są niezależnymi próbami.

| Wymiary X × Y × Z | Wszystkie obszary | Mieści 8 bitów | Mieści 16 bitów | Mieści 32 bity | Mediana pojemności |
|---|---:|---:|---:|---:|---:|
| 32 × 32 × 32 | 4096 | 88 | 1 | 0 | 2 bity |
| 64 × 64 × 64 | 512 | 487 | 391 | 73 | 22 bity |
| 128 × 64 × 128 | 128 | 128 | 128 | 125 | 99 bitów |

**Wybór główny do RL.** 16 bitów w 64³ daje 391 z 512 obszarów (76,37%) i reprezentację wszystkich ośmiu światów. Liczby kolejno dla `train-001` do `train-008` wynoszą 58, 58, 60, 60, 52, 53, 34, 16. Przy 32 bitach w tej samej kostce zostaje 73 z 512 obszarów (14,26%) i odpadają całe światy 007 i 008. Dla 32 bitów warto oddzielnie użyć 128 × 64 × 128, gdzie wystarczyło 125 z 128 obszarów (97,66%).

| Próba na kopiach w pamięci | Wiadomości | Bity | Zamiany par | Zmienione bloki | Błędne bity |
|---|---:|---:|---:|---:|---:|
| 16 bitów w 64³ | 391 | 6256 | 3148 | 6296 | 0 |
| 32 bity w 128 × 64 × 128 | 125 | 4000 | 1977 | 3954 | 0 |
| **Łącznie** | **516** | **10 256** | **5125** | **10 250** | **0** |

Dla każdego wystarczająco pojemnego obszaru w obu wskazanych wariantach wylosowano jedną niezależną sekwencję bitów bez wymuszania połowy jedynek. Przy niezgodności losowano jedną z czterech akcji. Listę par odtworzono od początku po zmianach. We wszystkich próbach zgadzały się listy par, liczby rud na każdym Y, położenie rudy łupkowej, rozmiary spójnych skupisk, pozycje samotnych rud oraz pozycje rud stykających się z powietrzem i z blokiem wody. Drugie uruchomienie przy tych samych ziarnach dało identyczne pliki CSV.

**Czy agent ma co optymalizować?** W 4871 z 5125 decyzji (95,04%) cztery akcje dawały co najmniej dwie różne wartości zmiany liczby styków ruda–ruda w bieżącym stanie. Nie jest to dowód przewagi PPO nad prostą regułą. To argument za obserwowaniem geometrii, skoro sam bilans liczby rud pozostaje równy zero.

**Granice próby.** Testowano kopie tablic w RAM, po jednej wiadomości na kwalifikujący się obszar i rozmiar. Nie testowano jeszcze zapisu v3 do świata na dysku, zakłóceń przez gracza, odporności na detektor ani generalizacji. Wynik 0 błędów dotyczy tej próby. Zmniejszono gęstość wiadomości w stosunku do pilotażu v2. Warianty 16 bitów w 64³ i 32 bity w 128 × 64 × 128 dają odpowiednio 1 bit na 16 384 i 32 768 wokseli. W v2 było to 1 na 1024. Wyników nie wolno bezpośrednio przypisać lepszemu działaniu agenta.

## 5. Co wdrożyć i kiedy przejść do PPO

1. **Osobny kanał i sampler v3.** Wydzielić tworzenie par, grup i odczyt. Zostawić B0 oraz v2 do odtwarzania poprzednich wyników. Zapisywać wszystkie próby wyboru obszaru, odsetek odmów i rozkład pojemności osobno dla każdego świata. Przy braku pojemności zwrócić jawny wynik. Nie rozluźniać reguł po cichu. Używać tych samych nośników i wiadomości dla każdej strategii.
2. **Testy odczytu.** Sprawdzić 0 i 1 w każdej pozycji, wszystkie cztery akcje, wiadomość już pasującą, wartości na granicy pojemności i jej przekroczenie. Uwzględnić styk chunków, samotne bloki, most łączący dwa skupiska, sąsiedztwo wody, powietrza i łupku oraz wiele kolejnych zamian. Po ponownym wczytaniu zmodyfikowanego artefaktu MCVX odtworzyć listę par i bity bez oryginału. Przed wnioskami o działaniu w grze sprawdzić również kopię zapisu Anvil po ponownym otwarciu.
3. **Koszt i obserwacja.** Traktować akcję jako dwie jednoczesne zmiany −1 i +1. W obecnej definicji wszystkich przesuwanych okien 8³ pojedyncza sąsiednia zamiana ma koszt 2 × 512 − 2 × 7 × 8 × 8 = 128. Ta wartość jest taka sama dla każdej pierwszej akcji. Trzeba też uwzględnić interakcje między zamianami. Sprawdzić wynik przyrostowy względem bezpośredniego przeliczenia okien. Dla każdej akcji udostępnić agentowi wysokość świata, kierunek ruchu, liczbę sąsiadów u źródła i po przeniesieniu oraz zmianę liczby styków w aktualnym stanie.
4. **Równe porównanie.** Na tej samej puli wykonać strategię losową, zachłanną i beam search. Odtworzyć w Gymnasium wynik strategii zachłannej dla każdego epizodu. Przed treningiem potwierdzić zerową liczbę błędów odczytu i naruszeń reguł, zgodność kosztu oraz zgodność sumy nagród przy `gamma = 1`. Wtedy uruchomić PPO. Podział na osiem światów treningowych, dwa walidacyjne i trzy końcowe pozostaje bez zmian.

### Prosty koszt do pierwszego porównania

Niech `D8` oznacza dotychczasową sumę kwadratów różnic liczby rud w oknach 8³. Niech `H(k)` zlicza bloki węgla mające dokładnie k węglowych sąsiadów przez ściany. Proponuję porównać samo `D8 / 128` z wersją uwzględniającą geometrię.

`J = D8 / 128 + λ × (1/2) × Σ[k=0…6] |H_po(k) − H_przed(k)|`

Nagroda za ruch wynosi `J_przed_ruchem − J_po_ruchu`, przy czym odniesieniem w obu stanach pozostaje oryginalny obszar. Wstępnie można sprawdzić λ = 0 i λ = 1 na danych treningowych. To propozycja eksperymentu, wagi nie zostały dobrane na podstawie wyniku detektora. Aktualizacja histogramu dotyczy obu zmienionych pozycji i ich bezpośrednich sąsiadów. W pomiarze pełnego sąsiedztwa na brzegu należy odczytać jedną dodatkową warstwę otoczenia albo konsekwentnie pominąć brzeg w obu stanach.

Nie ma potrzeby przyznawania nagrody za liczby zachowane przez konstrukcję kanału. Warto za to kontrolować różnice styków w osiach X, Y i Z, naturalną parzystość grup, lokalną geometrię i zmianę mierzoną przez niezależny detektor. Przy późniejszej ocenie detektora trzeba porównać każdą zmienioną próbkę z jej czystym odpowiednikiem po tym samym filtrze pojemności, a podział zbiorów wykonać według światów. Inaczej detektor mógłby rozpoznawać rodzaj terenu.

## 6. Pozostałe rudy w danych Java 1.21.5

Tabela opisuje parametry zwykłych prób `ore_*` w Overworldzie, odczytane z plików serwera [1]. Obejmuje oba warianty skały. T oznacza trójkątny rozkład punktów startowych, U rozkład jednostajny. W kolumnie „Powietrze” podano szansę pominięcia rozważanego bloku przy kontakcie z powietrzem w czasie generacji. Przedziały w konfiguracji mogą wystawać poza budowalną wysokość świata. W takim przypadku część teoretycznego rozkładu nie daje bloków w świecie.

| Ruda i seria | Próby na chunk | Y startu | Rozkład | `size` | Powietrze |
|---|---:|---|---|---:|---:|
| Żelazo `ore_iron_upper` | 90 | 80…384 | T, szczyt 232 | 9 | 0% |
| Żelazo `ore_iron_middle` | 10 | −24…56 | T, szczyt 16 | 9 | 0% |
| Żelazo `ore_iron_small` | 10 | −64…72 | U | 4 | 0% |
| Miedź `ore_copper` | 16 | −16…112 | T, szczyt 48 | 10 | 0% |
| Miedź `ore_copper_large` w jaskiniach naciekowych | 16 | −16…112 | T, szczyt 48 | 20 | 0% |
| Złoto `ore_gold` | 4 | −64…32 | T, szczyt −16 | 9 | 50% |
| Złoto `ore_gold_lower` | 0 lub 1, po połowie | −64…−48 | U | 9 | 50% |
| Dodatkowe złoto `ore_gold_extra` w badlands | 50 | 32…256 | U | 9 | 0% |
| Redstone `ore_redstone` | 4 | −64…15 | U | 8 | 0% |
| Redstone `ore_redstone_lower` | 8 | −96…−32 | T, szczyt −64 | 8 | 0% |
| Lazuryt `ore_lapis` | 2 | −32…32 | T, szczyt 0 | 7 | 0% |
| Lazuryt `ore_lapis_buried` | 4 | −64…64 | U | 7 | 100% |
| Diament `ore_diamond` | 7 | −144…16 | T, szczyt −64 | 4 | 50% |
| Diament `ore_diamond_medium` | 2 | −64…−4 | U | 8 | 50% |
| Diament `ore_diamond_large` | 1 z szansą 1/9 | −144…16 | T, szczyt −64 | 12 | 70% |
| Diament `ore_diamond_buried` | 4 | −144…16 | T, szczyt −64 | 8 | 100% |
| Szmaragd `ore_emerald` w wybranych biomach | 100 | −16…480 | T, szczyt 232 | 3 | 0% |

- `dripstone_caves` używa większej wersji skupisk miedzi zamiast standardowej. Dodatkowe złoto dotyczy `badlands`, `wooded_badlands` i `eroded_badlands`.
- Szmaragdy mają wpis w dziesięciu biomach. Są to `meadow`, `cherry_grove`, `grove`, `snowy_slopes`, `frozen_peaks`, `jagged_peaks`, `stony_peaks`, `windswept_hills`, `windswept_gravelly_hills` i `windswept_forest`.
- Osobny mechanizm wielkich żył może generować miedź z granitem na Y = 0–50 i żelazo z tufem na Y = −60…−8 [2]. Dolne skamieniałości są dodatkowym źródłem rudy diamentu w łupku. Sama tabela zwykłych prób nie opisuje wszystkich możliwych bloków pochodzących ze struktur.
- W Netherze złoto ma 10 prób, w `basalt_deltas` 20, a kwarc odpowiednio 16 i 32. Oba losują jednostajnie Y = 10–117, zastępują `netherrack` i mają `size` odpowiednio 10 i 14, bez redukcji przy powietrzu. `ancient_debris` używa `scattered_ore`, po jednej próbie dla Y = 8–24 (T, szczyt 16, `size` 3) i 8–119 (U, `size` 2). Obie odrzucają ekspozycję na powietrze i mogą zastępować `netherrack`, bazalt oraz `blackstone` [4, 6, 7]. Nether jest wyłączony w konfiguracji projektu.

**Decyzja o zakresie.** Pozostałe rudy pozostawić jako kontekst i materiał do późniejszego rozszerzenia. Dodanie ich do pierwszego eksperymentu zmieniłoby jednocześnie pojemność, geometrię i zasady doboru miejsc. W porównaniu strategii lepiej zachować jeden wspólny nośnik.

## 7. Źródła i możliwość powtórzenia

1. Mojang, [Minecraft Java Edition 1.21.5](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-5), sekcja z oficjalnym serwerem. [Plik serwera dla tego wydania](https://piston-data.mojang.com/v1/objects/e6ec2f64e6080b9b5d9b471b291c33cc7f509733/server.jar). Zbadano kopię dołączoną do projektu.
2. Mojang, [Caves & Cliffs, Part II](https://www.minecraft.net/en-us/article/caves---cliffs--part-ii-out-today-java), sekcje „New ore distribution” i „Large ore veins”.
3. Minecraft Wiki, [Coal Ore](https://minecraft.wiki/w/Coal_Ore), zwykłe skupiska, występowanie, różnica między wydaniami.
4. Minecraft Wiki, [Ore (feature)](https://minecraft.wiki/w/Ore_%28feature%29), geometria i zestawienie parametrów różnych rud.
5. Minecraft Wiki, [Fossil](https://minecraft.wiki/w/Fossil), biomy i szablony skamieniałości.
6. Minecraft Wiki, [Nether Quartz Ore](https://minecraft.wiki/w/Nether_Quartz_Ore).
7. Minecraft Wiki, [Ancient Debris](https://minecraft.wiki/w/Ancient_Debris).

Strony społecznościowe mogą opisywać również nowsze wersje. Przy rozbieżności dla tej pracy pierwszeństwo mają parametry serwera w wersji 1.21.5. SHA-256 badanego zewnętrznego pliku JAR wynosi `ae7681dadce21b6b4017d28e7eb567d86b6c100a6969994f540b9e54f812dc29`.

Wewnętrzne archiwum znajduje się w `META-INF/versions/1.21.5/server-1.21.5.jar`. W katalogu `data/minecraft/` można sprawdzić następujące dane.

- `dimension_type/overworld.json` i `worldgen/noise_settings/nether.json` określają granice użyte do interpretacji wysokości.
- `worldgen/placed_feature/ore_coal_lower.json` i `ore_coal_upper.json` definiują liczby prób i zakresy Y.
- `worldgen/configured_feature/ore_coal_buried.json` i `ore_coal.json` definiują geometrię, docelowe stany i regułę kontaktu z powietrzem.
- `tags/block/stone_ore_replaceables.json` i `deepslate_ore_replaceables.json` określają zastępowane skały.
- `worldgen/biome/` zawiera listy przypisane do biomów. Pliki `fossil_*` w `worldgen/placed_feature/`, `worldgen/configured_feature/` i `worldgen/processor_list/` opisują wyjątki skamieniałości.
- Tabele pomiarowe pochodzą z danych projektu. W załączonym pakiecie pomiarowym znajdują się skrypty, pełne dane CSV, wykres i instrukcja. Nie dołączono serwera ani światów.

Dokument opisuje propozycję zmiany projektu i wykonany eksperyment poza jego kodem. Obecne środowisko Gymnasium nadal używa v2.
