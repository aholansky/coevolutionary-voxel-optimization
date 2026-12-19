# Czy warto rozmieszczać węgiel od nowa?

Pomiar wykorzystuje 8 światów treningowych projektu MCStego, Minecraft Java 1.21.5, oraz 512 kostek 64³ z Y = 0–63. Skrypt pracuje wyłącznie w pamięci, bez treningu RL i bez zapisywania bloków w świecie. Dołączony moduł analiza.py pochodzi z poprzedniego pakietu pomiarowego.

## Uruchomienie

Rozpakuj folder porownanie_wegla obok katalogu src w projekcie. Potrzebne są oryginalne światy treningowe i konfiguracja seedów. W środowisku z zainstalowanymi mcstego, NumPy i SciPy uruchom z katalogu głównego projektu poniższe polecenie.

    python porownanie_wegla/porownanie_wegla.py

Wykorzystano Python 3.12.16, NumPy 2.3.5 i SciPy 1.17.0. Uruchom bez opcji -O, aby działały kontrole poprawności.

## Metody

Każda kostka otrzymuje własną, powtarzalną wiadomość 16-bitową. Warianty przechowują dokładną liczbę bloków węgla na każdym Y każdego chunka. Ruda łupkowa pozostaje na miejscu. Porównanie dotyczy trzech sposobów przygotowania terenu przed tym samym zapisem v3.

- Bez przygotowania v3 korzysta z istniejących skupisk.
- W pełnym przebiegu skrypt kolejno przenosi kwalifikujące się skupiska zwykłej rudy. Zachowuje ich kształt i wysokość. Losuje dopuszczalne przesunięcie w poziomie, z zachowaniem chunka każdego bloku, z dala od powietrza i bloków wody. Wyklucza łączenie skupisk, przenoszenie pojedynczych rud oraz zmiany na zewnętrznych ścianach kostki.
- W wariancie awaryjnym skrypt korzysta z oryginalnej kostki, jeżeli ma ona wystarczającą pojemność. W przeciwnym razie bierze pierwszą konfigurację z pełnego przebiegu, która pomieści wiadomość. Jeśli żadna nie pasuje, kostka pozostaje niewykorzystana.

Odczyt odtwarza listę par z końcowej kostki. Program sprawdza odzyskane bity, stałość listy par, liczbę rud na każdej warstwie każdego chunka, położenie samotnych rud, rozmiary skupisk i ekspozycję na powietrze i wodę. Liczba zmian to liczba pozycji, na których końcowy blok różni się od pierwotnego.

Osobna kontrola na 391 kostkach dostępnych dla v3 pokazuje efekt losowania pojedynczych bloków z zachowaniem liczby na każdej wysokości w każdym chunku. Pomija pozycje brzegowe, sąsiadujące z powietrzem lub wodą. Udział samotnych bloków liczony jest wśród obu odmian rudy z kompletem sąsiadów wewnątrz kostki. W tej kontroli nie zapisuje się wiadomości.

## Interpretacja

Jeden przebieg ze stałymi ziarnami pozwala sprawdzić wykonalność. Nie wyznacza granicy pojemności. Większa liczba zmienionych pozycji nie dowodzi większej wykrywalności. W eksperymencie nie użyto detektora. Osadzanie informacji bezpośrednio przez wybór pozycji całych skupisk byłoby innym kanałem i nie było tu testowane.

## Wynik kontrolny

| Metoda | Obsłużone kostki | Udział |
|---|---:|---:|
| v3 bez przygotowania | 391/512 | 76,37% |
| Pełny przebieg przesuwania skupisk i v3 | 425/512 | 83,01% |
| Wariant awaryjny i v3 | 433/512 | 84,57% |

We wszystkich wykonanych zapisach odczyt był poprawny. Na 386 kostkach wspólnych dla pierwszych dwóch metod liczba końcowych różnic wyniosła odpowiednio 6206 i 539 710, czyli średnio 16,08 i 1398,21 na kostkę. Pełny przebieg udostępnił 39 nowych kostek i wyłączył 5 dotąd wystarczających. Wariant awaryjny zachował wszystkie 391 pierwotnych kostek i udostępnił 42 dodatkowe, w których łącznie zmieniły się 15 622 bloki, czyli średnio 371,95. Niektóre pośrednie układy były wystarczające, choć końcowy układ po przesunięciu kolejnych skupisk mógł już nie wystarczyć.

Kontrola pojedynczych bloków dała 1661 samotnych rud przed zmianą i 332 604 po ponownym rozlosowaniu na 443 178 badanych rud, czyli odpowiednio 0,37% i 75,05%.
