# Przegląd kodu (stan v4.1)

Zakres: kanał `src/mcstego/coal_v4.py`, nowy moduł `src/mcstego/blocks.py`, skrypty `scripts/v4_pilot.py` i `scripts/dump_codes128.py`, eksperyment `experiments/v4_extended/`, pakowanie (`pyproject.toml`) i układ repozytorium. Moduły `worldgen`, `voxels`, `strategies/b0` i `legacy/` przejrzano tylko pod kątem zależności; mają własne testy i nie były zmieniane.

Punkty są uporządkowane od najważniejszego. „Poprawione” oznacza zmianę wprowadzoną przy porządkach; pozostałe czekają na decyzję, bo zmieniają metodę albo jej wyniki.

## Kanał coal_v4

1. **CRC-16 jako jedyny test poprawności ramki (decyzja 2026-12-19: zostaje; ryzyko opisane jako ograniczenie metody).**
   - Odbiorca próbuje nonce'ów po kolei i bierze pierwszą ramkę ze zgodnym CRC. Każda próba z niewłaściwym nonce'em lub kluczem przechodzi z prawdopodobieństwem około 2⁻¹⁶.
   - Skutek 1, zły klucz: około 16·2⁻¹⁶ ≈ 1/4000 odczytów zwraca losowe bajty zamiast błędu. W teście v4.1 zdarzyło się to 1 raz na 15 366 (oczekiwane co najwyżej około 3,8).
   - Skutek 2, właściwy klucz: nonce'y mniejsze od wybranego są sprawdzane wcześniej. Średni wybrany nonce to 7,5, więc szansa, że odbiorca z dobrym kluczem dostanie śmieci, wynosi do około 1,1·10⁻⁴ na wiadomość (w teście: 0 przypadków na 15 366, oczekiwane co najwyżej około 1,8).
   - Propozycja: zastąpić CRC-16 32-bitowym znacznikiem HMAC(klucz, nonce, długość, wiadomość). Prawdopodobieństwo pomyłki spada do około 2⁻³², a koszt to 2 bajty ramki więcej (przy średniej pojemności 10,2 B w obszarze 128×128×128 to zauważalne). Zmienia format ramki, więc wymaga ponownego testu na 30 światach.
2. **Planer odrzuca cały nonce, gdy dwa ruchy się wykluczają.** `_try_nonce` planuje ruchy na coverze, a potem sprawdza je po kolei na kopii. Jeśli dwa przesunięte skupiska weszłyby sobie w strefę odstępu, cały nonce jest odrzucany. Wynik jest zawsze poprawny, ale pojemność może być trochę mniejsza, niż pozwala geometria. Możliwe ulepszenie: przy konflikcie wykluczyć dany stan i zaplanować ponownie.
3. **`max_message_bytes` zwraca 0, gdy mieści się tylko pusta wiadomość**, a −1, gdy nie mieści się nic. Działa zgodnie z opisem, ale łatwo pomylić 0 z „brak pojemności”. Warto to zaznaczyć w wynikach albo zwracać `None`.
4. **`capacity_bytes` to tylko przybliżenie** (8/9 nośników po 3 bity minus ramka). Dokumentacja to mówi; do wyników używać `max_message_bytes` albo MAXFIT z eksperymentu.
5. **Wydajność.** Skupiska wyszukuje BFS w Pythonie na zbiorach krotek. Dla 128³ to ułamek sekundy na obszar i wystarcza. Przy RL z wieloma epizodami można przejść na `scipy.ndimage.label`, ale to dodatkowa zależność.
6. **Kod czytelny i spójny z opisem w `docs/COAL_V4.md`.** Planer DP jest sprawdzony testem z pełnym przeszukaniem, a niezmienność nośników testem i w każdym z 15 366 zapisów.

## Moduły i skrypty

7. **Poprawione: `coal_v4` zależał od `coal_v3` tylko po kody bloków.** Kody i odczyt obszaru świata (`load_region_codes`, wcześniej `load_codes` w `scripts/v3_pilot.py`) są teraz w `mcstego.blocks`. Kody sprawdzono jako identyczne z v3.1, a `dump_codes128.py` odtwarza zrzut `train-001` bajt w bajt.
8. **Poprawione: skrypty eksperymentu v4 zależały od kodu rund porównania metod** (`stego_variants.py`, `methods2.py`, `eval2.py`) i miały wpisane ścieżki kontenera. Potrzebne funkcje przeniesiono bez zmian do `experiments/v4_extended/features.py` i `evaluators.py`, a ścieżki liczą się od katalogu repozytorium. Na trzech obszarach (po jednym w każdym rozmiarze) nowa i stara wersja dały identyczne 443 wiersze wyników.
9. **`v4_extended.py` używa stałej `Pool(4)`.** Na komputerze z inną liczbą rdzeni warto to sparametryzować (np. zmienną środowiskową).

## Pakowanie i repozytorium

10. **Poprawione: NumPy nie był zależnością pakietu**, choć wymagają go `blocks` i `coal_v4`. Dodany do `dependencies`; zależności eksperymentu (pandas, SciPy, scikit-learn) są w dodatku `experiments`.
11. **Poprawione: `worlds.zip` (531 MB) nie był wykluczony z gita.** Dopisany do `.gitignore`.
12. **Katalog `runs/` jest w `.gitignore`.** Wcześniej trafiały tam także skrypty i tabele wyników, więc nie były wersjonowane. Teraz `runs/` przechowuje tylko dane lokalne (zrzuty, logi), a skrypty i tabele są w `experiments/` i `archive/`.
13. **Pliki `legacy/` i `data/legacy/` mają w katalogu roboczym końce linii CRLF**, a w repozytorium LF, więc `git status` pokazuje je jako zmienione, choć treść jest ta sama. Nie zostały zacommitowane. Można to uporządkować plikiem `.gitattributes` (np. `* text=auto`).
14. **README odwoływało się do nieistniejącego `docs/PHASE_0_AUDIT.md`**; odwołanie usunięte przy przepisaniu README.
