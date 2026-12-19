# Kanał v3.1: przesuwanie istniejącego węgla o jeden blok

Moduł `src/mcstego/coal_v3.py` to wersja kanału v3 z prototypu `pomiary_wegla/analiza.py`, włączona do projektu jako osobny kanał `coal-pair-v3.1`. B0, v1 i v2 pozostają bez zmian, więc wcześniejsze wyniki da się odtworzyć. Prototyp w `pomiary_wegla/` też zostaje bez zmian jako punkt odniesienia.

Kanał działa w pamięci na tablicy kodów bloków w kolejności osi [Y, Z, X]. Nie zapisuje świata Minecrafta.

## Co się zmieniło względem prototypu

1. **Filtr sąsiedztwa.** Obie pozycje pary i wszyscy ich sąsiedzi przez ścianę mogą być tylko `stone`, `coal_ore` albo `deepslate_coal_ore`. W 1.21.5 węgiel powstaje po granicie, diorycie, andezycie i tufie (może je zastąpić), a przed żelazem, miedzią, złotem, redstone, lapisem, diamentem i infested stone (one nie mogą zastąpić węgla). Bez filtra opróżnione miejsce mogłoby stać się kamienną „dziurą” w środku takiej bryły, czego generator nie wytworzy. Filtr wyklucza też automatycznie powietrze, wodę i brzeg kostki.
2. **Pary na przemian w osi X i Z.** Chunki tworzą szachownicę. Na jednym kolorze pary leżą wzdłuż X, na drugim wzdłuż Z. Pary zaczynają się na parzystych współrzędnych świata, więc nigdy nie przekraczają granicy chunka. Para „ruda + ruda” stanowiąca oparcie musi leżeć w tym samym chunku. Generator nie ma uprzywilejowanej osi poziomej, a prototyp przesuwał rudę tylko w X.
3. **Tajny klucz.** Klucz wyznacza kolejność par i to, który kolor szachownicy dostaje oś X. Pary poza długością wiadomości są przynętami i nigdy się nie zmieniają. Bez klucza obserwator nie wie, które pary niosą bity.
4. **Koszt z geometrią.** `J = D8/128 + λ · ½ Σ_k |ΔH(k)| + μ · Σ_oś |ΔC(oś)|`. `D8` to dotychczasowa suma kwadratów w oknach 8³. `H(k)` liczy rudy z dokładnie k węglowymi sąsiadami. `C(oś)` to liczba styków ruda–ruda wzdłuż Y, Z i X. Domyślnie λ = μ = 1. Wartości wag nie są dobrane detektorem.
5. **Strategie bez uczenia.** `random_path`, `greedy` (najmniejszy przyrost `J` w każdym kroku) i `exact` (globalne minimum `J` po wszystkich 4^m wyborach, domyślnie do m = 10). Metoda dokładna liczy każdy wybór bez budowania kostki: `D8` jako sumę wyrazów pojedynczych i par, a zmiany histogramu i styków jako sumę wkładów pojedynczych zamian z poprawkami dla zamian bliższych niż 3 bloki (zasada włączeń i wyłączeń). Test porównuje ją z pełnym przeszukaniem.

## Dlaczego odbiorca odtworzy te same pary

Zamiana wymienia kamień i rudę wewnątrz jednej pary kandydującej. Wszystkie warunki doboru par zależą od rzeczy, których zamiana nie zmienia: składu pary, par „ruda + ruda” w tym samym chunku, przynależności sąsiadów do zbioru {stone, coal_ore, deepslate_coal_ore}, nieruchomej rudy i klucza. Dekoder `decode` dostaje tylko wynikową tablicę, początek kostki, klucz i długość wiadomości.

## Uruchomienie

Testy jednostkowe (potrzebny NumPy, jest w zależnościach `rl`):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest tests.test_coal_v3 -v
```

Pomiar na ośmiu światach treningowych, kostki 64³ na Y = 0–63, 16 bitów:

```powershell
.\.venv\Scripts\python.exe .\scripts\v3_pilot.py
```

Skrypt sprawdza sumy kontrolne światów przed i po, dla każdej strategii odczytuje wiadomość z samej wynikowej tablicy i sprawdza zachowane wielkości (liczby rud na każdym Y w każdym chunku, rudę łupkową, rozmiary skupisk, samotne rudy, ekspozycję na powietrze i wodę). Wyniki zapisuje w nowym folderze `runs/v3-pilot-…/`: `capacity.csv`, `episodes.csv` i `summary.json`. Opcje: `--bits`, `--key`, `--lam`, `--mu`, `--exact-budget`, `--worlds`.

Klucz domyślny `mcstego-dev-key-1` służy tylko do rozwoju. W eksperymentach z detektorem używaj klucza, którego detektor nie zna.

## Czego jeszcze nie ma

- Zapisu v3.1 do prawdziwego świata i odczytu po ponownym otwarciu w grze. Test obejmuje zapis i odczyt `.mcvx`.
- Środowiska Gymnasium dla v3.1 z obserwacją otoczenia par.
- Kodowania macierzowego lub STC jako dodatkowego punktu odniesienia.
- Detektora.
