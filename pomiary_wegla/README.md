# Pomiar węgla na światach treningowych

Analiza jest samodzielnym dodatkiem badawczym. Nie zmienia kodu repozytorium i nie wymaga uruchamiania serwera ani PPO.

- `Reguly_wegla_Java_1.21.5.md` zawiera reguły gry, źródła, wyniki, dokładny opis próby i wnioski.
- `Wegiel_wysokosc.png` porównuje liczebność i udział bloków węgla według wysokości.
- Folder `wyniki` zawiera tabele, które można otworzyć bez projektu. Pliki CSV są zapisane w UTF-8 z przecinkiem jako separatorem.

## Ponowne wykonanie pomiaru

Potrzebne są oryginalny katalog projektu z `src/mcstego`, konfiguracja `config/seeds.public.json` i osiem kompletnych światów `worlds/train/train-001` do `train-008`. Do powtórzenia tej próby użyto Pythona 3.12.16, NumPy 2.3.5 i SciPy 1.17.0. Matplotlib 3.10.8 służy wyłącznie do odtworzenia wykresu.

Rozpakuj katalog `pomiary_wegla` obok `src` w katalogu głównym projektu. W aktywnym środowisku Pythona uruchom polecenia z katalogu głównego projektu. Jeżeli pakiet `mcstego` jest już dostępny, można pominąć instalację projektu.

```shell
python -m pip install -e .
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
python pomiary_wegla/analiza.py --out pomiary_wegla/powtorka
```

Wskaż nowy folder wyjściowy. Skrypt zatrzymuje się, gdy folder już istnieje. Uruchom go bez opcji `-O`, ponieważ wykonuje testy przez `assert`. Do ponownego wygenerowania obrazu z dostarczonych tabel służy `python pomiary_wegla/wykres.py`. Polecenie zastępuje wyłącznie dołączony wykres. Wykres korzysta z folderu `wyniki`.

## Jak czytać wyniki

| Tabela | Znaczenie |
|---|---|
| `manifesty.csv` | Identyfikator świata i skrót SHA-256 manifestu źródłowego. |
| `warstwy.csv` | Osobny wiersz dla każdego świata i Y. `coal` i `deep` to warianty rudy. `ore_and_hosts` to obie rudy i sześć zastępowalnych skał. `interior` obejmuje rudę z kompletem sąsiadów. `air` i `water` oznaczają kontakt z danym materiałem, a `n0` do `n6` liczą rudę według liczby sąsiadów węglowych. |
| `skupiska.csv` | `groups` spójnych skupisk o liczbie bloków `size`. Pominięto skupiska dotykające zewnętrznych ścian regionu. |
| `pojemnosc.csv` | `raw` to pary o właściwym materiale, `supported` to pary po uwzględnieniu stałych sąsiadów, brzegu i ekspozycji, `safe` to liczba par zachowujących rozmiary skupisk, `bits` to pojemność w bitach. |
| `odczyt.csv` | Jeden wiersz na zakwalifikowany obszar. `bits` oznacza długość wiadomości, `swaps` liczbę zamian, `errors` błędne bity, `cover_ones` i `message_ones` liczbę jedynek przed i po zapisie, `varying_contacts` liczbę decyzji o zróżnicowanej zmianie liczby styków między rudami. |

W dwóch ostatnich tabelach `x, y, z` to początek obszaru we współrzędnych świata, a `size_x, size_y, size_z` podają jego długości. Wewnętrzny porządek osi tablic NumPy to Y, Z, X. Ziarno losowania powstaje z listy `[20261219, numer_świata, szerokość, x_lokalne, z_lokalne, długość]`. Numer świata biegnie od 1 do 8, współrzędne lokalne mają początek w rogu badanego regionu. Losowanie kolejnych bitów nie wymusza stałej liczby jedynek.

Dla dołączonej wersji danych tabela pojemności zawiera 4736 wierszy danych. Tabela odczytu ma 516 wierszy, 10 256 bitów i zero błędów. W drugim uruchomieniu wszystkie pięć tabel było identycznych bajt po bajcie. Sprawdzono tylko kopie w pamięci, bez zapisu zmodyfikowanych regionów na dysk.

