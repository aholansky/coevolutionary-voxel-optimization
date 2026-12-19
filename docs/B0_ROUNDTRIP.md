# Test integracyjny B0 na kopii świata Minecraft

To dodatek do `mcstego-master-baseline` v0.3.0. Nie zmienia implementacji B0,
importera ani danych z inżynierki. Nie uruchamia treningu i nie używa światów
`validation` ani `test`.

## 1. Co właściwie badamy?

**Pytanie:** czy B0 potrafi zapisać znaną wiadomość w prawdziwym pliku świata,
z którego można ją w pełni odzyskać po zamknięciu procesu zapisującego?

- **Cover** to niezmodyfikowany `train-001`. **Stego** to osobna kopia po zmianach.
- **Slot** to blok, który B0 uznaje za miejsce na bit według dotychczasowej reguły:
  wysokość, deterministyczna selekcja współrzędnych i dozwolony typ bloku.
- **Payload testowy** to dokładnie 256 bitów: 128 zer i 128 jedynek, przetasowanych
  z seedem `12345`. To seed danych wejściowych testu, nie seed świata. Nie ma
  szyfrowania, nagłówka, kodów korekcyjnych ani tekstu do odszyfrowania.
- **Dekoder** zna regułę B0, granice kostki i długość wiadomości. Sam odtwarza
  kolejność slotów. Nie dostaje oryginalnych bitów ani listy modyfikacji; te dane
  dostaje dopiero część oceniająca wynik.

Ten sam slot może już reprezentować potrzebny bit, więc nie każda zapisana
pozycja wymaga zmiany bloku. `256 bitów` i `150 zmodyfikowanych bloków` to dwie
różne miary. `BER` to liczba błędnych bitów podzielona przez 256.

## 2. Jak czytać skrypt

| Fragment kodu | Co dokładnie robi |
|---|---|
| `TestVolume` | Odczytuje pełny stan z Anvila, a dla B0 zwraca nazwę bez `minecraft:` i bez właściwości. Każda zmiana trafia najpierw do słownika w RAM. |
| Początek `run()` | Sprawdza manifest i pliki źródłowe. Przelicza dostępne sloty w kostce, przygotowuje ciąg bitów i sprawdza, czy oryginalny teren nie daje przypadkiem tej samej wiadomości. `--plan-only` kończy się tutaj, bez Javy i kopii świata. |
| `write_world_copy()` | Otwiera `stego/` serwerem vanilla 1.21.5, wyłącznie na localhost. Zleca wczytanie czterech chunków, wykonuje zaplanowane zmiany i kończy pracę serwera po zapisie. Nie używa Amuleta. |
| Druga połowa `run()` | Po zakończeniu procesu otwiera pliki `.mca` nowym czytnikiem. Uruchamia ekstrakcję bez planu modyfikacji i osobno porównuje pełne stany wszystkich bloków kostki z oczekiwanymi. |
| `finally` | Ponownie sprawdza manifest i objęte nim źródłowe pliki, a do katalogu próby zapisuje raport, także przy błędzie. Kopia nie udaje zamrożonego coveru: jej manifest źródłowy jest przeniesiony obok do `source-manifest.json`. |

Kostka jest celowo stała, żeby dało się odtworzyć każdy wynik: początek
`(-16, 32, -16)`, bok `32`, czyli `Y=32…63`. W poprzedniej kostce importera
z początkiem na `Y=-48` B0 ma **0 slotów** przy obecnym modelu. To nie wada
odczytu. W tej próbie nie zmieniamy modelu ani mnożnika, tylko bierzemy fragment,
który pozwala przejść pełną drogę zapisu i odczytu. Nie używamy go jako
reprezentatywnej próbki do wnioskowania o pojemności innych terenów.

## 3. Uruchomienie na Windows

1. Umieść `scripts/b0_roundtrip.py` w swoim katalogu `scripts/` projektu v0.3.0.
   W PowerShellu przejdź do katalogu głównego projektu. Zamknij klienta/serwer,
   jeśli akurat trzyma otwarty świat źródłowy.
2. Uruchom plan (niczego nie zapisuje w świecie):

   ```powershell
   python .\scripts\b0_roundtrip.py --plan-only
   ```

   Domyślnie oczekuje `worlds/train/train-001/`. Do innej lokalizacji tej samej
   próbki użyj `--world "C:\ścieżka\train-001"`.

3. Do pełnego testu potrzebujesz Javy 21 i oryginalnego serwerowego JAR-a Mojang
   dla **1.21.5**. Jeżeli nadal masz pliki z worldgen, sprawdź
   `runtime/worldgen/server/.fabric/server/1.21.5-server.jar`. W przeciwnym razie
   pobierz [server.jar 1.21.5](https://piston-data.mojang.com/v1/objects/e6ec2f64e6080b9b5d9b471b291c33cc7f509733/server.jar)
   z oficjalnego wydania Mojang. Nie używaj launchera Fabric ani wewnętrznego
   JAR-a z `versions/`. Skrypt sprawdza SHA-256. JAR nie jest częścią dodatku.
4. Jeżeli akceptujesz [Minecraft EULA](https://aka.ms/MinecraftEULA), wykonaj:

   ```powershell
   python .\scripts\b0_roundtrip.py `
     --server-jar .\runtime\worldgen\server\.fabric\server\1.21.5-server.jar `
     --accept-eula
   ```

   Zmień ścieżkę, jeśli plik jest gdzie indziej. Skrypt szuka Javy jak worldgen,
   także pod `C:\Apps\Crystal-Launcher`. Opcjonalnie użyj `--java` ze ścieżką
   do `java.exe`. Przy zajętym porcie `25576` użyj `--port 25577`.
5. Zobacz `report.json` i `server.log` w ścieżce podanej po `PASS`/`FAIL`.
   Każda próba tworzy osobny `runs/b0-smoke/roundtrip-…/` z kopią `stego/`.

## 4. Jak interpretować referencyjny wynik

| Pole raportu | Wynik dla dostarczonego `train-001` | Znaczenie |
|---|---:|---|
| `available_slots` | 264 | Ile bitów B0 mógłby osadzić w tej kostce. |
| `control_cover_bit_errors` | 129 | Odczyt nietkniętego coveru nie daje znanej wiadomości. |
| `bit_errors` / `ber` | 0 / 0.0 | Po pełnym cyklu wszystkie 256 bitów zgadzają się z wejściem. |
| `planned_block_changes` / `observed_block_changes` | 150 / 150 | Rzeczywista liczba zmian stanów w kostce zgadza się z planem. |
| `unexpected_block_states` | 0 | Żaden z 32 768 sprawdzonych stanów nie odbiega od planu. |
| `source_still_verified` | true | SHA-256 plików coveru objętych manifestem i hash manifestu nadal się zgadzają. |

Kontrola wszystkich bloków dotyczy **kostki**, nie wszystkich bloków świata,
oświetlenia, encji czy metadanych kopii. Serwer może przepisać metadane lub pliki
regionów kopii. W logu vanilla może zgłosić brak datapacków technicznych Fabric
użytego przy generacji; nie jest to pomijane przy ocenie bloków: test nadal wymaga
zgodności każdego stanu w kostce. Dopiero `status: pass` jest wynikiem testu.

## 5. Czego jeszcze nie wiemy i jak wejdziemy w RL?

Jeden poprawny zapis nie dowodzi niewykrywalności, odporności na kopanie ani
generalizacji na inne seedy. Potwierdza działanie jednego toru zapisu i odczytu.
Następnie wybierzemy powtarzalne fragmenty światów treningowych i walidacyjnych,
zamrozimy sposób reprezentacji bloków, a próby będziemy wykonywać w RAM bez
startowania serwera przy każdym ruchu. W pierwszym środowisku RL zdefiniujemy,
co agent widzi, jakie decyzje podejmuje, kiedy kończy próbę i jak oceniamy wynik.

Ważna pułapka: jeśli agent ma omijać lub wybierać sloty według niejawnej reguły,
odbiorca nie może dostać listy tych decyzji od oceniającego. Musimy najpierw
ustalić, jakie wspólne informacje pozwalają odtworzyć pozycje z zapisanego
nośnika. Inaczej zaliczymy test symulatora, nie działający kanał. Pierwsze próby
na wspólnym protokole wykonamy bez detektora i porównamy z prostymi regułami;
dopiero potem dołożymy uczenie i ocenę wykrywalności.
