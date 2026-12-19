# Benchmark przed PPO: parzystość v2 i koszt zmian

## Co się zmieniło?

W `voxel-parity-v1` pierwsze grupy pochodziły z tej samej strony kostki.
`voxel-parity-v2` dzieli grupy na osiem części kostki (oktanty) i wybiera po
jednej z każdej niepustej części w każdej rundzie. Kolejność wewnątrz części
jest deterministyczna i publiczna. Grupy nadal składają się z czterech
bloków, a każda legalna zamiana zachowuje zbiór dozwolonych bloków. Odbiorca
v2 sam odtwarza kolejność z wynikowej kostki i długości wiadomości, bez
oryginału, klucza samplera ani listy modyfikacji. **Polecenia i dekoder v1
działają jak dotychczas**; strumienie v1 i v2 nie są zamienne.

## Co oceniamy?

Koszt to `sum(delta**2)` po nakładających się oknach `8×8×8`, przesuwanych
co jeden blok po każdej osi. `delta` to zmiana liczby rud węgla względem
coveru. Uwzględniamy też okna przecinające brzeg kostki: poza kostką różnica
jest zerowa, więc każdy zmieniony blok należy do tej samej liczby okien.
W przeciwnym przypadku sama lokalizacja przy brzegu sztucznie obniżałaby
koszt. Koszt nie jest wynikiem detektora i nie dowodzi niewykrywalności.

Nie trzeba tworzyć osobnych tablic dla wszystkich okien. Kwadrat sumy
składa się z wkładu pojedynczych zmian i wkładów par. Każda zmiana dodaje
`8³`, a każda para dodaje `2 × znak_A × znak_B × liczba_wspólnych_okien`.
Testy weryfikują tę postać przez niezależne zliczanie zmian we wszystkich
oknach, także na brzegach i przy przeciwstawnych znakach. Różnicę kosztu po
kroku można potem wykorzystać jako nagrodę dla PPO.

Punkty odniesienia używają tych samych kostek, bitów oraz dopuszczalnych akcji:

- `first`, `last`, `random`: stałe reguły i powtarzalny wybór pseudolosowy;
- `greedy`: najmniejszy wzrost kosztu w aktualnym kroku;
- `beam`: zachowuje do 16 rozwiązań częściowych; bierze też gotowy wynik
  `greedy` jako zabezpieczenie przed pogorszeniem wyniku przez przycinanie;
- `exact`: wyczerpujące przeszukanie niezależnych części problemu, o ile
  łączna liczba przypisań nie przekroczy limitu. Brak wpisu `exact` nie oznacza
  remisu. `mean_gap_to_exact` obejmuje wyłącznie próby z policzonym optimum.

Dla każdej strategii i każdego epizodu skrypt tworzy wynikową kostkę w pamięci,
odczytuje ją niezależnie i sprawdza liczbę faktycznych zmian. Błąd odczytu lub
nadmiarowa zmiana unieważnia przebieg. Minecraft i Java nie są uruchamiane.

## Uruchomienie na Windows

Wymagane: projekt v0.3.0, wcześniejszy dodatek `mcstego-episode-smoke.zip` oraz
świat `worlds/train/train-001`. Rozpakuj ten dodatek do katalogu głównego projektu.
Nie potrzeba nowych bibliotek.

```powershell
python .\scripts\episode_benchmark.py --episodes 32 --beam-width 16
```

Do podglądu poszczególnych prób dodaj `--details`. Dla innej lokalizacji świata
podaj `--world C:\sciezka\do\train-001` (cudzysłów, jeśli ścieżka ma spacje).
Skrypt pilota przyjmuje tylko `train`. Przykładowa kontrola regresji:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Wynik referencyjny (jeden świat, nie ewaluacja końcowa)

`train-001`, 32 epizody o różnych początkach po 32 bity, standardowe seedy,
beam o szerokości 16, budżet optimum 65 536 przypisań:

| Kontrola | Wynik |
|---|---:|
| Pokrycie wszystkich ośmiu oktantów przez wybrane grupy v1 / v2 | 0 / 32 epizody |
| Błędne bity we wszystkich metodach | 0 |
| Beam lepszy od greedy | 15 / 32 |
| Obliczone dokładne optimum | 20 / 32 |
| Greedy / beam ściśle gorszy od optimum | 20 / 20 w obu przypadkach |
| Średnia luka do optimum: greedy / beam na **tej samej podpróbie** | 300,6 / 223,1 |

To pokazuje, że wybór ma konsekwencje i istnieje luka względem krótkiego
planowania. Nie pozwala oszacować przewagi PPO ani generalizacji na inne seedy.
Wynik dokładny dotyczy łatwiejszych obliczeniowo przypadków — nie zakładaj, że
luka na tej podpróbie reprezentuje pozostałe 12 prób. Następny etap to adapter
Gymnasium i pierwszy PPO, które porównamy z tym benchmarkiem. B0 pozostaje
punktem historycznym, bez mieszania wpływu kodowania z wpływem polityki.

Inspiracja dla kosztu zależnego od sąsiednich zmian: T. Filler i J. Fridrich,
[Gibbs Construction in Steganography](https://doi.org/10.1109/TIFS.2010.2077629).
Nasza metryka okien jest osobną konstrukcją; nie implementuje ich metody.
