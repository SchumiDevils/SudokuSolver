# Sudoku Solver cu Algoritm Genetic

Proiect realizat in cadrul cursului **Calcul Inteligent - Modele de Inspiratie Biologica**.

Rezolva puzzle-uri Sudoku utilizand un Algoritm Genetic (GA) cu reprezentare bazata pe
permutatii pe randuri, selectie prin turnir, crossover la nivel de rand si mutatie prin
interschimb, cu mecanism de restart partial pentru evitarea stagnarii.

## Structura proiectului

```
project/
├── main.py              # Punct de intrare / CLI
├── requirements.txt
├── src/
│   ├── sudoku.py        # Clasa Sudoku: incarcare, afisare, validare
│   ├── fitness.py       # Functia de fitness (max 162)
│   ├── operators.py     # Selectie, crossover, mutatie
│   └── ga_solver.py     # Bucla principala GA cu elitism + restart
├── data/
│   ├── easy.txt         # Puzzle usor
│   ├── medium.txt       # Puzzle mediu
│   └── hard.txt         # Puzzle dificil
└── tests/
    └── test_solver.py   # Teste unitare
```

## Instalare

```bash
pip install -r requirements.txt
```

## Utilizare

```bash
# Puzzle implicit (easy)
python main.py

# Puzzle specificat
python main.py --puzzle data/medium.txt

# Parametri avansati
python main.py --puzzle data/hard.txt --pop 300 --generations 5000 --mutation 0.2

# Fara grafic (mod batch)
python main.py --puzzle data/hard.txt --no-plot

# Rulare studiu comparativ pe toate puzzle-urile
python main.py --benchmark
```

## Parametri disponibili

| Parametru | Implicit | Descriere |
|---|---|---|
| `--puzzle` | `data/easy.txt` | Fisier puzzle de rezolvat |
| `--pop` | `200` | Marimea populatiei |
| `--generations` | `2000` | Numarul maxim de generatii |
| `--mutation` | `0.15` | Rata initiala de mutatie |
| `--tournament` | `5` | Marimea turnirului de selectie |
| `--elite` | `4` | Numarul de indivizi elit pastrati |
| `--stagnation` | `50` | Generatii fara imbunatatire pana la restart |
| `--restarts` | `20` | Numarul maxim de restart-uri partiale |
| `--no-plot` | `False` | Dezactiveaza graficul de convergenta |
| `--benchmark` | `False` | Ruleaza pe toate cele 3 puzzle-uri si compara |

## Algoritmul Genetic

### Reprezentarea cromozomului

Fiecare individ este un array numpy 9x9 unde:
- Fiecare rand contine o **permutare a cifrelor 1-9**
- Celulele fixe (date in puzzle) sunt **inghetate** (nu se modifica niciodata)
- Aceasta garanteaza ca restrictia de rand este intotdeauna respectata

### Functia de fitness

```
fitness = sum(cifre_unice_pe_coloana) + sum(cifre_unice_pe_bloc_3x3)
        = max 9*9 + 9*9 = 162
```

Solutia este gasita cand `fitness == 162`.

### Operatori genetici

- **Selectie**: Tournament selection cu k=5 (robust la fitness-uri apropiate)
- **Crossover**: Taietura la nivel de rand - primele `k` randuri de la parintele A, restul de la B
- **Mutatie**: Swap intre doua celule libere dintr-un rand ales aleator
- **Elitism**: Cei mai buni 4 indivizi trec direct in generatia urmatoare

### Anti-stagnare

Daca fitness-ul maxim nu se imbunatateste timp de 50 de generatii:
1. Se pastreaza elita (top 4 indivizi)
2. Se regenereaza aleator 70% din populatie
3. Rata de mutatie creste proportional cu stagnarea (max 0.4)

## Rezultate tipice

| Puzzle | Generatii medii | Rata succes |
|---|---|---|
| Easy | ~200 | ~99% |
| Medium | ~600 | ~90% |
| Hard | ~2000+ | ~60% |

## Referinte

- Mantere, T. & Koljonen, J. (2007). *Solving and rating Sudoku puzzles with genetic algorithms*
- Soto, R. et al. (2016). *Solving Sudoku puzzles with a Grey Wolf Optimizer*
