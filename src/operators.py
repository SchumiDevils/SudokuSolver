"""
Operatori genetici pentru Sudoku GA.

Toti operatorii respecta invariantul de reprezentare:
  - fiecare rand al cromozomului este o permutare a cifrelor 1-9
  - celulele fixe (fixed_mask=True) nu sunt niciodata modificate
"""

from __future__ import annotations

import numpy as np


def random_individual(puzzle_board: np.ndarray, fixed_mask: np.ndarray) -> np.ndarray:
    """
    Genereaza un individ aleator valid.

    Pentru fiecare rand, completeaza celulele libere cu cifrele lipsa
    (astfel incat randul sa fie o permutare completa a 1-9).
    Celulele fixe raman neschimbate.
    """
    individual = puzzle_board.copy()
    for i in range(9):
        fixed_vals = set(individual[i, fixed_mask[i]])
        missing = list(set(range(1, 10)) - fixed_vals)
        np.random.shuffle(missing)
        free_positions = np.where(~fixed_mask[i])[0]
        for pos, val in zip(free_positions, missing):
            individual[i, pos] = val
    return individual


def init_population(
    puzzle_board: np.ndarray, fixed_mask: np.ndarray, pop_size: int
) -> list[np.ndarray]:
    """Genereaza populatia initiala de marime pop_size."""
    return [random_individual(puzzle_board, fixed_mask) for _ in range(pop_size)]


def tournament_selection(
    population: list[np.ndarray],
    fitnesses: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """
    Selecteaza un individ prin tournament selection.

    Alege k indivizi aleator din populatie si il returneaza pe cel cu
    fitness-ul maxim. Robust la distributii de fitness apropiate.
    """
    indices = np.random.choice(len(population), size=k, replace=False)
    best_idx = indices[np.argmax(fitnesses[indices])]
    return population[best_idx].copy()


def row_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    crossover_rate: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Crossover la nivel de rand (row-based single-point crossover).

    Daca crossover nu are loc (probabilitate 1-crossover_rate), returneaza
    copii ai parintilor neschimbati.

    Altfel, alege un punct de taietura `k` intre 1 si 8:
      - child_a: primele k randuri din A, restul din B
      - child_b: primele k randuri din B, restul din A

    Invariantul permutarii pe randuri este pastrat deoarece fiecare rand
    este preluat integral dintr-un parinte.
    """
    if np.random.random() > crossover_rate:
        return parent_a.copy(), parent_b.copy()

    k = np.random.randint(1, 9)
    child_a = np.vstack([parent_a[:k], parent_b[k:]])
    child_b = np.vstack([parent_b[:k], parent_a[k:]])
    return child_a, child_b


def swap_mutation(
    individual: np.ndarray,
    fixed_mask: np.ndarray,
    mutation_rate: float = 0.15,
) -> np.ndarray:
    """
    Mutatie prin interschimb (swap mutation) la nivel de rand.

    Pentru fiecare rand, cu probabilitate mutation_rate:
      - alege doua pozitii libere (neinghetate) aleator
      - le interschimba

    Aceasta pastreaza invariantul de permutare pe rand deoarece
    schimbul a doua elemente dintr-o permutare produce tot o permutare.
    Celulele fixe nu sunt niciodata atinse.
    """
    mutant = individual.copy()
    for i in range(9):
        if np.random.random() < mutation_rate:
            free_positions = np.where(~fixed_mask[i])[0]
            if len(free_positions) >= 2:
                pos1, pos2 = np.random.choice(free_positions, size=2, replace=False)
                mutant[i, pos1], mutant[i, pos2] = mutant[i, pos2], mutant[i, pos1]
    return mutant


def partial_restart(
    population: list[np.ndarray],
    fitnesses: np.ndarray,
    puzzle_board: np.ndarray,
    fixed_mask: np.ndarray,
    elite_count: int,
    restart_fraction: float = 0.70,
) -> list[np.ndarray]:
    """
    Restart partial: pastreaza elita si regenereaza restul populatiei.

    Args:
        population      : populatia curenta
        fitnesses       : scorurile de fitness corespunzatoare
        puzzle_board    : board-ul original al puzzle-ului
        fixed_mask      : masca celulelor fixe
        elite_count     : cati indivizi elit se pastreaza
        restart_fraction: fractia din populatie care se regenereaza
    """
    pop_size = len(population)
    elite_indices = np.argsort(fitnesses)[-elite_count:]
    elite = [population[i].copy() for i in elite_indices]

    n_new = int(pop_size * restart_fraction)
    n_keep = pop_size - n_new

    # Pastreaza elita + cativa supravietuitori dintre cei buni
    survivors = elite[:]
    if n_keep > elite_count:
        top_indices = np.argsort(fitnesses)[-(n_keep):]
        survivors = [population[i].copy() for i in top_indices]

    new_individuals = [
        random_individual(puzzle_board, fixed_mask) for _ in range(n_new)
    ]
    return survivors + new_individuals
