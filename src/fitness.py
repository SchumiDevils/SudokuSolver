"""
Functia de fitness pentru Sudoku GA.

Strategia de reprezentare garanteaza ca fiecare rand contine deja o permutare
a cifrelor 1-9, deci restrictia de rand este intotdeauna satisfacuta.
Fitness-ul masoara cat de bine sunt satisfacute restrictiile de coloana si bloc 3x3.

Score maxim = 9 coloane * 9 + 9 blocuri * 9 = 162
"""

from __future__ import annotations

import numpy as np


def fitness(board: np.ndarray) -> int:
    """
    Calculeaza fitness-ul unui individ (board 9x9).

    Returneaza un intreg in intervalul [18, 162]:
      - 162 = solutie perfecta
      - fiecare coloana contribuie cu numarul de cifre distincte (max 9)
      - fiecare bloc 3x3 contribuie cu numarul de cifre distincte (max 9)
    """
    score = 0

    for j in range(9):
        score += len(np.unique(board[:, j]))

    for bi in range(3):
        for bj in range(3):
            block = board[bi * 3: bi * 3 + 3, bj * 3: bj * 3 + 3].ravel()
            score += len(np.unique(block))

    return score


def fitness_population(population: list[np.ndarray]) -> np.ndarray:
    """
    Calculeaza fitness-ul pentru intreaga populatie eficient.
    Returneaza un array numpy cu scorurile fiecarui individ.
    """
    return np.array([fitness(ind) for ind in population], dtype=np.int32)


def fitness_errors(board: np.ndarray) -> int:
    """
    Varianta alternativa: numara conflictele (0 = solutie perfecta).
    Utila pentru debugging si comparatii.
    """
    errors = 0

    for j in range(9):
        col = board[:, j]
        errors += 9 - len(np.unique(col))

    for bi in range(3):
        for bj in range(3):
            block = board[bi * 3: bi * 3 + 3, bj * 3: bj * 3 + 3].ravel()
            errors += 9 - len(np.unique(block))

    return errors
