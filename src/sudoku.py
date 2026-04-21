"""
Clasa Sudoku: incarcare puzzle, afisare, masca celule fixe, validare solutie.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class Sudoku:
    """
    Reprezinta un puzzle Sudoku.

    Atribute:
        board     : numpy array 9x9 cu valorile originale (0 = celula goala)
        fixed_mask: numpy array boolean 9x9; True acolo unde celula e data in puzzle
    """

    def __init__(self, board: np.ndarray):
        if board.shape != (9, 9):
            raise ValueError("Board-ul trebuie sa fie 9x9.")
        if not np.all((board >= 0) & (board <= 9)):
            raise ValueError("Valorile trebuie sa fie intre 0 si 9.")
        self.board = board.astype(np.int32)
        self.fixed_mask = self.board != 0

    @classmethod
    def load(cls, filepath: str) -> "Sudoku":
        """
        Incarca un puzzle dintr-un fisier text.
        Liniile care incep cu '#' sunt ignorate (comentarii).
        Valorile sunt separate prin spatii; 0 inseamna celula goala.
        """
        rows = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                values = [int(x) for x in line.split()]
                if len(values) != 9:
                    raise ValueError(
                        f"Rand invalid in fisier: '{line}' (trebuie exact 9 valori)."
                    )
                rows.append(values)
        if len(rows) != 9:
            raise ValueError(
                f"Fisierul trebuie sa contina exact 9 randuri de date, gasit {len(rows)}."
            )
        return cls(np.array(rows, dtype=np.int32))

    def is_valid_puzzle(self) -> bool:
        """Verifica daca valorile fixe nu se contrazic intre ele."""
        for i in range(9):
            fixed_row = self.board[i, self.fixed_mask[i]]
            if len(fixed_row) != len(set(fixed_row)):
                return False
        for j in range(9):
            fixed_col = self.board[self.fixed_mask[:, j], j]
            if len(fixed_col) != len(set(fixed_col)):
                return False
        for bi in range(3):
            for bj in range(3):
                block = self.board[bi * 3: bi * 3 + 3, bj * 3: bj * 3 + 3]
                mask = self.fixed_mask[bi * 3: bi * 3 + 3, bj * 3: bj * 3 + 3]
                fixed_vals = block[mask]
                if len(fixed_vals) != len(set(fixed_vals)):
                    return False
        return True

    def is_solved(self, solution: np.ndarray) -> bool:
        """Verifica daca un board 9x9 dat reprezinta o solutie completa."""
        target = set(range(1, 10))
        for i in range(9):
            if set(solution[i]) != target:
                return False
        for j in range(9):
            if set(solution[:, j]) != target:
                return False
        for bi in range(3):
            for bj in range(3):
                block = solution[bi * 3: bi * 3 + 3, bj * 3: bj * 3 + 3]
                if set(block.flatten()) != target:
                    return False
        return True

    def num_empty(self) -> int:
        """Returneaza numarul de celule goale."""
        return int(np.sum(~self.fixed_mask))

    def display(self, board: Optional[np.ndarray] = None, title: str = "") -> None:
        """
        Afiseaza un board in consola cu separatoare pentru blocurile 3x3.
        Daca board=None, afiseaza puzzle-ul original.
        """
        b = board if board is not None else self.board
        if title:
            print(f"\n{title}")
        print("+" + "-" * 7 + "+" + "-" * 7 + "+" + "-" * 7 + "+")
        for i in range(9):
            row_str = "| "
            for j in range(9):
                val = b[i, j]
                cell = str(val) if val != 0 else "."
                if self.fixed_mask[i, j] and board is not None:
                    row_str += f"{cell} "
                else:
                    row_str += f"{cell} "
                if j in (2, 5):
                    row_str += "| "
            row_str += "|"
            print(row_str)
            if i in (2, 5):
                print("+" + "-" * 7 + "+" + "-" * 7 + "+" + "-" * 7 + "+")
        print("+" + "-" * 7 + "+" + "-" * 7 + "+" + "-" * 7 + "+")

    def __repr__(self) -> str:
        return f"Sudoku(empty={self.num_empty()})"
