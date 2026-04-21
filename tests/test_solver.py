"""
Teste unitare pentru componentele Sudoku GA Solver.

Ruleaza cu:  python -m pytest tests/ -v
sau:         python -m unittest discover tests
"""

import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.sudoku import Sudoku
from src.fitness import fitness, fitness_errors
from src.operators import (
    random_individual,
    init_population,
    tournament_selection,
    row_crossover,
    swap_mutation,
    partial_restart,
)


# ---------------------------------------------------------------------------
# Fixture: puzzle simplu 9x9 (puzzle "easy" de test inline)
# ---------------------------------------------------------------------------

EASY_BOARD = np.array([
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
], dtype=np.int32)

SOLUTION_BOARD = np.array([
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
], dtype=np.int32)


class TestSudokuClass(unittest.TestCase):

    def setUp(self):
        self.sudoku = Sudoku(EASY_BOARD.copy())

    def test_fixed_mask_shape(self):
        self.assertEqual(self.sudoku.fixed_mask.shape, (9, 9))

    def test_fixed_mask_values(self):
        # celulele != 0 din board trebuie sa fie True in fixed_mask
        expected = EASY_BOARD != 0
        np.testing.assert_array_equal(self.sudoku.fixed_mask, expected)

    def test_num_empty(self):
        expected_empty = int(np.sum(EASY_BOARD == 0))
        self.assertEqual(self.sudoku.num_empty(), expected_empty)

    def test_is_valid_puzzle(self):
        self.assertTrue(self.sudoku.is_valid_puzzle())

    def test_is_solved_with_correct_solution(self):
        self.assertTrue(self.sudoku.is_solved(SOLUTION_BOARD))

    def test_is_solved_with_incomplete_board(self):
        self.assertFalse(self.sudoku.is_solved(EASY_BOARD))

    def test_invalid_shape_raises(self):
        with self.assertRaises(ValueError):
            Sudoku(np.zeros((8, 9), dtype=np.int32))

    def test_invalid_values_raises(self):
        bad_board = EASY_BOARD.copy()
        bad_board[0, 0] = 10
        with self.assertRaises(ValueError):
            Sudoku(bad_board)

    def test_load_file(self):
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "easy.txt")
        if os.path.exists(data_path):
            s = Sudoku.load(data_path)
            self.assertEqual(s.board.shape, (9, 9))


class TestFitness(unittest.TestCase):

    def test_perfect_solution_fitness(self):
        self.assertEqual(fitness(SOLUTION_BOARD), 162)

    def test_fitness_range(self):
        sudoku = Sudoku(EASY_BOARD.copy())
        ind = random_individual(EASY_BOARD, sudoku.fixed_mask)
        f = fitness(ind)
        self.assertGreaterEqual(f, 18)
        self.assertLessEqual(f, 162)

    def test_fitness_errors_perfect_solution(self):
        self.assertEqual(fitness_errors(SOLUTION_BOARD), 0)

    def test_fitness_symmetry(self):
        # fitness(x) + errors(x) ar trebui sa fie 162
        sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(0)
        ind = random_individual(EASY_BOARD, sudoku.fixed_mask)
        self.assertEqual(fitness(ind) + fitness_errors(ind), 162)


class TestRandomIndividual(unittest.TestCase):

    def setUp(self):
        self.sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(42)

    def test_each_row_is_permutation(self):
        ind = random_individual(EASY_BOARD, self.sudoku.fixed_mask)
        for i in range(9):
            self.assertEqual(sorted(ind[i]), list(range(1, 10)),
                             f"Randul {i} nu este o permutare valida: {ind[i]}")

    def test_fixed_cells_unchanged(self):
        ind = random_individual(EASY_BOARD, self.sudoku.fixed_mask)
        fixed = self.sudoku.fixed_mask
        np.testing.assert_array_equal(ind[fixed], EASY_BOARD[fixed])

    def test_population_diversity(self):
        pop = init_population(EASY_BOARD, self.sudoku.fixed_mask, 10)
        self.assertEqual(len(pop), 10)
        # Cel putin 2 indivizi diferiti intr-o populatie de 10
        unique = sum(
            1 for i in range(len(pop) - 1)
            if not np.array_equal(pop[i], pop[i + 1])
        )
        self.assertGreater(unique, 0)


class TestTournamentSelection(unittest.TestCase):

    def setUp(self):
        sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(7)
        self.pop = init_population(EASY_BOARD, sudoku.fixed_mask, 20)
        from src.fitness import fitness_population
        self.fits = fitness_population(self.pop)

    def test_returns_valid_individual(self):
        winner = tournament_selection(self.pop, self.fits, k=5)
        self.assertEqual(winner.shape, (9, 9))

    def test_winner_has_valid_rows(self):
        np.random.seed(0)
        for _ in range(10):
            winner = tournament_selection(self.pop, self.fits, k=3)
            for i in range(9):
                self.assertEqual(sorted(winner[i]), list(range(1, 10)))

    def test_selection_bias_toward_best(self):
        # Cu k mare, selectia ar trebui sa prefere indivizii cu fitness mare
        np.random.seed(1)
        winners_fitness = [
            fitness(tournament_selection(self.pop, self.fits, k=9))
            for _ in range(50)
        ]
        avg_pop_fitness = float(self.fits.mean())
        avg_winner_fitness = sum(winners_fitness) / len(winners_fitness)
        self.assertGreaterEqual(avg_winner_fitness, avg_pop_fitness)


class TestRowCrossover(unittest.TestCase):

    def setUp(self):
        sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(13)
        self.pop = init_population(EASY_BOARD, sudoku.fixed_mask, 2)
        self.pa, self.pb = self.pop[0], self.pop[1]

    def test_children_have_valid_rows(self):
        np.random.seed(0)
        for _ in range(20):
            ca, cb = row_crossover(self.pa, self.pb, crossover_rate=1.0)
            for i in range(9):
                self.assertEqual(sorted(ca[i]), list(range(1, 10)),
                                 f"Child A rand {i} invalid")
                self.assertEqual(sorted(cb[i]), list(range(1, 10)),
                                 f"Child B rand {i} invalid")

    def test_crossover_rate_zero_returns_copies(self):
        ca, cb = row_crossover(self.pa, self.pb, crossover_rate=0.0)
        np.testing.assert_array_equal(ca, self.pa)
        np.testing.assert_array_equal(cb, self.pb)

    def test_children_are_combinations_of_parents(self):
        np.random.seed(5)
        ca, cb = row_crossover(self.pa, self.pb, crossover_rate=1.0)
        # Fiecare rand al copilului trebuie sa provina integral dintr-un parinte
        for i in range(9):
            from_a = np.array_equal(ca[i], self.pa[i])
            from_b = np.array_equal(ca[i], self.pb[i])
            self.assertTrue(from_a or from_b,
                            f"Randul {i} al copilului nu provine dintr-un parinte")


class TestSwapMutation(unittest.TestCase):

    def setUp(self):
        self.sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(99)
        self.ind = random_individual(EASY_BOARD, self.sudoku.fixed_mask)

    def test_mutation_preserves_row_permutations(self):
        np.random.seed(0)
        for _ in range(30):
            mutant = swap_mutation(self.ind, self.sudoku.fixed_mask, mutation_rate=1.0)
            for i in range(9):
                self.assertEqual(sorted(mutant[i]), list(range(1, 10)),
                                 f"Rand {i} nu mai e permutare dupa mutatie")

    def test_mutation_preserves_fixed_cells(self):
        np.random.seed(0)
        for _ in range(30):
            mutant = swap_mutation(self.ind, self.sudoku.fixed_mask, mutation_rate=1.0)
            fixed = self.sudoku.fixed_mask
            np.testing.assert_array_equal(mutant[fixed], EASY_BOARD[fixed])

    def test_mutation_rate_zero_no_change(self):
        mutant = swap_mutation(self.ind, self.sudoku.fixed_mask, mutation_rate=0.0)
        np.testing.assert_array_equal(mutant, self.ind)


class TestPartialRestart(unittest.TestCase):

    def setUp(self):
        self.sudoku = Sudoku(EASY_BOARD.copy())
        np.random.seed(42)
        self.pop = init_population(EASY_BOARD, self.sudoku.fixed_mask, 50)
        from src.fitness import fitness_population
        self.fits = fitness_population(self.pop)

    def test_restart_preserves_population_size(self):
        new_pop = partial_restart(
            self.pop, self.fits, EASY_BOARD, self.sudoku.fixed_mask,
            elite_count=4, restart_fraction=0.70,
        )
        self.assertEqual(len(new_pop), 50)

    def test_restart_individuals_have_valid_rows(self):
        new_pop = partial_restart(
            self.pop, self.fits, EASY_BOARD, self.sudoku.fixed_mask,
            elite_count=4, restart_fraction=0.70,
        )
        for ind in new_pop:
            for i in range(9):
                self.assertEqual(sorted(ind[i]), list(range(1, 10)))


class TestEndToEnd(unittest.TestCase):
    """Test de integrare: GA trebuie sa imbunatateasca fitness-ul pe un puzzle easy."""

    def test_ga_improves_on_easy(self):
        from src.ga_solver import GASolver, GAConfig
        sudoku = Sudoku(EASY_BOARD.copy())
        config = GAConfig(
            pop_size=100,
            max_generations=200,
            stagnation_limit=30,
            max_restarts=5,
        )
        solver = GASolver(sudoku, config)
        result = solver.solve(verbose=False, seed=0)
        self.assertGreater(result.best_fitness, 100,
                           "GA-ul nu a imbunatatit fitness-ul dincolo de 100 pe easy")
        self.assertGreater(len(result.fitness_history), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
