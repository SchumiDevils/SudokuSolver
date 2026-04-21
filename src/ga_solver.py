"""
Bucla principala a Algoritmului Genetic pentru Sudoku.

Implementeaza:
  - elitism (top-k supravietuitori garantati)
  - restart partial adaptiv la stagnare
  - rata de mutatie adaptiva (creste la stagnare)
  - logging detaliat per generatie
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.fitness import fitness_population
from src.operators import (
    init_population,
    partial_restart,
    row_crossover,
    swap_mutation,
    tournament_selection,
)
from src.sudoku import Sudoku


@dataclass
class GAConfig:
    """Configuratia algoritmului genetic."""

    pop_size: int = 200
    max_generations: int = 2000
    mutation_rate: float = 0.15
    crossover_rate: float = 0.80
    tournament_k: int = 5
    elite_count: int = 4
    stagnation_limit: int = 50
    max_restarts: int = 20
    mutation_rate_max: float = 0.40
    restart_fraction: float = 0.70


@dataclass
class GAResult:
    """Rezultatul unei rulari GA."""

    solved: bool
    solution: np.ndarray | None
    best_fitness: int
    generations: int
    restarts: int
    elapsed_sec: float
    fitness_history: list[int] = field(default_factory=list)
    avg_fitness_history: list[float] = field(default_factory=list)


class GASolver:
    """
    Solver Sudoku bazat pe Algoritm Genetic.

    Utilizare:
        solver = GASolver(sudoku, config)
        result = solver.solve(verbose=True)
    """

    MAX_FITNESS = 162

    def __init__(self, sudoku: Sudoku, config: GAConfig | None = None):
        self.sudoku = sudoku
        self.config = config or GAConfig()

    def solve(self, verbose: bool = True, seed: int | None = None) -> GAResult:
        if seed is not None:
            np.random.seed(seed)

        cfg = self.config
        puzzle_board = self.sudoku.board
        fixed_mask = self.sudoku.fixed_mask

        start = time.perf_counter()

        population = init_population(puzzle_board, fixed_mask, cfg.pop_size)
        fitnesses = fitness_population(population)

        best_fitness = int(fitnesses.max())
        best_individual = population[int(fitnesses.argmax())].copy()

        fitness_history: list[int] = []
        avg_fitness_history: list[float] = []

        stagnation_count = 0
        restarts = 0
        mutation_rate = cfg.mutation_rate
        generation = 0

        if verbose:
            self._print_header(cfg)

        for generation in range(1, cfg.max_generations + 1):
            # Elitism: pastreaza cei mai buni indivizi
            elite_indices = np.argsort(fitnesses)[-cfg.elite_count:]
            elite = [population[i].copy() for i in elite_indices]

            # Construieste noua populatie
            new_population: list[np.ndarray] = elite[:]
            while len(new_population) < cfg.pop_size:
                parent_a = tournament_selection(population, fitnesses, cfg.tournament_k)
                parent_b = tournament_selection(population, fitnesses, cfg.tournament_k)
                child_a, child_b = row_crossover(parent_a, parent_b, cfg.crossover_rate)
                child_a = swap_mutation(child_a, fixed_mask, mutation_rate)
                child_b = swap_mutation(child_b, fixed_mask, mutation_rate)
                new_population.append(child_a)
                if len(new_population) < cfg.pop_size:
                    new_population.append(child_b)

            population = new_population
            fitnesses = fitness_population(population)

            gen_best = int(fitnesses.max())
            gen_avg = float(fitnesses.mean())
            fitness_history.append(gen_best)
            avg_fitness_history.append(gen_avg)

            if gen_best > best_fitness:
                best_fitness = gen_best
                best_individual = population[int(fitnesses.argmax())].copy()
                stagnation_count = 0
                # Quando gasim imbunatatire, scade mutatia spre valoarea minima
                # dar nu cobori sub nivelul determinat de restart-urile anterioare
                restart_ratio = min(restarts / max(cfg.max_restarts, 1), 1.0)
                floor_rate = cfg.mutation_rate + restart_ratio * (
                    cfg.mutation_rate_max - cfg.mutation_rate
                ) * 0.5
                mutation_rate = max(cfg.mutation_rate, floor_rate)
            else:
                stagnation_count += 1

            if verbose and (generation % 100 == 0 or gen_best == self.MAX_FITNESS):
                elapsed = time.perf_counter() - start
                print(
                    f"  Gen {generation:>5} | Best: {gen_best:>3} | "
                    f"Avg: {gen_avg:>6.2f} | Stag: {stagnation_count:>4} | "
                    f"Mut: {mutation_rate:.3f} | Restarts: {restarts} | "
                    f"Time: {elapsed:.1f}s"
                )

            if best_fitness == self.MAX_FITNESS:
                break

            if stagnation_count >= cfg.stagnation_limit:
                if restarts >= cfg.max_restarts:
                    if verbose:
                        print(f"  [!] Limita de {cfg.max_restarts} restart-uri atinsa.")
                    break

                restarts += 1
                # Rata de mutatie creste cu fiecare restart (nu cu stagnarea,
                # care se reseteaza la 0 dupa fiecare restart)
                restart_ratio = min(restarts / cfg.max_restarts, 1.0)
                mutation_rate = cfg.mutation_rate + restart_ratio * (
                    cfg.mutation_rate_max - cfg.mutation_rate
                )

                if verbose:
                    print(
                        f"  [~] Restart #{restarts} la gen {generation} "
                        f"(stagnare {stagnation_count} gen, mut={mutation_rate:.3f})"
                    )

                population = partial_restart(
                    population,
                    fitnesses,
                    puzzle_board,
                    fixed_mask,
                    cfg.elite_count,
                    cfg.restart_fraction,
                )
                fitnesses = fitness_population(population)
                stagnation_count = 0

        elapsed_sec = time.perf_counter() - start
        solved = best_fitness == self.MAX_FITNESS

        if verbose:
            self._print_footer(solved, best_fitness, generation, restarts, elapsed_sec)

        return GAResult(
            solved=solved,
            solution=best_individual if solved else best_individual,
            best_fitness=best_fitness,
            generations=generation,
            restarts=restarts,
            elapsed_sec=elapsed_sec,
            fitness_history=fitness_history,
            avg_fitness_history=avg_fitness_history,
        )

    @staticmethod
    def _print_header(cfg: GAConfig) -> None:
        print("\n" + "=" * 65)
        print("  SUDOKU SOLVER - ALGORITM GENETIC")
        print("=" * 65)
        print(f"  Populatie: {cfg.pop_size} | Generatii max: {cfg.max_generations}")
        print(
            f"  Mutatie: {cfg.mutation_rate} -> {cfg.mutation_rate_max} | "
            f"Crossover: {cfg.crossover_rate}"
        )
        print(
            f"  Turnir k={cfg.tournament_k} | Elite: {cfg.elite_count} | "
            f"Stagnare limit: {cfg.stagnation_limit}"
        )
        print("=" * 65)

    @staticmethod
    def _print_footer(
        solved: bool, best_fitness: int, generation: int, restarts: int, elapsed: float
    ) -> None:
        print("\n" + "=" * 65)
        if solved:
            print(f"  SOLUTIE GASITA! (gen {generation}, {restarts} restart-uri)")
        else:
            print(
                f"  Fara solutie. Best fitness: {best_fitness}/162 "
                f"(gen {generation}, {restarts} restart-uri)"
            )
        print(f"  Timp total: {elapsed:.2f}s")
        print("=" * 65)
