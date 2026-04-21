"""
Punct de intrare principal pentru Sudoku GA Solver.

Mod de utilizare:
    python main.py                              # puzzle easy, parametri impliciiti
    python main.py --puzzle data/medium.txt
    python main.py --puzzle data/hard.txt --pop 300 --generations 5000
    python main.py --benchmark                  # compara toate cele 3 puzzle-uri
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Adauga radacina proiectului in path pentru import-uri relative
sys.path.insert(0, os.path.dirname(__file__))

from src.ga_solver import GAConfig, GAResult, GASolver
from src.sudoku import Sudoku


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sudoku Solver cu Algoritm Genetic",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--puzzle",
        default="data/easy.txt",
        help="Calea catre fisierul puzzle (.txt)",
    )
    parser.add_argument("--pop", type=int, default=200, help="Marimea populatiei")
    parser.add_argument(
        "--generations", type=int, default=2000, help="Numarul maxim de generatii"
    )
    parser.add_argument(
        "--mutation", type=float, default=0.15, help="Rata initiala de mutatie"
    )
    parser.add_argument(
        "--crossover", type=float, default=0.80, help="Rata de crossover"
    )
    parser.add_argument(
        "--tournament", type=int, default=5, help="Marimea turnirului de selectie"
    )
    parser.add_argument(
        "--elite", type=int, default=4, help="Numarul de indivizi elit pastrati"
    )
    parser.add_argument(
        "--stagnation",
        type=int,
        default=50,
        help="Generatii fara imbunatatire pana la restart",
    ) 
    parser.add_argument(
        "--restarts", type=int, default=20, help="Numarul maxim de restart-uri partiale"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed aleator pentru reproductibilitate"
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Dezactiveaza graficul de convergenta"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Ruleaza pe toate cele 3 puzzle-uri si compara rezultatele",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> GAConfig:
    return GAConfig(
        pop_size=args.pop,
        max_generations=args.generations,
        mutation_rate=args.mutation,
        crossover_rate=args.crossover,
        tournament_k=args.tournament,
        elite_count=args.elite,
        stagnation_limit=args.stagnation,
        max_restarts=args.restarts,
    )


def plot_convergence(
    result: GAResult, puzzle_name: str, save_path: str | None = None
) -> None:
    """Afiseaza graficul de convergenta a fitness-ului."""
    fig, ax = plt.subplots(figsize=(10, 5))

    generations = list(range(1, len(result.fitness_history) + 1))
    ax.plot(generations, result.fitness_history, label="Fitness maxim", linewidth=1.5, color="#2563eb")
    ax.plot(
        generations,
        result.avg_fitness_history,
        label="Fitness mediu",
        linewidth=1.0,
        linestyle="--",
        color="#f59e0b",
        alpha=0.8,
    )
    ax.axhline(y=162, color="#16a34a", linestyle=":", linewidth=1.2, label="Fitness optim (162)")

    ax.set_xlabel("Generatie", fontsize=12)
    ax.set_ylabel("Fitness", fontsize=12)
    ax.set_title(
        f"Convergenta GA - {puzzle_name}\n"
        f"(Gen: {result.generations} | Restarts: {result.restarts} | "
        f"Solved: {'DA' if result.solved else 'NU'} | Time: {result.elapsed_sec:.1f}s)",
        fontsize=11,
    )
    ax.legend(fontsize=10)
    ax.set_ylim(0, 170)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Grafic salvat: {save_path}")

    plt.show()


def plot_benchmark(results: dict[str, GAResult]) -> None:
    """Afiseaza grafic comparativ pentru mai multe puzzle-uri."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = {"easy": "#16a34a", "medium": "#f59e0b", "hard": "#dc2626"}

    for ax, (name, result) in zip(axes, results.items()):
        generations = list(range(1, len(result.fitness_history) + 1))
        color = colors.get(name, "#2563eb")
        ax.plot(generations, result.fitness_history, color=color, linewidth=1.5, label="Best")
        ax.plot(
            generations,
            result.avg_fitness_history,
            color=color,
            linewidth=1.0,
            linestyle="--",
            alpha=0.6,
            label="Avg",
        )
        ax.axhline(y=162, color="black", linestyle=":", linewidth=1.0)
        ax.set_title(
            f"{name.capitalize()}\n"
            f"Best: {result.best_fitness} | "
            f"{'REZOLVAT' if result.solved else 'NEREZOLAVAT'}\n"
            f"Gen: {result.generations} | Time: {result.elapsed_sec:.1f}s",
            fontsize=10,
        )
        ax.set_xlabel("Generatie")
        ax.set_ylabel("Fitness")
        ax.set_ylim(0, 170)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Comparatie GA Sudoku - Easy / Medium / Hard", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def run_single(args: argparse.Namespace) -> None:
    puzzle_path = args.puzzle
    puzzle_name = os.path.splitext(os.path.basename(puzzle_path))[0]

    print(f"\nIncarc puzzle: {puzzle_path}")
    try:
        sudoku = Sudoku.load(puzzle_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Eroare la incarcare puzzle: {e}")
        sys.exit(1)

    if not sudoku.is_valid_puzzle():
        print("Puzzle invalid: celulele fixe se contrazic!")
        sys.exit(1)

    print(f"Celule goale: {sudoku.num_empty()} / 81")
    sudoku.display(title="Puzzle initial:")

    config = build_config(args)
    solver = GASolver(sudoku, config)
    result = solver.solve(verbose=True, seed=args.seed)

    if result.solution is not None:
        status = "Solutie gasita" if result.solved else "Cea mai buna aproximare"
        sudoku.display(result.solution, title=f"\n{status} (fitness={result.best_fitness}/162):")

    if not args.no_plot and result.fitness_history:
        plot_convergence(result, puzzle_name)


def run_benchmark(args: argparse.Namespace) -> None:
    puzzles = {
        "easy": "data/easy.txt",
        "medium": "data/medium.txt",
        "hard": "data/hard.txt",
    }
    config = build_config(args)
    results: dict[str, GAResult] = {}

    print("\n" + "=" * 65)
    print("  BENCHMARK - toate puzzle-urile")
    print("=" * 65)

    summary_rows = []
    for name, path in puzzles.items():
        print(f"\n>>> Puzzle: {name.upper()} ({path})")
        try:
            sudoku = Sudoku.load(path)
        except (FileNotFoundError, ValueError) as e:
            print(f"  Eroare: {e} - skip")
            continue

        solver = GASolver(sudoku, config)
        result = solver.solve(verbose=True, seed=args.seed)
        results[name] = result

        sudoku.display(title="Puzzle initial:")
        if result.solution is not None:
            status = "Solutie" if result.solved else "Best"
            sudoku.display(result.solution, title=f"{status} (fitness={result.best_fitness}):")

        summary_rows.append(
            (name, result.solved, result.best_fitness, result.generations, result.restarts, result.elapsed_sec)
        )

    print("\n" + "=" * 65)
    print(f"  {'Puzzle':<10} {'Rezolvat':<10} {'Fitness':<10} {'Generatii':<12} {'Restarts':<10} {'Timp (s)'}")
    print("-" * 65)
    for row in summary_rows:
        name, solved, fit, gen, rst, t = row
        print(f"  {name:<10} {'DA' if solved else 'NU':<10} {fit:<10} {gen:<12} {rst:<10} {t:.2f}")
    print("=" * 65)

    if not args.no_plot and results:
        plot_benchmark(results)


def main() -> None:
    matplotlib.use("TkAgg") if sys.platform == "win32" else None
    args = parse_args()

    if args.benchmark:
        run_benchmark(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
