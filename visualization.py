"""
Visualization and analysis utilities for ACO experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import List, Tuple, Dict, Optional


def plot_convergence(
    cost_histories: Dict[str, List[float]],
    title: str = "ACO Convergence",
    xlabel: str = "Iteration",
    ylabel: str = "Best Cost",
    figsize: Tuple[int, int] = (10, 6),
):
    """
    Plot convergence curves for multiple runs or configurations.

    Parameters:
    -----------
    cost_histories : Dict[str, List[float]]
        Dictionary mapping labels to cost histories
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    figsize : Tuple[int, int]
        Figure size
    """
    plt.figure(figsize=figsize)

    for label, history in cost_histories.items():
        plt.plot(history, label=label, linewidth=2)

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_grid_path(
    grid: np.ndarray,
    path: List[Tuple[int, int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
    title: str = "Path on Grid",
    figsize: Tuple[int, int] = (10, 10),
):
    """
    Visualize a path on a grid with obstacles.

    Parameters:
    -----------
    grid : np.ndarray
        2D grid (0 = free, 1 = obstacle)
    path : List[Tuple[int, int]]
        Path as list of (row, col) positions
    start : Tuple[int, int]
        Start position
    goal : Tuple[int, int]
        Goal position
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    """
    rows, cols = grid.shape

    fig, ax = plt.subplots(figsize=figsize)

    # Draw grid - Match style of Waterway Navigation Map
    # 0 = water (blue), 1 = obstacle (white/land)
    # We use 1-grid so water is 1 (blue) and obstacle is 0 (white)
    ax.imshow(1 - grid, cmap="Blues", origin="upper", alpha=0.8)

    # Draw path
    if path and len(path) > 0:
        path_array = np.array(path)
        ax.plot(
            path_array[:, 1],
            path_array[:, 0],
            color="orange",  # Orange contrasts well with blue water
            linewidth=3,
            marker="o",
            markersize=5,
            label="Path",
            alpha=0.8,
        )

    # Draw start and goal
    ax.plot(
        start[1],
        start[0],
        "go",
        markersize=10,  # Reduced size
        label="Start",
        markeredgecolor="darkgreen",
        markeredgewidth=2,
        zorder=5,
    )
    ax.plot(
        goal[1],
        goal[0],
        "r*",
        markersize=12,  # Reduced size
        label="Goal",
        markeredgecolor="darkred",
        markeredgewidth=2,
        zorder=5,
    )

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)

    # Set ticks at integers for labels
    ax.set_xticks(np.arange(0, cols, 1))
    ax.set_yticks(np.arange(0, rows, 1))

    # Set minor ticks at 0.5 offsets for grid lines (cell borders)
    # This frames the 1-unit cells, matching the WaterMap style
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)

    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Row", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)

    # Grid on minor ticks only
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.grid(visible=False, which="major")

    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


def plot_tsp_tour(
    cities: np.ndarray,
    tour: List[int],
    title: str = "TSP Tour",
    figsize: Tuple[int, int] = (10, 10),
):
    """
    Visualize a TSP tour.

    Parameters:
    -----------
    cities : np.ndarray
        Array of city coordinates, shape (n_cities, 2)
    tour : List[int]
        Tour as list of city indices
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Draw cities
    ax.scatter(
        cities[:, 0],
        cities[:, 1],
        c="red",
        s=200,
        zorder=3,
        edgecolors="darkred",
        linewidth=2,
        label="Cities",
    )

    # Label cities
    for i, (x, y) in enumerate(cities):
        ax.annotate(
            str(i),
            (x, y),
            fontsize=10,
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )

    # Draw tour
    if tour and len(tour) > 0:
        tour_coords = cities[tour]
        # Close the tour
        tour_coords = np.vstack([tour_coords, tour_coords[0]])
        ax.plot(
            tour_coords[:, 0],
            tour_coords[:, 1],
            "b-",
            linewidth=2,
            alpha=0.6,
            label="Tour",
        )

        # Draw arrows to show direction
        for i in range(len(tour)):
            start = cities[tour[i]]
            end = cities[tour[(i + 1) % len(tour)]]
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            ax.arrow(
                start[0],
                start[1],
                dx * 0.8,
                dy * 0.8,
                head_width=2,
                head_length=2,
                fc="blue",
                ec="blue",
                alpha=0.4,
                zorder=2,
            )

    ax.set_xlabel("X Coordinate", fontsize=12)
    ax.set_ylabel("Y Coordinate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)

    # Set ticks every 20 units for labels
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))

    # Set minor ticks at 2.5 offsets for grid lines (framing the 5-unit cells)
    # This matches the WaterMap style where grid lines are between the coordinates
    ax.set_xticks(np.arange(-2.5, 102.5, 5), minor=True)
    ax.set_yticks(np.arange(-2.5, 102.5, 5), minor=True)

    # Grid on minor ticks only
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.grid(visible=False, which="major")

    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


def plot_parameter_sensitivity(
    results: Dict[str, Tuple[float, List[float]]],
    param_name: str,
    title: str = "Parameter Sensitivity Analysis",
    figsize: Tuple[int, int] = (12, 5),
):
    """
    Plot parameter sensitivity analysis.

    Parameters:
    -----------
    results : Dict[str, Tuple[float, List[float]]]
        Dictionary mapping parameter values (as strings) to (best_cost, cost_history)
    param_name : str
        Name of the parameter being tested
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Extract data
    param_values = []
    best_costs = []

    for param_str, (best_cost, _) in results.items():
        param_values.append(param_str)
        best_costs.append(best_cost)

    # Plot 1: Best cost vs parameter value
    ax1.bar(range(len(param_values)), best_costs, color="steelblue", alpha=0.7)
    ax1.set_xticks(range(len(param_values)))
    ax1.set_xticklabels(param_values, rotation=45, ha="right")
    ax1.set_xlabel(param_name, fontsize=12)
    ax1.set_ylabel("Best Cost", fontsize=12)
    ax1.set_title(f"Best Cost vs {param_name}", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    # Plot 2: Convergence curves
    for param_str, (_, history) in results.items():
        ax2.plot(history, label=f"{param_name}={param_str}", linewidth=2)

    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("Best Cost", fontsize=12)
    ax2.set_title("Convergence Comparison", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def compare_algorithms(
    results: Dict[str, Tuple[float, Optional[List[float]]]],
    title: str = "Algorithm Comparison",
    figsize: Tuple[int, int] = (12, 5),
):
    """
    Compare multiple algorithms' performance.

    Parameters:
    -----------
    results : Dict[str, Tuple[float, Optional[List[float]]]]
        Dictionary mapping algorithm names to (final_cost, cost_history)
        cost_history can be None for non-iterative algorithms
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: Bar chart of final costs
    algorithms = list(results.keys())
    costs = [results[alg][0] for alg in algorithms]

    colors = ["steelblue", "coral", "lightgreen", "gold", "plum"]
    ax1.bar(range(len(algorithms)), costs, color=colors[: len(algorithms)], alpha=0.7)
    ax1.set_xticks(range(len(algorithms)))
    ax1.set_xticklabels(algorithms, rotation=45, ha="right")
    ax1.set_ylabel("Final Cost", fontsize=12)
    ax1.set_title("Final Solution Quality", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for i, cost in enumerate(costs):
        ax1.text(i, cost, f"{cost:.2f}", ha="center", va="bottom", fontsize=10)

    # Plot 2: Convergence curves (only for iterative algorithms)
    for alg, (_, history) in results.items():
        if history is not None:
            ax2.plot(history, label=alg, linewidth=2.5)

    # Add horizontal lines for non-iterative algorithms
    for alg, (cost, history) in results.items():
        if history is None:
            ax2.axhline(
                y=cost, linestyle="--", linewidth=2, label=f"{alg} (Final)", alpha=0.7
            )

    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("Best Cost", fontsize=12)
    ax2.set_title("Convergence Over Time", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def create_simple_grid(
    rows: int, cols: int, obstacle_density: float = 0.2, seed: Optional[int] = None
) -> np.ndarray:
    """
    Create a simple grid with random obstacles.

    Parameters:
    -----------
    rows : int
        Number of rows
    cols : int
        Number of columns
    obstacle_density : float
        Fraction of cells that should be obstacles (0-1)
    seed : int
        Random seed

    Returns:
    --------
    grid : np.ndarray
        2D grid (0 = free, 1 = obstacle)
    """
    if seed is not None:
        np.random.seed(seed)

    grid = (np.random.random((rows, cols)) < obstacle_density).astype(int)
    return grid


def create_maze_grid(rows: int, cols: int, seed: Optional[int] = None) -> np.ndarray:
    """
    Create a more structured maze-like grid.

    Parameters:
    -----------
    rows : int
        Number of rows
    cols : int
        Number of columns
    seed : int
        Random seed

    Returns:
    --------
    grid : np.ndarray
        2D grid (0 = free, 1 = obstacle)
    """
    if seed is not None:
        np.random.seed(seed)

    grid = np.zeros((rows, cols), dtype=int)

    # Add horizontal walls with gaps
    for i in range(2, rows - 2, 3):
        gap = np.random.randint(0, cols)
        for j in range(cols):
            if j != gap:
                grid[i, j] = 1

    # Add vertical walls with gaps
    for j in range(2, cols - 2, 3):
        gap = np.random.randint(0, rows)
        for i in range(rows):
            if i != gap:
                grid[i, j] = 1

    return grid


def print_results_table(results: Dict[str, Dict[str, float]]):
    """
    Print a formatted table of results.

    Parameters:
    -----------
    results : Dict[str, Dict[str, float]]
        Nested dictionary: {algorithm: {metric: value}}
    """
    # Get all metrics
    all_metrics = set()
    for metrics in results.values():
        all_metrics.update(metrics.keys())
    all_metrics = sorted(all_metrics)

    # Print header
    header = f"{'Algorithm':<20} " + " ".join([f"{m:>12}" for m in all_metrics])
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    # Print rows
    for alg, metrics in results.items():
        row = f"{alg:<20} "
        for metric in all_metrics:
            value = metrics.get(metric, float("nan"))
            row += f"{value:>12.3f} "
        print(row)

    print("=" * len(header))
