"""
Ant Colony Optimization for Shortest Path Problem on a Grid.
"""

import numpy as np
from typing import List, Tuple, Optional
from aco_base import ACOBase


class ACOShortestPath(ACOBase):
    """
    ACO implementation for finding the shortest path on a grid.

    Parameters:
    -----------
    grid : np.ndarray
        2D grid where 0 = free cell, 1 = obstacle
    start : Tuple[int, int]
        Start position (row, col)
    goal : Tuple[int, int]
        Goal position (row, col)
    """

    def __init__(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        n_ants: int = 10,
        n_iterations: int = 100,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.5,
        q: float = 100,
        seed: Optional[int] = None,
    ):
        super().__init__(n_ants, n_iterations, alpha, beta, rho, q, seed)

        self.grid = grid
        self.rows, self.cols = grid.shape
        self.start = start
        self.goal = goal

        # Create position to index mapping
        self.n_positions = self.rows * self.cols

        # Initialize pheromone matrix (position x position)
        self.initialize_pheromone((self.n_positions, self.n_positions))

        # Calculate heuristic (inverse Euclidean distance to goal)
        self.heuristic = self._calculate_heuristic()

    def _pos_to_idx(self, row: int, col: int) -> int:
        """Convert (row, col) to flat index."""
        return row * self.cols + col

    def _idx_to_pos(self, idx: int) -> Tuple[int, int]:
        """Convert flat index to (row, col)."""
        return (idx // self.cols, idx % self.cols)

    def _calculate_heuristic(self) -> np.ndarray:
        """
        Calculate heuristic matrix (visibility).
        η_ij = 1 / distance(i, goal)
        """
        heuristic = np.zeros((self.n_positions, self.n_positions))

        for i in range(self.n_positions):
            row_i, col_i = self._idx_to_pos(i)

            # Get valid neighbors
            neighbors = self._get_neighbors(row_i, col_i)

            for row_j, col_j in neighbors:
                j = self._pos_to_idx(row_j, col_j)

                # Distance from neighbor to goal
                dist_to_goal = np.sqrt(
                    (row_j - self.goal[0]) ** 2 + (col_j - self.goal[1]) ** 2
                )

                # Heuristic is inverse distance (higher = better)
                heuristic[i, j] = 1.0 / (dist_to_goal + 1e-10)

        return heuristic

    def _get_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """
        Get valid neighbor positions (4-connected: up, down, left, right).
        """
        neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

        for dr, dc in directions:
            new_row, new_col = row + dr, col + dc

            # Check bounds
            if 0 <= new_row < self.rows and 0 <= new_col < self.cols:
                # Check if not an obstacle
                if self.grid[new_row, new_col] == 0:
                    neighbors.append((new_row, new_col))

        return neighbors

    def _construct_solution(self) -> Tuple[List[int], float]:
        """
        Construct a solution for a single ant.

        Returns:
        --------
        path : List[int]
            List of position indices
        cost : float
            Path length (number of steps)
        """
        current_pos = self.start
        current_idx = self._pos_to_idx(*current_pos)

        path = [current_idx]
        visited = {current_idx}

        max_steps = self.rows * self.cols  # Prevent infinite loops
        steps = 0

        while current_pos != self.goal and steps < max_steps:
            # Get valid neighbors
            neighbors = self._get_neighbors(*current_pos)

            # Filter out visited positions
            allowed_neighbors = [
                (r, c) for r, c in neighbors if self._pos_to_idx(r, c) not in visited
            ]

            if not allowed_neighbors:
                # Dead end - return incomplete path with high cost
                return path, float("inf")

            # Convert to indices
            allowed_indices = [self._pos_to_idx(r, c) for r, c in allowed_neighbors]

            # Calculate probabilities
            probs = self.calculate_probabilities(
                current_idx, allowed_indices, self.heuristic
            )

            # Select next position
            next_idx = self.select_next(current_idx, allowed_indices, probs)
            next_pos = self._idx_to_pos(next_idx)

            # Move to next position
            path.append(next_idx)
            visited.add(next_idx)
            current_pos = next_pos
            current_idx = next_idx
            steps += 1

        # Calculate cost (path length)
        if current_pos == self.goal:
            cost = len(path) - 1  # Number of steps
        else:
            cost = float("inf")  # Failed to reach goal

        return path, cost

    def run(self) -> Tuple[List[Tuple[int, int]], float, List[float]]:
        """
        Run the ACO algorithm for shortest path.

        Returns:
        --------
        best_path : List[Tuple[int, int]]
            Best path found as list of (row, col) positions
        best_cost : float
            Cost of the best path
        cost_history : List[float]
            Best cost at each iteration
        """
        self.cost_history = []

        for iteration in range(self.n_iterations):
            # Store paths and costs for this iteration
            paths = []
            costs = []

            # Each ant constructs a solution
            for ant in range(self.n_ants):
                path, cost = self._construct_solution()
                paths.append(path)
                costs.append(cost)

                # Update best solution
                self.update_best_solution(path, cost)

            # Evaporate pheromone
            self.evaporate_pheromone()

            # Deposit pheromone (only from successful ants)
            for path, cost in zip(paths, costs):
                if cost < float("inf"):
                    self.deposit_pheromone(path, cost)

            # Record best cost for this iteration
            self.cost_history.append(self.best_cost)

        # Convert best path from indices to positions
        if self.best_path:
            best_path_positions = [self._idx_to_pos(idx) for idx in self.best_path]
        else:
            best_path_positions = []

        return best_path_positions, self.best_cost, self.cost_history


def greedy_shortest_path(
    grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
) -> Tuple[List[Tuple[int, int]], float]:
    """
    Greedy algorithm for shortest path (always move closer to goal).

    Parameters:
    -----------
    grid : np.ndarray
        2D grid where 0 = free cell, 1 = obstacle
    start : Tuple[int, int]
        Start position
    goal : Tuple[int, int]
        Goal position

    Returns:
    --------
    path : List[Tuple[int, int]]
        Path found
    cost : float
        Path length
    """
    rows, cols = grid.shape
    current = start
    path = [current]
    visited = {current}

    max_steps = rows * cols
    steps = 0

    while current != goal and steps < max_steps:
        row, col = current

        # Get valid neighbors
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_row, new_col = row + dr, col + dc
            if 0 <= new_row < rows and 0 <= new_col < cols:
                if grid[new_row, new_col] == 0 and (new_row, new_col) not in visited:
                    neighbors.append((new_row, new_col))

        if not neighbors:
            # Dead end
            return path, float("inf")

        # Choose neighbor closest to goal
        best_neighbor = min(
            neighbors,
            key=lambda pos: np.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2),
        )

        path.append(best_neighbor)
        visited.add(best_neighbor)
        current = best_neighbor
        steps += 1

    if current == goal:
        return path, len(path) - 1
    else:
        return path, float("inf")
