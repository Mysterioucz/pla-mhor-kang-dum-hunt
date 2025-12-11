"""
Ant Colony Optimization for Traveling Salesperson Problem (TSP).
"""

import numpy as np
from typing import List, Tuple, Optional
from aco_base import ACOBase


class ACOTSP(ACOBase):
    """
    ACO implementation for solving the Traveling Salesperson Problem.

    Parameters:
    -----------
    cities : np.ndarray
        Array of city coordinates, shape (n_cities, 2)
    """

    def __init__(
        self,
        cities: np.ndarray,
        n_ants: int = 10,
        n_iterations: int = 100,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.5,
        q: float = 100,
        seed: Optional[int] = None,
    ):
        super().__init__(n_ants, n_iterations, alpha, beta, rho, q, seed)

        self.cities = cities
        self.n_cities = len(cities)

        # Calculate distance matrix
        self.distances = self._calculate_distances()

        # Calculate heuristic (inverse distance)
        self.heuristic = self._calculate_heuristic()

        # Initialize pheromone matrix (city x city)
        self.initialize_pheromone((self.n_cities, self.n_cities))

    def _calculate_distances(self) -> np.ndarray:
        """Calculate Euclidean distance matrix between all cities."""
        distances = np.zeros((self.n_cities, self.n_cities))

        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j:
                    distances[i, j] = np.sqrt(
                        (self.cities[i, 0] - self.cities[j, 0]) ** 2
                        + (self.cities[i, 1] - self.cities[j, 1]) ** 2
                    )

        return distances

    def _calculate_heuristic(self) -> np.ndarray:
        """
        Calculate heuristic matrix (visibility).
        η_ij = 1 / distance(i, j)
        """
        heuristic = np.zeros((self.n_cities, self.n_cities))

        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j:
                    heuristic[i, j] = 1.0 / (self.distances[i, j] + 1e-10)

        return heuristic

    def _calculate_path_cost(self, path: List[int]) -> float:
        """Calculate the total cost (distance) of a path."""
        cost = 0.0
        for i in range(len(path) - 1):
            cost += self.distances[path[i], path[i + 1]]

        # Add distance from last city back to first (complete the tour)
        if len(path) > 0:
            cost += self.distances[path[-1], path[0]]

        return cost

    def _construct_solution(self) -> Tuple[List[int], float]:
        """
        Construct a TSP tour for a single ant.

        Returns:
        --------
        path : List[int]
            Tour (list of city indices)
        cost : float
            Total tour distance
        """
        # Start from a random city
        current_city = np.random.randint(self.n_cities)
        path = [current_city]
        visited = {current_city}

        # Visit all cities
        while len(visited) < self.n_cities:
            # Get unvisited cities
            unvisited = [city for city in range(self.n_cities) if city not in visited]

            # Calculate probabilities for unvisited cities
            probs = self.calculate_probabilities(
                current_city, unvisited, self.heuristic
            )

            # Select next city
            next_city = self.select_next(current_city, unvisited, probs)

            # Move to next city
            path.append(next_city)
            visited.add(next_city)
            current_city = next_city

        # Calculate total cost
        cost = self._calculate_path_cost(path)

        return path, cost

    def deposit_pheromone(self, path: List[int], cost: float):
        """
        Deposit pheromone along a TSP tour (including return to start).

        Parameters:
        -----------
        path : List[int]
            Tour taken by an ant
        cost : float
            Total tour distance
        """
        if cost == 0 or cost == float("inf"):
            return

        # Calculate pheromone amount to deposit
        deposit_amount = self.q / cost

        # Deposit pheromone on each edge in the tour
        for i in range(len(path)):
            from_city = path[i]
            to_city = path[(i + 1) % len(path)]  # Wrap around to complete tour

            # Deposit on both directions (symmetric)
            self.pheromone[from_city, to_city] += deposit_amount
            self.pheromone[to_city, from_city] += deposit_amount

    def run(self) -> Tuple[List[int], float, List[float]]:
        """
        Run the ACO algorithm for TSP.

        Returns:
        --------
        best_path : List[int]
            Best tour found (list of city indices)
        best_cost : float
            Cost of the best tour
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

            # Deposit pheromone
            for path, cost in zip(paths, costs):
                self.deposit_pheromone(path, cost)

            # Record best cost for this iteration
            self.cost_history.append(self.best_cost)

        return self.best_path, self.best_cost, self.cost_history


def greedy_tsp(cities: np.ndarray, start_city: int = 0) -> Tuple[List[int], float]:
    """
    Greedy algorithm for TSP (nearest neighbor heuristic).

    Parameters:
    -----------
    cities : np.ndarray
        Array of city coordinates, shape (n_cities, 2)
    start_city : int
        Starting city index

    Returns:
    --------
    path : List[int]
        Tour found
    cost : float
        Total tour distance
    """
    n_cities = len(cities)

    # Calculate distance matrix
    distances = np.zeros((n_cities, n_cities))
    for i in range(n_cities):
        for j in range(n_cities):
            if i != j:
                distances[i, j] = np.sqrt(
                    (cities[i, 0] - cities[j, 0]) ** 2
                    + (cities[i, 1] - cities[j, 1]) ** 2
                )

    current = start_city
    path = [current]
    visited = {current}
    cost = 0.0

    # Visit all cities
    while len(visited) < n_cities:
        # Find nearest unvisited city
        unvisited = [city for city in range(n_cities) if city not in visited]

        nearest = min(unvisited, key=lambda city: distances[current, city])

        cost += distances[current, nearest]
        path.append(nearest)
        visited.add(nearest)
        current = nearest

    # Return to start city
    cost += distances[current, start_city]

    return path, cost


def generate_random_cities(
    n_cities: int, bounds: Tuple[float, float] = (0, 100), seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate random city coordinates.

    Parameters:
    -----------
    n_cities : int
        Number of cities
    bounds : Tuple[float, float]
        Min and max coordinates
    seed : int
        Random seed

    Returns:
    --------
    cities : np.ndarray
        Array of city coordinates, shape (n_cities, 2)
    """
    if seed is not None:
        np.random.seed(seed)

    cities = np.random.uniform(bounds[0], bounds[1], size=(n_cities, 2))
    return cities
