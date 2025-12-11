"""
Base Ant Colony Optimization (ACO) implementation.
This module provides the core ACO algorithm components.
"""

import numpy as np
from typing import List, Tuple, Callable, Optional


class ACOBase:
    """
    Base class for Ant Colony Optimization algorithm.

    Parameters:
    -----------
    n_ants : int
        Number of ants in the colony
    n_iterations : int
        Number of iterations to run the algorithm
    alpha : float
        Pheromone influence weight (default: 1.0)
    beta : float
        Heuristic influence weight (default: 2.0)
    rho : float
        Evaporation rate (default: 0.5)
    q : float
        Pheromone deposit constant (default: 100)
    """

    def __init__(
        self,
        n_ants: int = 10,
        n_iterations: int = 100,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.5,
        q: float = 100,
        seed: Optional[int] = None,
    ):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha  # Pheromone weight
        self.beta = beta  # Heuristic weight
        self.rho = rho  # Evaporation rate
        self.q = q  # Pheromone deposit constant

        self.pheromone = None
        self.best_path = None
        self.best_cost = float("inf")
        self.cost_history = []

        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)

    def initialize_pheromone(self, shape: Tuple, initial_value: float = 1.0):
        """Initialize pheromone matrix with uniform values."""
        self.pheromone = np.ones(shape) * initial_value

    def calculate_probabilities(
        self, current: int, allowed: List[int], heuristic: np.ndarray
    ) -> np.ndarray:
        """
        Calculate transition probabilities for allowed moves.

        P_ij = (τ_ij^α * η_ij^β) / Σ(τ_il^α * η_il^β)

        Parameters:
        -----------
        current : int
            Current position
        allowed : List[int]
            List of allowed next positions
        heuristic : np.ndarray
            Heuristic information matrix (visibility)

        Returns:
        --------
        probabilities : np.ndarray
            Probability distribution over allowed moves
        """
        if len(allowed) == 0:
            return np.array([])

        # Get pheromone and heuristic values for allowed moves
        pheromones = np.array([self.pheromone[current, j] for j in allowed])
        heuristics = np.array([heuristic[current, j] for j in allowed])

        # Avoid division by zero in heuristic
        heuristics = np.maximum(heuristics, 1e-10)

        # Calculate numerator: τ^α * η^β
        numerator = (pheromones**self.alpha) * (heuristics**self.beta)

        # Avoid division by zero
        denominator = np.sum(numerator)
        if denominator == 0:
            # If all numerators are zero, use uniform distribution
            return np.ones(len(allowed)) / len(allowed)

        probabilities = numerator / denominator
        return probabilities

    def select_next(
        self, current: int, allowed: List[int], probabilities: np.ndarray
    ) -> int:
        """
        Stochastically select next position based on probabilities.

        Parameters:
        -----------
        current : int
            Current position
        allowed : List[int]
            List of allowed next positions
        probabilities : np.ndarray
            Probability distribution

        Returns:
        --------
        next_pos : int
            Selected next position
        """
        if len(allowed) == 0:
            return current

        # Normalize probabilities to ensure they sum to 1
        probabilities = probabilities / np.sum(probabilities)

        # Stochastic selection
        next_pos = np.random.choice(allowed, p=probabilities)
        return next_pos

    def evaporate_pheromone(self):
        """
        Apply pheromone evaporation.

        τ_ij ← (1 - ρ) * τ_ij
        """
        self.pheromone *= 1 - self.rho

    def deposit_pheromone(self, path: List[int], cost: float):
        """
        Deposit pheromone along a path.

        Δτ_ij = Q / L_k

        Parameters:
        -----------
        path : List[int]
            Path taken by an ant
        cost : float
            Cost (length) of the path
        """
        if cost == 0:
            return

        # Calculate pheromone amount to deposit
        deposit_amount = self.q / cost

        # Deposit pheromone on each edge in the path
        for i in range(len(path) - 1):
            from_node = path[i]
            to_node = path[i + 1]
            self.pheromone[from_node, to_node] += deposit_amount

    def update_best_solution(self, path: List[int], cost: float):
        """Update the best solution found so far."""
        if cost < self.best_cost:
            self.best_cost = cost
            self.best_path = path.copy()

    def run(self):
        """
        Run the ACO algorithm.
        This method should be overridden by subclasses.
        """
        raise NotImplementedError("Subclasses must implement the run method")
