import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import sys
import os

# Add current directory to path to import local modules
sys.path.append(os.getcwd())

from aco_tsp import ACOTSP, generate_random_cities


def create_tsp_video():
    print("Initializing TSP Video Generation...")

    # 1. Setup Problem (Same as main.ipynb)
    n_breeding_sites = 20
    # Use same seed as main.ipynb for consistency
    breeding_sites = generate_random_cities(n_breeding_sites, bounds=(0, 100), seed=11)
    usv_base_location = np.array([50.0, 50.0])

    # Combine: Base is index 0
    all_locations = np.vstack([usv_base_location.reshape(1, -1), breeding_sites])

    # 2. Initialize ACO
    n_ants = 30
    n_iterations = 100  # Reduced for video length, or we can do more frames

    aco = ACOTSP(
        cities=all_locations,
        n_ants=n_ants,
        n_iterations=n_iterations,
        alpha=1.0,
        beta=2.0,
        rho=0.5,
        q=100,
        seed=42,
    )

    # 3. Setup Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    def init():
        ax.clear()
        return []

    def update(frame):
        ax.clear()

        # --- Run One Iteration of ACO ---
        # This logic mimics the loop inside ACOTSP.run()
        paths = []
        costs = []

        # Track best of this iteration
        iter_best_path = None
        iter_best_cost = float("inf")

        for ant in range(aco.n_ants):
            path, cost = aco._construct_solution()
            paths.append(path)
            costs.append(cost)

            if cost < iter_best_cost:
                iter_best_cost = cost
                iter_best_path = path

            aco.update_best_solution(path, cost)

        aco.evaporate_pheromone()
        for path, cost in zip(paths, costs):
            aco.deposit_pheromone(path, cost)

        # --- Plotting ---

        # -1. Plot All Ant Paths (Visualizing the Swarm Exploration)
        # This shows the "chaos" and exploration of the swarm in real-time
        for path in paths:
            tour_coords = all_locations[path]
            # Close the tour
            tour_coords = np.vstack([tour_coords, tour_coords[0]])
            ax.plot(
                tour_coords[:, 0],
                tour_coords[:, 1],
                "g-",
                linewidth=0.5,
                alpha=0.05,
                zorder=0,
            )

        # 0. Plot Pheromone Trails (Visualizing the Swarm Intelligence)
        # Normalize pheromones for visualization
        if aco.pheromone is not None:
            max_pheromone = np.max(aco.pheromone)
            # Only plot strong pheromone trails to avoid clutter
            threshold = np.percentile(aco.pheromone, 80)  # Top 20%

            rows, cols = aco.pheromone.shape
            for i in range(rows):
                for j in range(i + 1, cols):  # Symmetric
                    strength = aco.pheromone[i, j]
                    if strength > threshold:
                        # Normalize alpha between 0.05 and 0.3
                        alpha = 0.05 + 0.25 * (strength / max_pheromone)
                        start = all_locations[i]
                        end = all_locations[j]
                        ax.plot(
                            [start[0], end[0]],
                            [start[1], end[1]],
                            color="purple",
                            alpha=alpha,
                            linewidth=1,
                            zorder=1,
                        )

        # 1. Plot Base Station (Index 0)
        ax.scatter(
            all_locations[0, 0],
            all_locations[0, 1],
            c="blue",
            s=400,
            zorder=4,
            edgecolors="darkblue",
            linewidth=3,
            marker="s",
            label="USV Base Station",
            alpha=0.9,
        )
        ax.annotate(
            "BASE",
            (all_locations[0, 0], all_locations[0, 1]),
            fontsize=10,
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )

        # 2. Plot Breeding Sites (Indices 1+)
        ax.scatter(
            all_locations[1:, 0],
            all_locations[1:, 1],
            c="darkred",
            s=300,
            zorder=3,
            edgecolors="red",
            linewidth=3,
            marker="X",
            alpha=0.8,
            label="Breeding Sites",
        )

        for i, (x, y) in enumerate(all_locations[1:]):
            # Site label (i+1 because 0 is base)
            ax.annotate(
                f"Site {i}",
                (x, y),
                fontsize=9,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
            # Danger zone circle
            circle = plt.Circle((x, y), 3, color="red", alpha=0.1, zorder=1)
            ax.add_patch(circle)

        # 3. Plot Best Tour (Global Best)
        if aco.best_path is not None:
            tour_coords = all_locations[aco.best_path]
            tour_coords = np.vstack([tour_coords, tour_coords[0]])
            ax.plot(
                tour_coords[:, 0],
                tour_coords[:, 1],
                "b-",
                linewidth=3,
                alpha=0.4,
                label="Global Best",
            )

        # 4. Plot Iteration Best (Dynamic)
        if iter_best_path is not None:
            tour_coords = all_locations[iter_best_path]
            tour_coords = np.vstack([tour_coords, tour_coords[0]])
            ax.plot(
                tour_coords[:, 0],
                tour_coords[:, 1],
                "c--",
                linewidth=2,
                alpha=0.9,
                label="Iteration Best",
            )

            # Plot arrows for iteration best
            for i in range(len(iter_best_path)):
                start = all_locations[iter_best_path[i]]
                end = all_locations[iter_best_path[(i + 1) % len(iter_best_path)]]
                dx = end[0] - start[0]
                dy = end[1] - start[1]
                ax.arrow(
                    start[0],
                    start[1],
                    dx * 0.8,
                    dy * 0.8,
                    head_width=2,
                    head_length=2,
                    fc="cyan",
                    ec="cyan",
                    alpha=0.6,
                    zorder=2,
                )

        # 4. Setup Grid and Labels (Matching the fixed style)
        ax.set_xlabel("Longitude (km)", fontsize=12)
        ax.set_ylabel("Latitude (km)", fontsize=12)

        current_cost = aco.best_cost if aco.best_cost != float("inf") else 0
        ax.set_title(
            f"ACO Multi-Site Elimination Mission\nIteration: {frame+1}/{n_iterations} | Best Distance: {current_cost:.2f} km",
            fontsize=14,
            fontweight="bold",
        )

        ax.legend(loc="upper right", fontsize=11)

        # Grid Alignment (The Fix)
        # Set ticks every 20 km for labels
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks(np.arange(0, 101, 20))

        # Set minor ticks at 2.5 offsets for grid lines (framing the 5-unit cells)
        ax.set_xticks(np.arange(-2.5, 102.5, 5), minor=True)
        ax.set_yticks(np.arange(-2.5, 102.5, 5), minor=True)

        # Grid on minor ticks only
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
        ax.grid(visible=False, which="major")

        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_aspect("equal")

        print(
            f"Rendered frame {frame+1}/{n_iterations} | Best Cost: {current_cost:.2f}"
        )
        return []

    # Create Animation
    # Frames = number of iterations
    ani = animation.FuncAnimation(
        fig, update, frames=n_iterations, init_func=init, blit=False
    )

    # Save
    output_file = "tsp_optimization.mp4"
    print(f"Saving video to {output_file}...")

    try:
        # Try saving as mp4 (requires ffmpeg)
        ani.save(output_file, writer="ffmpeg", fps=10, dpi=100)
        print("Video saved successfully!")
    except Exception as e:
        print(f"Could not save as mp4: {e}")
        print("Trying to save as gif...")
        try:
            ani.save("tsp_optimization.gif", writer="pillow", fps=10, dpi=100)
            print("Gif saved successfully!")
        except Exception as e2:
            print(f"Could not save gif either: {e2}")


if __name__ == "__main__":
    create_tsp_video()
