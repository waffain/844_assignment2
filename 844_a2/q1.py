"""
RRT Path Planning Implementation - Complete Script
Implements Rapidly-exploring Random Tree (RRT) algorithm for path planning
in a continuously valued 2D world with obstacles.

Usage: python rrt_complete.py
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import List, Tuple, Optional
import time
import json


class Node:
    """A node in the RRT tree."""

    def __init__(self, x: float, y: float, parent=None):
        self.x = x
        self.y = y
        self.parent = parent
        self.children = []

    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other) -> float:
        """Euclidean distance to another node or point."""
        if isinstance(other, Node):
            return np.sqrt((self.x - other.x) ** 2 + (self.y - other.y) ** 2)
        else:
            return np.sqrt((self.x - other[0]) ** 2 + (self.y - other[1]) ** 2)


class World:
    """The world with a rectangular obstacle in the center."""

    def __init__(self, gap_width: float):
        self.width = 100
        self.height = 100
        self.gap_width = gap_width

        # Obstacle dimensions (centered horizontally in the world)
        # gap_width (ℓ) is the distance from top/bottom of obstacle to world boundary
        # So obstacle_height = 100 - 2*gap_width
        self.obstacle_width = 10
        self.obstacle_height = self.height - 2 * gap_width
        self.obstacle_x = (self.width - self.obstacle_width) / 2  # 45
        self.obstacle_y = gap_width  # Bottom gap is ℓ

        # Start and goal positions
        self.start = (25.0, 50.0)
        self.goal = (75.0, 50.0)
        self.goal_radius = 2.5  # Goal region radius

    def is_collision_free(self, point: Tuple[float, float]) -> bool:
        """Check if a point is collision-free (not in obstacle and within bounds)."""
        x, y = point

        # Check if within world bounds
        if x < 0 or x > self.width or y < 0 or y > self.height:
            return False

        # Check if in obstacle
        if (self.obstacle_x <= x <= self.obstacle_x + self.obstacle_width and
                self.obstacle_y <= y <= self.obstacle_y + self.obstacle_height):
            return False

        return True

    def is_edge_collision_free(self, p1: Tuple[float, float], p2: Tuple[float, float],
                               num_checks: int = 20) -> bool:
        """Check if an edge between two points is collision-free."""
        for i in range(num_checks + 1):
            t = i / num_checks
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            if not self.is_collision_free((x, y)):
                return False
        return True

    def is_goal_reached(self, point: Tuple[float, float]) -> bool:
        """Check if a point is within the goal region."""
        dist = np.sqrt((point[0] - self.goal[0]) ** 2 + (point[1] - self.goal[1]) ** 2)
        return dist <= self.goal_radius

    def plot(self, ax=None, show_details=True):
        """Plot the world with obstacle, start, and goal."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))

        # Draw world boundary
        ax.add_patch(Rectangle((0, 0), self.width, self.height,
                               fill=False, edgecolor='black', linewidth=2))

        # Draw obstacle
        ax.add_patch(Rectangle((self.obstacle_x, self.obstacle_y),
                               self.obstacle_width, self.obstacle_height,
                               facecolor='gray', edgecolor='black'))

        if show_details:
            # Draw start and goal
            ax.plot(self.start[0], self.start[1], 'go', markersize=10, label='Start')
            ax.plot(self.goal[0], self.goal[1], 'r*', markersize=15, label='Goal')

            # Draw goal region
            circle = plt.Circle(self.goal, self.goal_radius, color='red',
                                fill=False, linestyle='--', alpha=0.5)
            ax.add_patch(circle)

        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        return ax


class RRT:
    """RRT (Rapidly-exploring Random Tree) planner."""

    def __init__(self, world: World, eta: float = 2.5, goal_sample_prob: float = 0.01):
        self.world = world
        self.eta = eta  # Maximum edge length
        self.goal_sample_prob = goal_sample_prob

        # Initialize tree with start node
        self.start_node = Node(world.start[0], world.start[1])
        self.nodes = [self.start_node]
        self.goal_node = None

        # Statistics
        self.iterations = 0
        self.num_vertices = 1

    def sample_random_point(self) -> Tuple[float, float]:
        """Sample a random point in the configuration space."""
        # With goal_sample_prob probability, sample the goal
        if np.random.random() < self.goal_sample_prob:
            return self.world.goal
        else:
            # Sample uniformly in the world
            x = np.random.uniform(0, self.world.width)
            y = np.random.uniform(0, self.world.height)
            return (x, y)

    def find_nearest_node(self, point: Tuple[float, float]) -> Node:
        """Find the nearest node in the tree to the given point."""
        min_dist = float('inf')
        nearest = None
        for node in self.nodes:
            dist = node.distance_to(point)
            if dist < min_dist:
                min_dist = dist
                nearest = node
        return nearest

    def steer(self, from_node: Node, to_point: Tuple[float, float]) -> Tuple[float, float]:
        """Steer from from_node toward to_point, limited by eta."""
        dist = from_node.distance_to(to_point)
        if dist <= self.eta:
            return to_point
        else:
            # Move eta distance toward to_point
            theta = np.arctan2(to_point[1] - from_node.y, to_point[0] - from_node.x)
            new_x = from_node.x + self.eta * np.cos(theta)
            new_y = from_node.y + self.eta * np.sin(theta)
            return (new_x, new_y)

    def extend_tree(self, random_point: Tuple[float, float]) -> Optional[Node]:
        """Attempt to extend the tree toward the random point."""
        # Find nearest node
        nearest_node = self.find_nearest_node(random_point)

        # Steer toward random point
        new_point = self.steer(nearest_node, random_point)

        # Check if edge is collision-free
        if self.world.is_edge_collision_free(nearest_node.position(), new_point):
            # Create new node
            new_node = Node(new_point[0], new_point[1], parent=nearest_node)
            nearest_node.children.append(new_node)
            self.nodes.append(new_node)
            self.num_vertices += 1
            return new_node

        return None

    def plan(self, max_iterations: int = 10000) -> Tuple[bool, int, int, float]:
        """
        Run RRT until goal is reached or max iterations.

        Returns:
            success: Whether a path to goal was found
            iterations: Number of iterations
            num_vertices: Number of vertices in tree
            path_length: Length of found path (or 0 if not found)
        """
        for i in range(max_iterations):
            self.iterations += 1

            # Sample random point
            random_point = self.sample_random_point()

            # Extend tree
            new_node = self.extend_tree(random_point)

            # Check if we reached the goal
            if new_node is not None and self.world.is_goal_reached(new_node.position()):
                self.goal_node = new_node
                path_length = self.calculate_path_length()
                return True, self.iterations, self.num_vertices, path_length

        # Failed to find path
        return False, self.iterations, self.num_vertices, 0.0

    def calculate_path_length(self) -> float:
        """Calculate the length of the path from start to goal."""
        if self.goal_node is None:
            return 0.0

        length = 0.0
        node = self.goal_node
        while node.parent is not None:
            length += node.distance_to(node.parent)
            node = node.parent

        return length

    def get_path(self) -> List[Tuple[float, float]]:
        """Get the path from start to goal as a list of points."""
        if self.goal_node is None:
            return []

        path = []
        node = self.goal_node
        while node is not None:
            path.append(node.position())
            node = node.parent

        return path[::-1]  # Reverse to get start to goal

    def plot_tree(self, ax=None, show_path=True):
        """Plot the RRT tree."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            self.world.plot(ax, show_details=True)

        # Plot all edges in the tree
        for node in self.nodes:
            if node.parent is not None:
                ax.plot([node.parent.x, node.x], [node.parent.y, node.y],
                        'b-', linewidth=0.5, alpha=0.3)

        # Plot all vertices
        for node in self.nodes:
            ax.plot(node.x, node.y, 'b.', markersize=2)

        # Plot path if found
        if show_path and self.goal_node is not None:
            path = self.get_path()
            path_x = [p[0] for p in path]
            path_y = [p[1] for p in path]
            ax.plot(path_x, path_y, 'r-', linewidth=2, label='Solution Path')

        ax.legend()
        return ax


def run_experiment(gap_width: float, num_trials: int = 100,
                   eta: float = 2.5, goal_sample_prob: float = 0.01,
                   max_iterations: int = 10000, seed_offset: int = 0):
    """
    Run multiple RRT trials on a world with the given gap width.

    Returns:
        results: Dictionary containing statistics and data from all trials
    """
    results = {
        'gap_width': gap_width,
        'num_trials': num_trials,
        'success_count': 0,
        'iterations': [],
        'vertices': [],
        'path_lengths': [],
        'seeds': []
    }

    world = World(gap_width)

    for trial in range(num_trials):
        # Set unique seed for each trial
        seed = int(time.time() * 1000000) % (2 ** 31) + trial + seed_offset
        np.random.seed(seed)
        results['seeds'].append(seed)

        # Run RRT
        rrt = RRT(world, eta=eta, goal_sample_prob=goal_sample_prob)
        success, iterations, vertices, path_length = rrt.plan(max_iterations=max_iterations)

        if success:
            results['success_count'] += 1
            results['iterations'].append(iterations)
            results['vertices'].append(vertices)
            results['path_lengths'].append(path_length)

            # Save the first successful RRT for visualization
            if results['success_count'] == 1:
                results['example_rrt'] = rrt

        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial + 1}/{num_trials} completed "
                  f"(Success rate: {results['success_count'] / (trial + 1) * 100:.1f}%)")

    # Calculate statistics
    if results['success_count'] > 0:
        results['median_iterations'] = np.median(results['iterations'])
        results['median_vertices'] = np.median(results['vertices'])
        results['median_path_length'] = np.median(results['path_lengths'])
        results['mean_iterations'] = np.mean(results['iterations'])
        results['mean_vertices'] = np.mean(results['vertices'])
        results['mean_path_length'] = np.mean(results['path_lengths'])

    return results


def plot_example_tree(results, filename, title):
    """Plot an example search tree."""
    fig, ax = plt.subplots(figsize=(10, 10))

    # Get the example RRT
    rrt = results['example_rrt']
    world = rrt.world

    # Plot world
    world.plot(ax, show_details=True)

    # Plot tree
    rrt.plot_tree(ax, show_path=True)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)

    # Add statistics text box
    stats_text = f"Iterations: {results['iterations'][0]}\n"
    stats_text += f"Vertices: {results['vertices'][0]}\n"
    stats_text += f"Path Length: {results['path_lengths'][0]:.2f}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def plot_histograms(results_25, results_4):
    """Plot histograms comparing iterations and vertices for both worlds."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Determine common x-axis limits
    all_iterations = results_25['iterations'] + results_4['iterations']
    all_vertices = results_25['vertices'] + results_4['vertices']

    iter_max = max(all_iterations)
    vert_max = max(all_vertices)

    # Use same number of bins for both
    iter_bins = np.linspace(0, iter_max, 30)
    vert_bins = np.linspace(0, vert_max, 30)

    # Iterations for ℓ=25
    axes[0, 0].hist(results_25['iterations'], bins=iter_bins,
                    color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Iterations (ℓ = 25)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Iterations', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].axvline(results_25['median_iterations'], color='red',
                       linestyle='--', linewidth=2, label=f"Median: {results_25['median_iterations']:.0f}")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Iterations for ℓ=4
    axes[0, 1].hist(results_4['iterations'], bins=iter_bins,
                    color='coral', alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('Iterations (ℓ = 4)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Iterations', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].axvline(results_4['median_iterations'], color='red',
                       linestyle='--', linewidth=2, label=f"Median: {results_4['median_iterations']:.0f}")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Vertices for ℓ=25
    axes[1, 0].hist(results_25['vertices'], bins=vert_bins,
                    color='steelblue', alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Vertices (ℓ = 25)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Number of Vertices', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    axes[1, 0].axvline(results_25['median_vertices'], color='red',
                       linestyle='--', linewidth=2, label=f"Median: {results_25['median_vertices']:.0f}")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Vertices for ℓ=4
    axes[1, 1].hist(results_4['vertices'], bins=vert_bins,
                    color='coral', alpha=0.7, edgecolor='black')
    axes[1, 1].set_title('Vertices (ℓ = 4)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Vertices', fontsize=11)
    axes[1, 1].set_ylabel('Frequency', fontsize=11)
    axes[1, 1].axvline(results_4['median_vertices'], color='red',
                       linestyle='--', linewidth=2, label=f"Median: {results_4['median_vertices']:.0f}")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('histograms.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: histograms.png")


def create_results_table(results_25, results_4):
    """Create a formatted results table."""
    table_text = """
Table 1: Results for RRT on Two Different Gap Widths
================================================================

Experiment       | ℓ = 25                    | ℓ = 4
-----------------------------------------------------------------
Trials           | {trials_25:<25} | {trials_4}
Success Rate     | {success_25:<25} | {success_4}
Median Iterations| {iter_25:<25} | {iter_4}
Median Vertices  | {vert_25:<25} | {vert_4}
Median Path Len  | {path_25:<25} | {path_4}
Mean Iterations  | {m_iter_25:<25} | {m_iter_4}
Mean Vertices    | {m_vert_25:<25} | {m_vert_4}
Mean Path Length | {m_path_25:<25} | {m_path_4}
================================================================
""".format(
        trials_25=results_25['num_trials'],
        trials_4=results_4['num_trials'],
        success_25=f"{results_25['success_count']}/{results_25['num_trials']} ({results_25['success_count'] / results_25['num_trials'] * 100:.1f}%)",
        success_4=f"{results_4['success_count']}/{results_4['num_trials']} ({results_4['success_count'] / results_4['num_trials'] * 100:.1f}%)",
        iter_25=f"{results_25['median_iterations']:.1f}",
        iter_4=f"{results_4['median_iterations']:.1f}",
        vert_25=f"{results_25['median_vertices']:.1f}",
        vert_4=f"{results_4['median_vertices']:.1f}",
        path_25=f"{results_25['median_path_length']:.2f}",
        path_4=f"{results_4['median_path_length']:.2f}",
        m_iter_25=f"{results_25['mean_iterations']:.1f}",
        m_iter_4=f"{results_4['mean_iterations']:.1f}",
        m_vert_25=f"{results_25['mean_vertices']:.1f}",
        m_vert_4=f"{results_4['mean_vertices']:.1f}",
        m_path_25=f"{results_25['mean_path_length']:.2f}",
        m_path_4=f"{results_4['mean_path_length']:.2f}"
    )

    return table_text


def analyze_performance(results_25, results_4):
    """Analyze and discuss the relative performance."""

    # Calculate vertex-to-iteration ratio
    ratio_25 = results_25['median_vertices'] / results_25['median_iterations']
    ratio_4 = results_4['median_vertices'] / results_4['median_iterations']

    analysis = f"""
PERFORMANCE ANALYSIS
====================

1. VERTEX-TO-ITERATION RATIO
-----------------------------
The vertex-to-iteration ratio indicates how efficiently the tree grows. 
A ratio close to 1.0 means almost every iteration adds a new vertex.

ℓ = 25 (Wide Gap):  {ratio_25:.4f} ({ratio_25 * 100:.2f}%)
ℓ = 4 (Narrow Gap): {ratio_4:.4f} ({ratio_4 * 100:.2f}%)

Interpretation:
- For ℓ = 25, the ratio is {ratio_25:.4f}, meaning approximately {ratio_25 * 100:.1f}% of 
  iteration attempts successfully add a vertex to the tree.
- For ℓ = 4, the ratio drops to {ratio_4:.4f} ({ratio_4 * 100:.1f}%), indicating that 
  fewer attempts succeed due to the narrow passage.
- The narrow gap causes more collision rejections, reducing tree growth efficiency.

2. DISTRIBUTION ANALYSIS
------------------------

Position (Central Tendency):
- Median iterations for ℓ = 25: {results_25['median_iterations']:.0f}
- Median iterations for ℓ = 4:  {results_4['median_iterations']:.0f}
- Ratio (ℓ=4 / ℓ=25): {results_4['median_iterations'] / results_25['median_iterations']:.2f}x

The narrow gap requires approximately {results_4['median_iterations'] / results_25['median_iterations']:.1f} times more iterations 
to find a solution, demonstrating the increased difficulty of the problem.

Shape and Spread:
- ℓ = 25 histogram: The distribution shows a {'relatively narrow' if np.std(results_25['iterations']) < np.mean(results_25['iterations']) * 0.5 else 'wider'} spread with
  most solutions found within a predictable range. This indicates consistent 
  performance when the gap is wide.

- ℓ = 4 histogram: The distribution shows a {'much wider' if np.std(results_4['iterations']) > np.std(results_25['iterations']) * 1.5 else 'wider'} spread with 
  more variability. Some trials find the narrow passage quickly, while others
  take significantly longer, resulting in a {'right-skewed' if np.mean(results_4['iterations']) > results_4['median_iterations'] else 'more symmetric'} distribution.

3. VERTICES ANALYSIS
--------------------
- Median vertices for ℓ = 25: {results_25['median_vertices']:.0f}
- Median vertices for ℓ = 4:  {results_4['median_vertices']:.0f}

The number of vertices closely tracks iterations, confirming that the vertex-to-
iteration ratio is a key performance indicator. The narrow gap requires building
a larger tree to eventually find the passage.

4. SOLUTION PATH LENGTH
-----------------------
- Median path length for ℓ = 25: {results_25['median_path_length']:.2f}
- Median path length for ℓ = 4:  {results_4['median_path_length']:.2f}

The narrow gap configuration produces longer paths ({results_4['median_path_length'] / results_25['median_path_length']:.2f}x) due to the 
constrained geometry forcing more circuitous routes through the small gaps.

5. KEY INSIGHTS
---------------
• The narrow passage problem (ℓ = 4) is significantly harder for RRT, requiring
  {results_4['median_iterations'] / results_25['median_iterations']:.1f}x more iterations on average.

• The vertex-to-iteration ratio decreases from {ratio_25:.3f} to {ratio_4:.3f}, showing
  that many extension attempts fail due to collisions in the narrow gap.

• The wider spread in the ℓ = 4 distribution indicates higher variance in 
  performance - the random sampling nature of RRT means some runs get "lucky"
  and find the passage early, while others explore extensively before succeeding.

• This demonstrates a fundamental limitation of basic RRT: its performance
  degrades substantially in narrow passage scenarios. Advanced variants like
  RRT* or informed sampling strategies can help address this limitation.
"""

    return analysis


def main():
    """Main execution function."""
    print("\n" + "=" * 70)
    print("RRT PATH PLANNING - PROBABILISTICALLY COMPLETE SAMPLING-BASED PLANNING")
    print("=" * 70 + "\n")

    # Experiment parameters
    NUM_TRIALS = 100
    ETA = 2.5
    GOAL_SAMPLE_PROB = 0.01
    MAX_ITERATIONS = 10000

    print(f"Experiment Parameters:")
    print(f"  Number of trials: {NUM_TRIALS}")
    print(f"  Maximum edge length (η): {ETA}")
    print(f"  Goal sampling probability: {GOAL_SAMPLE_PROB * 100}%")
    print(f"  Maximum iterations per trial: {MAX_ITERATIONS}")
    print()

    # Run experiment 1: ℓ = 25
    print("\n" + "-" * 70)
    print("EXPERIMENT 1: ℓ = 25 (Wide Gap)")
    print("-" * 70)
    results_25 = run_experiment(gap_width=25, num_trials=NUM_TRIALS,
                                eta=ETA, goal_sample_prob=GOAL_SAMPLE_PROB,
                                max_iterations=MAX_ITERATIONS, seed_offset=0)

    print(f"\nResults for ℓ = 25:")
    print(f"  Success rate: {results_25['success_count']}/{NUM_TRIALS} "
          f"({results_25['success_count'] / NUM_TRIALS * 100:.1f}%)")
    if results_25['success_count'] > 0:
        print(f"  Median iterations: {results_25['median_iterations']:.1f}")
        print(f"  Median vertices: {results_25['median_vertices']:.1f}")
        print(f"  Median path length: {results_25['median_path_length']:.2f}")

    # Run experiment 2: ℓ = 4
    print("\n" + "-" * 70)
    print("EXPERIMENT 2: ℓ = 4 (Narrow Gap)")
    print("-" * 70)
    results_4 = run_experiment(gap_width=4, num_trials=NUM_TRIALS,
                               eta=ETA, goal_sample_prob=GOAL_SAMPLE_PROB,
                               max_iterations=MAX_ITERATIONS, seed_offset=10000)

    print(f"\nResults for ℓ = 4:")
    print(f"  Success rate: {results_4['success_count']}/{NUM_TRIALS} "
          f"({results_4['success_count'] / NUM_TRIALS * 100:.1f}%)")
    if results_4['success_count'] > 0:
        print(f"  Median iterations: {results_4['median_iterations']:.1f}")
        print(f"  Median vertices: {results_4['median_vertices']:.1f}")
        print(f"  Median path length: {results_4['median_path_length']:.2f}")

    # Generate visualizations
    print("\n" + "-" * 70)
    print("GENERATING VISUALIZATIONS")
    print("-" * 70)

    if results_25['success_count'] > 0:
        plot_example_tree(results_25, 'tree_gap_25.png',
                          'RRT Search Tree: ℓ = 25 (Wide Gap)')

    if results_4['success_count'] > 0:
        plot_example_tree(results_4, 'tree_gap_4.png',
                          'RRT Search Tree: ℓ = 4 (Narrow Gap)')

    if results_25['success_count'] > 0 and results_4['success_count'] > 0:
        plot_histograms(results_25, results_4)

    # Generate results table
    print("\n" + "-" * 70)
    print("RESULTS TABLE")
    print("-" * 70)
    table = create_results_table(results_25, results_4)
    print(table)

    with open('results_table.txt', 'w', encoding='utf-8') as f:
        f.write(table)
    print("Saved: results_table.txt")

    # Generate analysis
    print("\n" + "-" * 70)
    print("PERFORMANCE ANALYSIS")
    print("-" * 70)
    analysis = analyze_performance(results_25, results_4)
    print(analysis)

    with open('analysis.txt', 'w', encoding='utf-8') as f:
        f.write(analysis)
    print("\nSaved: analysis.txt")

    # Save raw data
    results_data = {
        'gap_25': {
            'iterations': results_25['iterations'],
            'vertices': results_25['vertices'],
            'path_lengths': results_25['path_lengths'],
            'median_iterations': float(results_25['median_iterations']),
            'median_vertices': float(results_25['median_vertices']),
            'median_path_length': float(results_25['median_path_length'])
        },
        'gap_4': {
            'iterations': results_4['iterations'],
            'vertices': results_4['vertices'],
            'path_lengths': results_4['path_lengths'],
            'median_iterations': float(results_4['median_iterations']),
            'median_vertices': float(results_4['median_vertices']),
            'median_path_length': float(results_4['median_path_length'])
        }
    }

    with open('results_data.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    print("Saved: results_data.json")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE!")
    print("=" * 70)
    print("\nAll results have been saved to the current directory.")
    print("Files generated:")
    print("  - tree_gap_25.png: Example RRT tree for ℓ = 25")
    print("  - tree_gap_4.png: Example RRT tree for ℓ = 4")
    print("  - histograms.png: Comparison histograms")
    print("  - results_table.txt: Statistical results table")
    print("  - analysis.txt: Detailed performance analysis")
    print("  - results_data.json: Raw experimental data")


if __name__ == "__main__":
    main()