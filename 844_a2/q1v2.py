"""
RRT (Rapidly-exploring Random Tree) Implementation
Motion Planning in a 2D Continuous World with Rectangular Obstacle
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import time
from collections import defaultdict
import json


class Node:
    """Represents a node in the RRT tree"""

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0

    def position(self):
        return np.array([self.x, self.y])


class World:
    """Represents the 2D world with obstacle"""

    def __init__(self, gap_width):
        """
        Initialize world with given gap width

        Args:
            gap_width: The gap ℓ on top and bottom of the obstacle
        """
        self.width = 100
        self.height = 100
        self.gap_width = gap_width

        # Start and goal positions
        self.start = np.array([25.0, 50.0])
        self.goal = np.array([75.0, 50.0])

        # Obstacle parameters (centered rectangle)
        self.obstacle_width = 10
        self.obstacle_x = (self.width - self.obstacle_width) / 2  # Center horizontally

        # Calculate obstacle height based on gap
        # Total vertical space = 100
        # Gap on top = gap_width, Gap on bottom = gap_width
        # So obstacle height = 100 - 2*gap_width
        self.obstacle_height = self.height - 2 * gap_width
        self.obstacle_y = gap_width  # Bottom of obstacle

    def is_in_bounds(self, point):
        """Check if point is within world boundaries"""
        x, y = point
        return 0 <= x <= self.width and 0 <= y <= self.height

    def is_in_collision(self, point):
        """Check if point collides with obstacle"""
        x, y = point

        # Check if point is inside the obstacle rectangle
        if (self.obstacle_x <= x <= self.obstacle_x + self.obstacle_width and
                self.obstacle_y <= y <= self.obstacle_y + self.obstacle_height):
            return True
        return False

    def is_path_collision_free(self, p1, p2, num_checks=20):
        """
        Check if line segment from p1 to p2 is collision-free

        Args:
            p1: Start point [x, y]
            p2: End point [x, y]
            num_checks: Number of points to check along the path
        """
        for i in range(num_checks + 1):
            t = i / num_checks
            point = p1 + t * (p2 - p1)
            if not self.is_in_bounds(point) or self.is_in_collision(point):
                return False
        return True

    def visualize(self, ax=None):
        """Visualize the world"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))

        # Draw world boundary
        ax.plot([0, self.width, self.width, 0, 0],
                [0, 0, self.height, self.height, 0],
                'k-', linewidth=2)

        # Draw obstacle
        obstacle = Rectangle((self.obstacle_x, self.obstacle_y),
                             self.obstacle_width, self.obstacle_height,
                             facecolor='gray', edgecolor='black', linewidth=1.5)
        ax.add_patch(obstacle)

        # Draw start and goal
        ax.plot(self.start[0], self.start[1], 'go', markersize=12,
                label='Start', markeredgecolor='black', markeredgewidth=1.5)
        ax.plot(self.goal[0], self.goal[1], 'r*', markersize=18,
                label='Goal', markeredgecolor='black', markeredgewidth=1.5)

        ax.set_xlim(-5, self.width + 5)
        ax.set_ylim(-5, self.height + 5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        return ax


class RRT:
    """RRT planner implementation"""

    def __init__(self, world, max_edge_length=2.5, goal_sample_prob=0.01,
                 goal_threshold=2.5, max_iterations=50000):
        """
        Initialize RRT planner

        Args:
            world: World object
            max_edge_length: Maximum edge length η
            goal_sample_prob: Probability of sampling the goal
            goal_threshold: Distance threshold to consider goal reached
            max_iterations: Maximum number of iterations
        """
        self.world = world
        self.max_edge_length = max_edge_length
        self.goal_sample_prob = goal_sample_prob
        self.goal_threshold = goal_threshold
        self.max_iterations = max_iterations

        # Tree starts with root at start position
        self.root = Node(world.start[0], world.start[1])
        self.nodes = [self.root]

        # Statistics
        self.iterations = 0
        self.solution_found = False
        self.goal_node = None

    def sample_random_point(self):
        """Sample a random point in the world"""
        # With goal_sample_prob, sample the goal
        if np.random.random() < self.goal_sample_prob:
            return self.world.goal.copy()

        # Otherwise, sample uniformly in the world
        x = np.random.uniform(0, self.world.width)
        y = np.random.uniform(0, self.world.height)
        return np.array([x, y])

    def nearest_node(self, point):
        """Find the nearest node in the tree to the given point"""
        min_dist = float('inf')
        nearest = None

        for node in self.nodes:
            dist = np.linalg.norm(node.position() - point)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def steer(self, from_node, to_point):
        """
        Steer from from_node towards to_point, respecting max_edge_length

        Returns:
            new_point: The steered point
        """
        from_point = from_node.position()
        direction = to_point - from_point
        distance = np.linalg.norm(direction)

        if distance <= self.max_edge_length:
            return to_point
        else:
            # Limit to max_edge_length
            return from_point + (direction / distance) * self.max_edge_length

    def is_goal_reached(self, node):
        """Check if node is close enough to goal"""
        dist = np.linalg.norm(node.position() - self.world.goal)
        return dist <= self.goal_threshold

    def plan(self):
        """
        Execute RRT planning

        Returns:
            success: True if path found
            path: List of points from start to goal (or None)
        """
        for i in range(self.max_iterations):
            self.iterations = i + 1

            # Sample random point
            random_point = self.sample_random_point()

            # Find nearest node
            nearest = self.nearest_node(random_point)

            # Steer towards random point
            new_point = self.steer(nearest, random_point)

            # Check if path is collision-free
            if self.world.is_path_collision_free(nearest.position(), new_point):
                # Create new node
                new_node = Node(new_point[0], new_point[1])
                new_node.parent = nearest
                new_node.cost = nearest.cost + np.linalg.norm(new_point - nearest.position())
                self.nodes.append(new_node)

                # Check if goal is reached
                if self.is_goal_reached(new_node):
                    self.solution_found = True
                    self.goal_node = new_node
                    return True, self.extract_path()

        return False, None

    def extract_path(self):
        """Extract path from start to goal"""
        if not self.solution_found:
            return None

        path = []
        current = self.goal_node

        while current is not None:
            path.append(current.position())
            current = current.parent

        path.reverse()
        return path

    def get_path_length(self):
        """Calculate the length of the solution path"""
        if not self.solution_found:
            return None

        return self.goal_node.cost

    def visualize_tree(self, ax=None, show_path=True):
        """Visualize the RRT tree"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            self.world.visualize(ax)

        # Draw all edges in the tree
        for node in self.nodes:
            if node.parent is not None:
                ax.plot([node.parent.x, node.x],
                        [node.parent.y, node.y],
                        'b-', alpha=0.3, linewidth=0.5)

        # Draw nodes
        for node in self.nodes:
            ax.plot(node.x, node.y, 'b.', markersize=2, alpha=0.5)

        # Draw solution path if found
        if show_path and self.solution_found:
            path = self.extract_path()
            path_array = np.array(path)
            ax.plot(path_array[:, 0], path_array[:, 1],
                    'r-', linewidth=3, label='Solution Path', alpha=0.8)

        ax.set_title(f'RRT Tree (Iterations: {self.iterations}, Vertices: {len(self.nodes)})')

        return ax


def run_single_trial(world, seed, max_edge_length=2.5, goal_sample_prob=0.01):
    """
    Run a single RRT trial

    Returns:
        results: Dictionary with trial results
    """
    np.random.seed(seed)

    rrt = RRT(world, max_edge_length=max_edge_length,
              goal_sample_prob=goal_sample_prob)

    success, path = rrt.plan()

    results = {
        'success': success,
        'iterations': rrt.iterations,
        'vertices': len(rrt.nodes),
        'path_length': rrt.get_path_length() if success else None,
        'rrt': rrt  # Store for visualization
    }

    return results


def run_experiments(gap_width, num_trials=100, max_edge_length=2.5,
                    goal_sample_prob=0.01, verbose=True):
    """
    Run multiple RRT trials on a world with given gap width

    Returns:
        all_results: List of result dictionaries
        statistics: Dictionary of statistical summaries
    """
    world = World(gap_width)
    all_results = []

    if verbose:
        print(f"\nRunning {num_trials} trials for gap width ℓ = {gap_width}...")

    start_time = time.time()

    for trial in range(num_trials):
        seed = (int(time.time() * 1000000) + trial) % (2 ** 32)
        results = run_single_trial(world, seed, max_edge_length, goal_sample_prob)
        all_results.append(results)

        if verbose and (trial + 1) % 20 == 0:
            print(f"  Completed {trial + 1}/{num_trials} trials...")

    elapsed_time = time.time() - start_time

    # Calculate statistics
    successful_trials = [r for r in all_results if r['success']]
    num_successful = len(successful_trials)

    if num_successful > 0:
        iterations = [r['iterations'] for r in successful_trials]
        vertices = [r['vertices'] for r in successful_trials]
        path_lengths = [r['path_length'] for r in successful_trials]

        statistics = {
            'gap_width': gap_width,
            'num_trials': num_trials,
            'num_successful': num_successful,
            'success_rate': num_successful / num_trials * 100,
            'median_iterations': np.median(iterations),
            'mean_iterations': np.mean(iterations),
            'std_iterations': np.std(iterations),
            'median_vertices': np.median(vertices),
            'mean_vertices': np.mean(vertices),
            'std_vertices': np.std(vertices),
            'median_path_length': np.median(path_lengths),
            'mean_path_length': np.mean(path_lengths),
            'std_path_length': np.std(path_lengths),
            'vertex_to_iteration_ratio': np.median(vertices) / np.median(iterations),
            'elapsed_time': elapsed_time
        }
    else:
        statistics = {
            'gap_width': gap_width,
            'num_trials': num_trials,
            'num_successful': 0,
            'success_rate': 0,
            'elapsed_time': elapsed_time
        }

    if verbose:
        print(f"  Completed in {elapsed_time:.2f} seconds")
        print(f"  Success rate: {statistics.get('success_rate', 0):.1f}%")
        if num_successful > 0:
            print(f"  Median iterations: {statistics['median_iterations']:.0f}")
            print(f"  Median vertices: {statistics['median_vertices']:.0f}")

    return all_results, statistics


def plot_example_tree(results, world, title):
    """Plot an example search tree"""
    # Find a successful trial with median-ish number of vertices
    successful = [r for r in results if r['success']]
    if not successful:
        print(f"No successful trials found for {title}")
        return None

    # Sort by vertices and pick median
    successful.sort(key=lambda x: x['vertices'])
    median_idx = len(successful) // 2
    example = successful[median_idx]

    fig, ax = plt.subplots(figsize=(10, 10))
    world.visualize(ax)
    example['rrt'].visualize_tree(ax, show_path=True)
    ax.set_title(title)

    return fig


def plot_histograms(results_dict, metric='iterations', bins=30):
    """
    Plot histograms comparing two experiments

    Args:
        results_dict: Dictionary with gap_width as key and results list as value
        metric: 'iterations' or 'vertices'
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    gap_widths = sorted(results_dict.keys())

    # Find common x-axis range
    all_values = []
    for gap_width in gap_widths:
        successful = [r for r in results_dict[gap_width] if r['success']]
        values = [r[metric] for r in successful]
        all_values.extend(values)

    if all_values:
        x_min = min(all_values)
        x_max = max(all_values)
        bins_range = (x_min, x_max)
    else:
        bins_range = None

    for idx, gap_width in enumerate(gap_widths):
        ax = axes[idx]
        successful = [r for r in results_dict[gap_width] if r['success']]

        if successful:
            values = [r[metric] for r in successful]
            ax.hist(values, bins=bins, range=bins_range, alpha=0.7,
                    color='skyblue', edgecolor='black')
            ax.set_xlabel(f'Number of {metric.capitalize()}')
            ax.set_ylabel('Frequency')
            ax.set_title(f'ℓ = {gap_width}')
            ax.grid(True, alpha=0.3)

            # Add statistics text
            median_val = np.median(values)
            mean_val = np.mean(values)
            ax.axvline(median_val, color='red', linestyle='--', linewidth=2,
                       label=f'Median: {median_val:.0f}')
            ax.axvline(mean_val, color='orange', linestyle='--', linewidth=2,
                       label=f'Mean: {mean_val:.0f}')
            ax.legend()

    fig.suptitle(f'Distribution of {metric.capitalize()} to Find Solution',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig


def create_statistics_table(statistics_list):
    """Create and print a formatted statistics table"""
    print("\n" + "=" * 100)
    print("Table 1: Results for RRT on Different Gap Widths")
    print("=" * 100)
    print(f"{'Experiment':<15} {'Trials':<10} {'Median Iterations':<20} "
          f"{'Median Vertices':<18} {'Median Solution Length':<25}")
    print("-" * 100)

    for stats in statistics_list:
        gap = stats['gap_width']
        trials = stats['num_trials']

        if stats['num_successful'] > 0:
            med_iter = f"{stats['median_iterations']:.1f}"
            med_vert = f"{stats['median_vertices']:.1f}"
            med_length = f"{stats['median_path_length']:.2f}"
        else:
            med_iter = "N/A"
            med_vert = "N/A"
            med_length = "N/A"

        print(f"ℓ = {gap:<11} {trials:<10} {med_iter:<20} {med_vert:<18} {med_length:<25}")

    print("=" * 100)

    # Additional statistics
    print("\nAdditional Statistics:")
    print("-" * 100)
    for stats in statistics_list:
        print(f"\nℓ = {stats['gap_width']}:")
        print(f"  Success rate: {stats.get('success_rate', 0):.1f}%")
        if stats['num_successful'] > 0:
            print(f"  Mean iterations: {stats['mean_iterations']:.1f} ± {stats['std_iterations']:.1f}")
            print(f"  Mean vertices: {stats['mean_vertices']:.1f} ± {stats['std_vertices']:.1f}")
            print(f"  Mean path length: {stats['mean_path_length']:.2f} ± {stats['std_path_length']:.2f}")
            print(f"  Vertex-to-iteration ratio: {stats['vertex_to_iteration_ratio']:.4f}")
        print(f"  Computation time: {stats['elapsed_time']:.2f} seconds")
    print("=" * 100)


def main():
    """Main execution function"""
    print("=" * 100)
    print("RRT (Rapidly-exploring Random Tree) Motion Planning Implementation")
    print("=" * 100)

    # Parameters
    gap_widths = [25, 4]  # Two experiments as specified
    num_trials = 100
    max_edge_length = 2.5
    goal_sample_prob = 0.01

    # Store all results
    all_results = {}
    all_statistics = []

    # Run experiments for each gap width
    for gap_width in gap_widths:
        results, statistics = run_experiments(
            gap_width,
            num_trials=num_trials,
            max_edge_length=max_edge_length,
            goal_sample_prob=goal_sample_prob
        )
        all_results[gap_width] = results
        all_statistics.append(statistics)

    # Create visualizations directory
    import os
    os.makedirs('/mnt/user-data/outputs/rrt_results', exist_ok=True)

    # 1. Plot example search trees
    print("\nGenerating example search tree visualizations...")
    for gap_width in gap_widths:
        world = World(gap_width)
        fig = plot_example_tree(
            all_results[gap_width],
            world,
            f'Example RRT Search Tree (ℓ = {gap_width})'
        )
        if fig:
            fig.savefig(f'/mnt/user-data/outputs/rrt_results/tree_gap_{gap_width}.png',
                        dpi=300, bbox_inches='tight')
            plt.close(fig)

    # 2. Plot histograms for iterations
    print("Generating histograms for iterations...")
    fig = plot_histograms(all_results, metric='iterations', bins=30)
    fig.savefig('/mnt/user-data/outputs/rrt_results/histogram_iterations.png',
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 3. Plot histograms for vertices
    print("Generating histograms for vertices...")
    fig = plot_histograms(all_results, metric='vertices', bins=30)
    fig.savefig('/mnt/user-data/outputs/rrt_results/histogram_vertices.png',
                dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 4. Create statistics table
    create_statistics_table(all_statistics)

    # 5. Save detailed results to JSON
    print("\nSaving detailed results to JSON...")
    json_results = {
        'parameters': {
            'max_edge_length': max_edge_length,
            'goal_sample_prob': goal_sample_prob,
            'num_trials': num_trials
        },
        'statistics': all_statistics
    }

    with open('/mnt/user-data/outputs/rrt_results/results.json', 'w') as f:
        json.dump(json_results, f, indent=2)

    # 6. Generate discussion
    print("\n" + "=" * 100)
    print("DISCUSSION OF RESULTS")
    print("=" * 100)

    if len(all_statistics) >= 2:
        stats_25 = all_statistics[0]
        stats_4 = all_statistics[1]

        print("\n1. VERTEX-TO-ITERATION RATIO:")
        print(f"   ℓ = 25: {stats_25['vertex_to_iteration_ratio']:.4f}")
        print(f"   ℓ = 4:  {stats_4['vertex_to_iteration_ratio']:.4f}")
        print("\n   Analysis: The vertex-to-iteration ratio indicates how efficiently the tree grows.")
        print("   A lower ratio means more iterations are wasted on collision-checking failed attempts.")

        print("\n2. DISTRIBUTION ANALYSIS:")

        if stats_25['num_successful'] > 0:
            print(f"\n   ℓ = 25 (Easy scenario - large gap):")
            print(f"     - Success rate: {stats_25['success_rate']:.1f}%")
            print(f"     - Median iterations: {stats_25['median_iterations']:.0f}")
            print(f"     - Median vertices: {stats_25['median_vertices']:.0f}")
            print(f"     - Median path length: {stats_25['median_path_length']:.2f}")
            print(f"     - Distribution shape: The large gap allows easy passage, resulting in")
            print(f"       relatively low variance and quick solutions.")

        if stats_4['num_successful'] > 0:
            print(f"\n   ℓ = 4 (Hard scenario - narrow gap):")
            print(f"     - Success rate: {stats_4['success_rate']:.1f}%")
            print(f"     - Median iterations: {stats_4['median_iterations']:.0f}")
            print(f"     - Median vertices: {stats_4['median_vertices']:.0f}")
            print(f"     - Median path length: {stats_4['median_path_length']:.2f}")
            print(f"     - Distribution shape: The narrow gap creates a 'narrow passage' problem,")
            print(f"       resulting in higher variance and longer search times.")

        print("\n3. RELATIVE PERFORMANCE:")
        if stats_25['num_successful'] > 0 and stats_4['num_successful'] > 0:
            iter_ratio = stats_4['median_iterations'] / stats_25['median_iterations']
            vert_ratio = stats_4['median_vertices'] / stats_25['median_vertices']

            print(f"     - Iterations increased by factor of {iter_ratio:.2f}x")
            print(f"     - Vertices increased by factor of {vert_ratio:.2f}x")
            print(f"\n     The narrow passage problem (ℓ = 4) is significantly harder for RRT")
            print(f"     because random sampling rarely finds the narrow gap. This is a known")
            print(f"     limitation of basic RRT in environments with narrow passages.")

    print("\n" + "=" * 100)
    print("All results saved to: /mnt/user-data/outputs/rrt_results/")
    print("=" * 100)


if __name__ == "__main__":
    main()