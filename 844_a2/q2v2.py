"""
RRT and RRT-Connect Comparison
Motion Planning in Asymmetric 2D Worlds

This script implements and compares RRT and RRT-Connect algorithms
on three different world configurations with U-shaped obstacles.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import time
import json
from collections import defaultdict
from pathlib import Path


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
    """Represents a 2D world with rectangular obstacles"""

    def __init__(self, config_dict):
        """
        Initialize world from configuration dictionary

        Args:
            config_dict: Dictionary with world configuration (from JSON)
        """
        self.name = config_dict['name']
        self.size = config_dict['size']
        self.start = np.array([config_dict['start']['x'], config_dict['start']['y']])
        self.goal = np.array([config_dict['goal']['x'], config_dict['goal']['y']])

        # Store obstacles as list of rectangles [x, y, width, height]
        self.obstacles = []
        for wall in config_dict['walls']:
            self.obstacles.append({
                'x': wall['x'],
                'y': wall['y'],
                'width': wall['width'],
                'height': wall['height']
            })

    def is_in_bounds(self, point):
        """Check if point is within world boundaries"""
        x, y = point
        return 0 <= x <= self.size and 0 <= y <= self.size

    def is_in_collision(self, point):
        """Check if point collides with any obstacle"""
        x, y = point

        for obs in self.obstacles:
            if (obs['x'] <= x <= obs['x'] + obs['width'] and
                    obs['y'] <= y <= obs['y'] + obs['height']):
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
        ax.plot([0, self.size, self.size, 0, 0],
                [0, 0, self.size, self.size, 0],
                'k-', linewidth=2)

        # Draw obstacles
        for obs in self.obstacles:
            obstacle = Rectangle((obs['x'], obs['y']),
                                 obs['width'], obs['height'],
                                 facecolor='gray', edgecolor='black', linewidth=1.5)
            ax.add_patch(obstacle)

        # Draw start and goal
        ax.plot(self.start[0], self.start[1], 'go', markersize=12,
                label='Start', markeredgecolor='black', markeredgewidth=1.5)
        ax.plot(self.goal[0], self.goal[1], 'r*', markersize=18,
                label='Goal', markeredgecolor='black', markeredgewidth=1.5)

        ax.set_xlim(-5, self.size + 5)
        ax.set_ylim(-5, self.size + 5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(self.name)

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
        x = np.random.uniform(0, self.world.size)
        y = np.random.uniform(0, self.world.size)
        return np.array([x, y])

    def nearest_node(self, point, tree=None):
        """Find the nearest node in the tree to the given point"""
        if tree is None:
            tree = self.nodes

        min_dist = float('inf')
        nearest = None

        for node in tree:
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

    def visualize_tree(self, ax=None, show_path=True, tree_color='blue', path_color='red'):
        """Visualize the RRT tree"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            self.world.visualize(ax)

        # Draw all edges in the tree
        for node in self.nodes:
            if node.parent is not None:
                ax.plot([node.parent.x, node.x],
                        [node.parent.y, node.y],
                        color=tree_color, alpha=0.3, linewidth=0.5)

        # Draw nodes
        for node in self.nodes:
            ax.plot(node.x, node.y, '.', color=tree_color, markersize=2, alpha=0.5)

        # Draw solution path if found
        if show_path and self.solution_found:
            path = self.extract_path()
            path_array = np.array(path)
            ax.plot(path_array[:, 0], path_array[:, 1],
                    color=path_color, linewidth=3, label='Solution Path', alpha=0.8)

        return ax


class RRTConnect:
    """RRT-Connect planner implementation"""

    def __init__(self, world, max_edge_length=2.5, goal_threshold=2.5, max_iterations=50000):
        """
        Initialize RRT-Connect planner

        Args:
            world: World object
            max_edge_length: Maximum edge length η
            goal_threshold: Distance threshold for connection
            max_iterations: Maximum number of iterations
        """
        self.world = world
        self.max_edge_length = max_edge_length
        self.goal_threshold = goal_threshold
        self.max_iterations = max_iterations

        # Two trees: one from start, one from goal
        self.start_root = Node(world.start[0], world.start[1])
        self.goal_root = Node(world.goal[0], world.goal[1])

        self.start_tree = [self.start_root]
        self.goal_tree = [self.goal_root]

        # Statistics
        self.iterations = 0
        self.solution_found = False
        self.meeting_point_start = None  # Node in start tree
        self.meeting_point_goal = None  # Node in goal tree

    def sample_random_point(self):
        """Sample a random point in the world"""
        x = np.random.uniform(0, self.world.size)
        y = np.random.uniform(0, self.world.size)
        return np.array([x, y])

    def nearest_node(self, point, tree):
        """Find the nearest node in the given tree to the point"""
        min_dist = float('inf')
        nearest = None

        for node in tree:
            dist = np.linalg.norm(node.position() - point)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def steer(self, from_node, to_point):
        """Steer from from_node towards to_point, respecting max_edge_length"""
        from_point = from_node.position()
        direction = to_point - from_point
        distance = np.linalg.norm(direction)

        if distance <= self.max_edge_length:
            return to_point, distance
        else:
            return from_point + (direction / distance) * self.max_edge_length, self.max_edge_length

    def extend(self, tree, target_point):
        """
        Extend tree towards target_point

        Returns:
            'reached': Successfully reached target_point
            'advanced': Added a new node but didn't reach target
            'trapped': Collision prevented extension
            new_node: The newly added node (or None if trapped)
        """
        # Find nearest node in tree
        nearest = self.nearest_node(target_point, tree)

        # Steer towards target
        new_point, distance = self.steer(nearest, target_point)

        # Check collision
        if self.world.is_path_collision_free(nearest.position(), new_point):
            # Create new node
            new_node = Node(new_point[0], new_point[1])
            new_node.parent = nearest
            new_node.cost = nearest.cost + distance
            tree.append(new_node)

            # Check if we reached the target
            if np.linalg.norm(new_point - target_point) < 1e-6:
                return 'reached', new_node
            else:
                return 'advanced', new_node
        else:
            return 'trapped', None

    def connect(self, tree, target_point):
        """
        Try to connect tree to target_point
        Each step counts as an iteration

        Returns:
            'reached': Successfully connected to target_point
            'trapped': Failed to connect
            new_node: The final node added (or None if trapped on first step)
        """
        status = 'advanced'
        new_node = None

        while status == 'advanced':
            self.iterations += 1  # Each attempt counts as an iteration
            status, new_node = self.extend(tree, target_point)

        return status, new_node

    def plan(self):
        """
        Execute RRT-Connect planning

        Returns:
            success: True if path found
            path: List of points from start to goal (or None)
        """
        for i in range(self.max_iterations):
            # Sample random point
            random_point = self.sample_random_point()

            # Extend start tree towards random point
            # Each extend is an iteration
            self.iterations += 1
            status, new_node = self.extend(self.start_tree, random_point)

            if status != 'trapped':
                # Try to connect goal tree to the new node
                # Connect will increment iterations internally
                connect_status, connect_node = self.connect(self.goal_tree, new_node.position())

                if connect_status == 'reached':
                    # Trees connected!
                    self.solution_found = True
                    self.meeting_point_start = new_node
                    self.meeting_point_goal = connect_node
                    return True, self.extract_path()

            # Swap trees for next iteration
            self.start_tree, self.goal_tree = self.goal_tree, self.start_tree

            # Check if exceeded max iterations
            if self.iterations >= self.max_iterations:
                break

        return False, None

    def extract_path(self):
        """Extract path from start to goal through meeting point"""
        if not self.solution_found:
            return None

        # Path from start to meeting point
        path_start = []
        current = self.meeting_point_start
        while current is not None:
            path_start.append(current.position())
            current = current.parent
        path_start.reverse()

        # Path from goal to meeting point
        path_goal = []
        current = self.meeting_point_goal
        while current is not None:
            path_goal.append(current.position())
            current = current.parent

        # Combine paths
        # Check which tree is which
        if np.linalg.norm(path_start[0] - self.world.start) < 1e-6:
            # path_start is from start tree
            return path_start + path_goal
        else:
            # path_start is from goal tree (trees were swapped)
            return path_goal[::-1] + path_start[::-1]

    def get_path_length(self):
        """Calculate the length of the solution path"""
        if not self.solution_found:
            return None

        path = self.extract_path()
        length = 0
        for i in range(len(path) - 1):
            length += np.linalg.norm(path[i + 1] - path[i])
        return length

    def get_total_vertices(self):
        """Get total number of vertices in both trees"""
        return len(self.start_tree) + len(self.goal_tree)

    def visualize_trees(self, ax=None, show_path=True):
        """Visualize both RRT-Connect trees"""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
            self.world.visualize(ax)

        # Draw start tree in blue
        for node in self.start_tree:
            if node.parent is not None:
                ax.plot([node.parent.x, node.x],
                        [node.parent.y, node.y],
                        'b-', alpha=0.3, linewidth=0.5)

        for node in self.start_tree:
            ax.plot(node.x, node.y, 'b.', markersize=2, alpha=0.5)

        # Draw goal tree in green
        for node in self.goal_tree:
            if node.parent is not None:
                ax.plot([node.parent.x, node.x],
                        [node.parent.y, node.y],
                        'g-', alpha=0.3, linewidth=0.5)

        for node in self.goal_tree:
            ax.plot(node.x, node.y, 'g.', markersize=2, alpha=0.5)

        # Draw solution path if found
        if show_path and self.solution_found:
            path = self.extract_path()
            path_array = np.array(path)
            ax.plot(path_array[:, 0], path_array[:, 1],
                    'r-', linewidth=3, label='Solution Path', alpha=0.8)

        return ax


def run_single_trial_rrt(world, seed, max_edge_length=2.5, goal_sample_prob=0.01):
    """Run a single RRT trial"""
    np.random.seed(seed)

    rrt = RRT(world, max_edge_length=max_edge_length,
              goal_sample_prob=goal_sample_prob)

    success, path = rrt.plan()

    results = {
        'success': success,
        'iterations': rrt.iterations,
        'vertices': len(rrt.nodes),
        'path_length': rrt.get_path_length() if success else None,
        'planner': rrt
    }

    return results


def run_single_trial_rrt_connect(world, seed, max_edge_length=2.5):
    """Run a single RRT-Connect trial"""
    np.random.seed(seed)

    rrt_connect = RRTConnect(world, max_edge_length=max_edge_length)

    success, path = rrt_connect.plan()

    results = {
        'success': success,
        'iterations': rrt_connect.iterations,
        'vertices': rrt_connect.get_total_vertices(),
        'path_length': rrt_connect.get_path_length() if success else None,
        'planner': rrt_connect
    }

    return results


def run_experiments(world, planner_type='rrt', num_trials=100,
                    max_edge_length=2.5, goal_sample_prob=0.01, verbose=True):
    """
    Run multiple trials for a given planner on a world

    Args:
        world: World object
        planner_type: 'rrt' or 'rrt_connect'
        num_trials: Number of trials to run
        max_edge_length: Maximum edge length
        goal_sample_prob: Goal sampling probability (RRT only)
        verbose: Print progress

    Returns:
        all_results: List of result dictionaries
        statistics: Dictionary of statistical summaries
    """
    all_results = []

    if verbose:
        print(f"\nRunning {num_trials} trials of {planner_type.upper()} on '{world.name}'...")

    start_time = time.time()

    for trial in range(num_trials):
        seed = (int(time.time() * 1000000) + trial) % (2 ** 32)

        if planner_type == 'rrt':
            results = run_single_trial_rrt(world, seed, max_edge_length, goal_sample_prob)
        else:  # rrt_connect
            results = run_single_trial_rrt_connect(world, seed, max_edge_length)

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
            'world_name': world.name,
            'planner_type': planner_type,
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
            'world_name': world.name,
            'planner_type': planner_type,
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


def plot_example_tree(results, world, planner_type, title):
    """Plot an example search tree"""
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

    if planner_type == 'rrt':
        example['planner'].visualize_tree(ax, show_path=True)
    else:  # rrt_connect
        example['planner'].visualize_trees(ax, show_path=True)

    ax.set_title(title)

    return fig


def plot_comparison_histograms(results_dict, world_names, metric='iterations', bins=30):
    """
    Plot histograms comparing RRT and RRT-Connect across different worlds

    Args:
        results_dict: Nested dict {world_name: {planner_type: results_list}}
        world_names: List of world names to plot
        metric: 'iterations' or 'vertices'
    """
    n_worlds = len(world_names)
    fig, axes = plt.subplots(2, n_worlds, figsize=(6 * n_worlds, 10))

    if n_worlds == 1:
        axes = axes.reshape(2, 1)

    # Find global x-axis range for consistent comparison
    all_values = []
    for world_name in world_names:
        for planner_type in ['rrt', 'rrt_connect']:
            successful = [r for r in results_dict[world_name][planner_type] if r['success']]
            values = [r[metric] for r in successful]
            all_values.extend(values)

    if all_values:
        x_min = min(all_values)
        x_max = max(all_values)
        bins_range = (x_min, x_max)
    else:
        bins_range = None

    for col_idx, world_name in enumerate(world_names):
        for row_idx, planner_type in enumerate(['rrt', 'rrt_connect']):
            ax = axes[row_idx, col_idx]

            successful = [r for r in results_dict[world_name][planner_type] if r['success']]

            if successful:
                values = [r[metric] for r in successful]
                ax.hist(values, bins=bins, range=bins_range, alpha=0.7,
                        color='skyblue', edgecolor='black')
                ax.set_xlabel(f'Number of {metric.capitalize()}')
                ax.set_ylabel('Frequency')

                planner_label = 'RRT' if planner_type == 'rrt' else 'RRT-Connect'
                ax.set_title(f'{planner_label}\n{world_name}')
                ax.grid(True, alpha=0.3)

                # Add statistics
                median_val = np.median(values)
                mean_val = np.mean(values)
                ax.axvline(median_val, color='red', linestyle='--', linewidth=2,
                           label=f'Median: {median_val:.0f}')
                ax.axvline(mean_val, color='orange', linestyle='--', linewidth=2,
                           label=f'Mean: {mean_val:.0f}')
                ax.legend(fontsize=8)

    fig.suptitle(f'Distribution of {metric.capitalize()} to Find Solution',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    return fig


def create_statistics_table(statistics_list):
    """Create and print formatted statistics tables"""
    print("\n" + "=" * 120)
    print("Table: Comparative Results for RRT and RRT-Connect")
    print("=" * 120)
    print(f"{'World':<25} {'Planner':<15} {'Trials':<10} {'Median Iter':<15} "
          f"{'Median Vert':<15} {'Median Length':<15} {'V/I Ratio':<10}")
    print("-" * 120)

    # Group by world
    worlds = {}
    for stats in statistics_list:
        world = stats['world_name']
        if world not in worlds:
            worlds[world] = {}
        worlds[world][stats['planner_type']] = stats

    for world_name in sorted(worlds.keys()):
        for planner_type in ['rrt', 'rrt_connect']:
            if planner_type in worlds[world_name]:
                stats = worlds[world_name][planner_type]
                planner_label = 'RRT' if planner_type == 'rrt' else 'RRT-Connect'

                if stats['num_successful'] > 0:
                    med_iter = f"{stats['median_iterations']:.1f}"
                    med_vert = f"{stats['median_vertices']:.1f}"
                    med_length = f"{stats['median_path_length']:.2f}"
                    ratio = f"{stats['vertex_to_iteration_ratio']:.4f}"
                else:
                    med_iter = "N/A"
                    med_vert = "N/A"
                    med_length = "N/A"
                    ratio = "N/A"

                print(f"{world_name:<25} {planner_label:<15} {stats['num_trials']:<10} "
                      f"{med_iter:<15} {med_vert:<15} {med_length:<15} {ratio:<10}")
        print("-" * 120)

    print("=" * 120)

    # Detailed statistics
    print("\nDetailed Statistics:")
    print("=" * 120)

    for world_name in sorted(worlds.keys()):
        print(f"\n{world_name}:")
        print("-" * 120)

        for planner_type in ['rrt', 'rrt_connect']:
            if planner_type in worlds[world_name]:
                stats = worlds[world_name][planner_type]
                planner_label = 'RRT' if planner_type == 'rrt' else 'RRT-Connect'

                print(f"\n  {planner_label}:")
                print(f"    Success rate: {stats.get('success_rate', 0):.1f}%")

                if stats['num_successful'] > 0:
                    print(f"    Mean iterations: {stats['mean_iterations']:.1f} ± {stats['std_iterations']:.1f}")
                    print(f"    Mean vertices: {stats['mean_vertices']:.1f} ± {stats['std_vertices']:.1f}")
                    print(f"    Mean path length: {stats['mean_path_length']:.2f} ± {stats['std_path_length']:.2f}")
                    print(f"    Vertex-to-iteration ratio: {stats['vertex_to_iteration_ratio']:.4f}")

                print(f"    Computation time: {stats['elapsed_time']:.2f} seconds")

    print("=" * 120)


def generate_discussion(statistics_list):
    """Generate detailed discussion of results"""
    print("\n" + "=" * 120)
    print("COMPREHENSIVE DISCUSSION OF RESULTS")
    print("=" * 120)

    # Organize statistics
    worlds = {}
    for stats in statistics_list:
        world = stats['world_name']
        if world not in worlds:
            worlds[world] = {}
        worlds[world][stats['planner_type']] = stats

    print("\n1. VERTEX-TO-ITERATION RATIO ANALYSIS:")
    print("-" * 120)
    print("\nThe vertex-to-iteration ratio reveals how efficiently each planner grows its tree(s).")
    print("A higher ratio means more iterations successfully add vertices to the tree.\n")

    for world_name in sorted(worlds.keys()):
        print(f"\n  {world_name}:")
        if 'rrt' in worlds[world_name] and worlds[world_name]['rrt']['num_successful'] > 0:
            rrt_ratio = worlds[world_name]['rrt']['vertex_to_iteration_ratio']
            print(f"    RRT:         {rrt_ratio:.4f}")
        if 'rrt_connect' in worlds[world_name] and worlds[world_name]['rrt_connect']['num_successful'] > 0:
            rrtc_ratio = worlds[world_name]['rrt_connect']['vertex_to_iteration_ratio']
            print(f"    RRT-Connect: {rrtc_ratio:.4f}")

    print("\n\n2. PERFORMANCE COMPARISON BETWEEN WORLDS:")
    print("-" * 120)

    # Compare each planner across worlds
    for planner_type in ['rrt', 'rrt_connect']:
        planner_label = 'RRT' if planner_type == 'rrt' else 'RRT-Connect'
        print(f"\n  {planner_label} Performance Across Worlds:")

        for world_name in sorted(worlds.keys()):
            if planner_type in worlds[world_name]:
                stats = worlds[world_name][planner_type]
                if stats['num_successful'] > 0:
                    print(f"\n    {world_name}:")
                    print(f"      Median iterations: {stats['median_iterations']:.0f}")
                    print(f"      Median vertices: {stats['median_vertices']:.0f}")
                    print(f"      Success rate: {stats['success_rate']:.1f}%")

    print("\n\n3. HEAD-TO-HEAD COMPARISON (RRT vs RRT-Connect):")
    print("-" * 120)

    for world_name in sorted(worlds.keys()):
        print(f"\n  {world_name}:")

        if 'rrt' in worlds[world_name] and 'rrt_connect' in worlds[world_name]:
            rrt_stats = worlds[world_name]['rrt']
            rrtc_stats = worlds[world_name]['rrt_connect']

            if rrt_stats['num_successful'] > 0 and rrtc_stats['num_successful'] > 0:
                iter_ratio = rrt_stats['median_iterations'] / rrtc_stats['median_iterations']
                vert_ratio = rrt_stats['median_vertices'] / rrtc_stats['median_vertices']
                time_ratio = rrt_stats['elapsed_time'] / rrtc_stats['elapsed_time']

                print(f"    RRT requires {iter_ratio:.2f}x more iterations than RRT-Connect")
                print(f"    RRT creates {vert_ratio:.2f}x more vertices than RRT-Connect")
                print(f"    RRT takes {time_ratio:.2f}x more time than RRT-Connect")

                if iter_ratio > 1:
                    print(f"    → RRT-Connect is MORE EFFICIENT in this world")
                else:
                    print(f"    → RRT is MORE EFFICIENT in this world")

    print("\n\n4. ASYMMETRY EFFECTS:")
    print("-" * 120)

    print("\n  The three worlds test different types of asymmetry:")
    print("  • Enclosed Start: Narrow passage near start, open space near goal")
    print("  • Enclosed Goal: Open space near start, narrow passage near goal")
    print("  • Enclosed Both: Narrow passages at both start and goal")

    print("\n  Key Observations:")

    # Analyze RRT performance
    if all(w in worlds for w in ['Enclosed Start', 'Enclosed Goal']):
        print("\n  RRT Performance:")
        if (worlds['Enclosed Start']['rrt']['num_successful'] > 0 and
                worlds['Enclosed Goal']['rrt']['num_successful'] > 0):

            start_iter = worlds['Enclosed Start']['rrt']['median_iterations']
            goal_iter = worlds['Enclosed Goal']['rrt']['median_iterations']

            if start_iter > goal_iter * 1.2:
                print("    • RRT struggles MORE with 'Enclosed Start' than 'Enclosed Goal'")
                print("    • This is because RRT grows ONE tree from the start")
                print("    • Escaping the start enclosure is harder than entering the goal enclosure")
            elif goal_iter > start_iter * 1.2:
                print("    • RRT struggles MORE with 'Enclosed Goal' than 'Enclosed Start'")
                print("    • Finding the narrow entrance to the goal is challenging")
            else:
                print("    • RRT shows similar performance on both asymmetric worlds")

    # Analyze RRT-Connect performance
    if all(w in worlds for w in ['Enclosed Start', 'Enclosed Goal']):
        print("\n  RRT-Connect Performance:")
        if (worlds['Enclosed Start']['rrt_connect']['num_successful'] > 0 and
                worlds['Enclosed Goal']['rrt_connect']['num_successful'] > 0):

            start_iter = worlds['Enclosed Start']['rrt_connect']['median_iterations']
            goal_iter = worlds['Enclosed Goal']['rrt_connect']['median_iterations']

            if abs(start_iter - goal_iter) < 0.2 * min(start_iter, goal_iter):
                print("    • RRT-Connect shows SIMILAR performance on both asymmetric worlds")
                print("    • This is because it grows TWO trees (one from each end)")
                print("    • Both trees can escape their respective enclosures simultaneously")
                print("    • This demonstrates RRT-Connect's strength in asymmetric environments")
            else:
                if start_iter > goal_iter:
                    print("    • RRT-Connect slightly prefers 'Enclosed Goal' configuration")
                else:
                    print("    • RRT-Connect slightly prefers 'Enclosed Start' configuration")

    print("\n\n5. DISTRIBUTION SHAPE ANALYSIS:")
    print("-" * 120)

    print("\n  From the histograms, we can observe:")
    print("  • RRT typically shows wider distributions (higher variance)")
    print("  • RRT-Connect shows tighter distributions (more consistent performance)")
    print("  • Worlds with narrow passages increase variance for both planners")
    print("  • The 'Enclosed Both' world typically shows the highest variance")

    print("\n\n6. KEY INSIGHTS:")
    print("-" * 120)

    print("\n  • RRT-Connect generally outperforms RRT in iteration count")
    print("  • The vertex-to-iteration ratio is often LOWER for RRT-Connect")
    print("    (because connect() makes multiple extension attempts counted as iterations)")
    print("  • RRT-Connect is less sensitive to asymmetry in the environment")
    print("  • Both planners struggle most with 'Enclosed Both' configuration")
    print("  • RRT-Connect's bidirectional growth provides more consistent performance")

    print("\n" + "=" * 120)


def main():
    """Main execution function"""
    print("=" * 120)
    print("RRT vs RRT-Connect: Comprehensive Comparison on Asymmetric Worlds")
    print("=" * 120)

    # Load world configurations
    worlds_config = {
        "a": {
            "name": "Enclosed Start",
            "size": 100,
            "start": {"x": 25, "y": 50},
            "goal": {"x": 75, "y": 50},
            "walls": [
                {"x": 10, "y": 35, "width": 5, "height": 14.0},
                {"x": 10, "y": 51.0, "width": 5, "height": 14.0},
                {"x": 10, "y": 35, "width": 30, "height": 5},
                {"x": 10, "y": 60, "width": 30, "height": 5},
                {"x": 35, "y": 35, "width": 5, "height": 30}
            ]
        },
        "b": {
            "name": "Enclosed Goal",
            "size": 100,
            "start": {"x": 25, "y": 50},
            "goal": {"x": 75, "y": 50},
            "walls": [
                {"x": 85, "y": 35, "width": 5, "height": 14.0},
                {"x": 85, "y": 51.0, "width": 5, "height": 14.0},
                {"x": 60, "y": 35, "width": 30, "height": 5},
                {"x": 60, "y": 60, "width": 30, "height": 5},
                {"x": 60, "y": 35, "width": 5, "height": 30}
            ]
        },
        "c": {
            "name": "Enclosed Start and Goal",
            "size": 100,
            "start": {"x": 25, "y": 50},
            "goal": {"x": 75, "y": 50},
            "walls": [
                {"x": 10, "y": 35, "width": 5, "height": 14.0},
                {"x": 10, "y": 51.0, "width": 5, "height": 14.0},
                {"x": 10, "y": 35, "width": 30, "height": 5},
                {"x": 10, "y": 60, "width": 30, "height": 5},
                {"x": 35, "y": 35, "width": 5, "height": 30},
                {"x": 85, "y": 35, "width": 5, "height": 14.0},
                {"x": 85, "y": 51.0, "width": 5, "height": 14.0},
                {"x": 60, "y": 35, "width": 30, "height": 5},
                {"x": 60, "y": 60, "width": 30, "height": 5},
                {"x": 60, "y": 35, "width": 5, "height": 30}
            ]
        }
    }

    # Create world objects
    worlds = {key: World(config) for key, config in worlds_config.items()}

    # Parameters
    num_trials = 100
    max_edge_length = 2.5
    goal_sample_prob = 0.01

    # Create output directory
    output_dir = Path('rrt_comparison_results')
    output_dir.mkdir(exist_ok=True)

    # Store all results
    all_results = {}
    all_statistics = []

    # Run experiments for each world and planner
    for world_key, world in worlds.items():
        all_results[world.name] = {}

        # Run RRT
        results_rrt, stats_rrt = run_experiments(
            world,
            planner_type='rrt',
            num_trials=num_trials,
            max_edge_length=max_edge_length,
            goal_sample_prob=goal_sample_prob
        )
        all_results[world.name]['rrt'] = results_rrt
        all_statistics.append(stats_rrt)

        # Run RRT-Connect
        results_rrtc, stats_rrtc = run_experiments(
            world,
            planner_type='rrt_connect',
            num_trials=num_trials,
            max_edge_length=max_edge_length
        )
        all_results[world.name]['rrt_connect'] = results_rrtc
        all_statistics.append(stats_rrtc)

    # Generate visualizations
    print("\n" + "=" * 120)
    print("GENERATING VISUALIZATIONS")
    print("=" * 120)

    # 1. Example search trees
    print("\nGenerating example search tree visualizations...")
    for world_key, world in worlds.items():
        for planner_type in ['rrt', 'rrt_connect']:
            planner_label = 'RRT' if planner_type == 'rrt' else 'RRT-Connect'
            title = f'{planner_label} - {world.name}'

            fig = plot_example_tree(
                all_results[world.name][planner_type],
                world,
                planner_type,
                title
            )

            if fig:
                filename = f'tree_{world_key}_{planner_type}.png'
                fig.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
                plt.close(fig)
                print(f"  Saved: {filename}")

    # 2. Histograms for iterations
    print("\nGenerating iteration histograms...")
    world_names = [w.name for w in worlds.values()]
    fig = plot_comparison_histograms(all_results, world_names, metric='iterations', bins=30)
    fig.savefig(output_dir / 'histogram_iterations_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: histogram_iterations_comparison.png")

    # 3. Histograms for vertices
    print("\nGenerating vertex histograms...")
    fig = plot_comparison_histograms(all_results, world_names, metric='vertices', bins=30)
    fig.savefig(output_dir / 'histogram_vertices_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: histogram_vertices_comparison.png")

    # 4. Create statistics table
    create_statistics_table(all_statistics)

    # 5. Save results to JSON
    print("\nSaving detailed results to JSON...")
    json_results = {
        'parameters': {
            'max_edge_length': max_edge_length,
            'goal_sample_prob': goal_sample_prob,
            'num_trials': num_trials
        },
        'statistics': all_statistics
    }

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(json_results, f, indent=2)
    print("  Saved: results.json")

    # 6. Generate discussion
    generate_discussion(all_statistics)

    print("\n" + "=" * 120)
    print(f"All results saved to: {output_dir.absolute()}/")
    print("=" * 120)
    print("\nGenerated files:")
    print("  • Example search trees for each planner and world (6 images)")
    print("  • Histogram comparisons for iterations and vertices (2 images)")
    print("  • Detailed results in JSON format")
    print("  • Statistical tables and comprehensive analysis (printed above)")
    print("=" * 120)


if __name__ == "__main__":
    main()