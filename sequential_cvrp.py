import time
import numpy as np

from utils_cvrp import (
    RHO, Q, TAU_0,
    MIGRATION_INTERVAL, MIGRATION_BOOST,
    build_one_ant, deposit, make_cvrp_instance,
)


def run(distance_matrix, demands, capacity, n_islands, ants_per_colony,
        n_iterations, seed=None):
    n_nodes = distance_matrix.shape[0]
    distance = np.asarray(distance_matrix, dtype=np.float64)
    demands = np.asarray(demands, dtype=np.float64)

    mask = distance > 0
    eta = np.zeros_like(distance)
    eta[mask] = 1.0 / distance[mask]

    seed_base = seed if seed is not None else int(time.time())

    pheromones = [np.full((n_nodes, n_nodes), TAU_0, dtype=np.float64)
                  for _ in range(n_islands)]
    rngs = [np.random.default_rng(seed_base + i * 10_000) for i in range(n_islands)]
    period_bests = [(None, float('inf')) for _ in range(n_islands)]

    global_best_routes, global_best_length = None, float('inf')

    for iteration in range(n_iterations):
        for col in range(n_islands):
            iteration_solutions = []
            for _ in range(ants_per_colony):
                routes, length = build_one_ant(
                    pheromones[col], eta, distance, demands, capacity,
                    n_nodes, rngs[col])
                iteration_solutions.append((routes, length))
                if length < period_bests[col][1]:
                    period_bests[col] = (routes, length)

            pheromones[col] *= (1.0 - RHO)
            for routes, length in iteration_solutions:
                deposit(pheromones[col], routes, Q / length)

        if (iteration + 1) % MIGRATION_INTERVAL == 0:
            for col in range(n_islands):
                pb_routes, pb_length = period_bests[col]
                if pb_length < global_best_length:
                    global_best_length = pb_length
                    global_best_routes = pb_routes

            for target in range(n_islands):
                for source in range(n_islands):
                    if source == target:
                        continue
                    src_routes, src_length = period_bests[source]
                    deposit(pheromones[target], src_routes,
                            MIGRATION_BOOST * Q / src_length)

            period_bests = [(None, float('inf')) for _ in range(n_islands)]

    return global_best_routes, global_best_length


if __name__ == '__main__':
    distance, demands, capacity = make_cvrp_instance(n_customers=50, capacity=100)

    t0 = time.perf_counter()
    routes, length = run(distance, demands, capacity, n_islands=4,
                         ants_per_colony=12, n_iterations=50)
    t1 = time.perf_counter()
    print(f'sequential_cvrp: time={t1 - t0:.2f}s  length={length:.2f}  '
          f'n_routes={len(routes)}')
