import time
import numpy as np
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory

from utils_cvrp import (
    RHO, Q, TAU_0,
    MIGRATION_INTERVAL, MIGRATION_BOOST,
    build_one_ant, deposit, make_cvrp_instance,
)


def _worker_main(worker_id, dist_shm_name, n_nodes, demands, capacity,
                 n_iterations, ants_per_colony, seed_base,
                 collection_queue, migration_queue, barrier):
    # distance — через SharedMemory. demands — через initargs.
    dist_shm = SharedMemory(name=dist_shm_name)
    distance = np.ndarray((n_nodes, n_nodes), dtype=np.float64, buffer=dist_shm.buf)

    mask = distance > 0
    eta = np.zeros_like(distance)
    eta[mask] = 1.0 / distance[mask]

    pheromone = np.full((n_nodes, n_nodes), TAU_0, dtype=np.float64)
    rng = np.random.default_rng(seed_base + worker_id * 10_000)

    period_best_routes, period_best_length = None, float('inf')

    for iteration in range(n_iterations):
        iteration_solutions = []
        for _ in range(ants_per_colony):
            routes, length = build_one_ant(
                pheromone, eta, distance, demands, capacity, n_nodes, rng)
            iteration_solutions.append((routes, length))
            if length < period_best_length:
                period_best_length = length
                period_best_routes = routes

        pheromone *= (1.0 - RHO)
        for routes, length in iteration_solutions:
            deposit(pheromone, routes, Q / length)

        if (iteration + 1) % MIGRATION_INTERVAL == 0:
            collection_queue.put((worker_id, period_best_routes, period_best_length))

            barrier.wait()  # (A) master збирає period-best і розсилає мігрантів

            migrants = migration_queue.get()
            for migrant_routes, migrant_length in migrants:
                deposit(pheromone, migrant_routes,
                        MIGRATION_BOOST * Q / migrant_length)

            period_best_routes, period_best_length = None, float('inf')

            barrier.wait()  # (B) синхронний старт наступного періоду

    dist_shm.close()


def run(distance_matrix, demands, capacity, n_workers, ants_per_colony,
        n_iterations, seed=None):
    n_nodes = distance_matrix.shape[0]
    nbytes = n_nodes * n_nodes * 8
    demands = np.asarray(demands, dtype=np.float64)

    dist_shm = SharedMemory(create=True, size=nbytes)
    try:
        distance = np.ndarray((n_nodes, n_nodes), dtype=np.float64, buffer=dist_shm.buf)
        distance[:] = distance_matrix

        seed_base = seed if seed is not None else int(time.time())

        ctx = mp.get_context('spawn')
        collection_queue = ctx.Queue()
        migration_queues = [ctx.Queue() for _ in range(n_workers)]
        barrier = ctx.Barrier(n_workers + 1)

        processes = []
        for wid in range(n_workers):
            p = ctx.Process(
                target=_worker_main,
                args=(wid, dist_shm.name, n_nodes, demands, float(capacity),
                      n_iterations, ants_per_colony, seed_base,
                      collection_queue, migration_queues[wid], barrier),
            )
            p.start()
            processes.append(p)

        global_best_routes = None
        global_best_length = float('inf')
        n_migrations = n_iterations // MIGRATION_INTERVAL

        for _ in range(n_migrations):
            period_bests = {}
            for _ in range(n_workers):
                wid, routes, length = collection_queue.get()
                period_bests[wid] = (routes, length)

            for wid, (routes, length) in period_bests.items():
                if length < global_best_length:
                    global_best_length = length
                    global_best_routes = routes

            for target_wid in range(n_workers):
                migrants = [period_bests[other]
                            for other in range(n_workers)
                            if other != target_wid]
                migration_queues[target_wid].put(migrants)

            barrier.wait()  # (A)
            barrier.wait()  # (B)

        for p in processes:
            p.join()

        return global_best_routes, global_best_length
    finally:
        dist_shm.close()
        dist_shm.unlink()


if __name__ == '__main__':
    distance, demands, capacity = make_cvrp_instance(n_customers=50, capacity=100)

    t0 = time.perf_counter()
    routes, length = run(distance, demands, capacity, n_workers=4,
                         ants_per_colony=12, n_iterations=50)
    t1 = time.perf_counter()
    print(f'parallel_cvrp: time={t1 - t0:.2f}s  length={length:.2f}  '
          f'n_routes={len(routes)}')
