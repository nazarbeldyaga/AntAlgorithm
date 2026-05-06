import time
import sequential_cvrp as s
import parallel_cvrp as p
from utils_cvrp import make_cvrp_instance


#         customer_counts=[50, 75, 100, 150, 250, 350,  500, 600],

if __name__ == '__main__':
    distance, demands, capacity = make_cvrp_instance(n_customers=600, capacity=100, seed=42)

    t0 = time.perf_counter()
    routes_p, length_p = p.run(distance, demands, capacity, n_workers=4,
                               ants_per_colony=150, n_iterations=50, seed=42)
    t1 = time.perf_counter()
    routes_s, length_s = s.run(distance, demands, capacity, n_islands=4,
                               ants_per_colony=150, n_iterations=50, seed=42)
    t2 = time.perf_counter()

    print(f'parallel:   length={length_p:.6f}  time={t1 - t0:.3f}s  '
          f'routes={len(routes_p)}')
    print(f'sequential: length={length_s:.6f}  time={t2 - t1:.3f}s  '
          f'routes={len(routes_s)}')
    print(f'match: {abs(length_p - length_s) < 1e-9}')
    print(f'speedup: {(t2 - t1) / (t1 - t0):.2f}x')
