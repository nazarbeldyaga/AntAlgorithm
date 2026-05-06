import sequential_cvrp as s
from utils_cvrp import make_cvrp_instance


def check_feasible(routes, demands, capacity, n_customers):
    # 1. Кожен маршрут починається і завершується у депо (вершина 0).
    for route in routes:
        assert route[0] == 0 and route[-1] == 0, \
            f'маршрут не починається/завершується у депо: {route}'

    # 2. Кожен клієнт обслуговується рівно один раз.
    served = [c for route in routes for c in route[1:-1]]
    assert len(served) == len(set(served)), \
        f'є клієнт, обслужений більше одного разу: {sorted(served)}'
    assert set(served) == set(range(1, n_customers + 1)), \
        f'обслужені не всі клієнти: {sorted(set(served))}'

    # 3. Сумарний попит у межах одного маршруту не перевищує C.
    for route in routes:
        load = float(demands[route].sum())
        assert load <= capacity + 1e-9, \
            f'перевищена ємність на маршруті {route}: {load} > {capacity}'


if __name__ == '__main__':
    cases = [
        dict(n_customers=10, capacity=100, seed=1),
        dict(n_customers=20, capacity=100, seed=2),
        dict(n_customers=50, capacity=100, seed=3),
        dict(n_customers=50, capacity=50,  seed=4),
    ]

    for case in cases:
        distance, demands, capacity = make_cvrp_instance(
            n_customers=case['n_customers'],
            capacity=case['capacity'],
            seed=case['seed'])
        routes, length = s.run(
            distance, demands, capacity,
            n_islands=2, ants_per_colony=10, n_iterations=20,
            seed=case['seed'])

        check_feasible(routes, demands, capacity, case['n_customers'])

        print(f"OK  n={case['n_customers']:3d}  C={int(capacity):3d}  "
              f"seed={case['seed']}  routes={len(routes)}  length={length:.2f}")
