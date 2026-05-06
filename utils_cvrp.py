import numpy as np


ALPHA = 1.0
BETA = 3.0
RHO = 0.1
Q = 100.0
TAU_0 = 1.0

MIGRATION_INTERVAL = 10
MIGRATION_BOOST = 3.0


def build_one_ant(pheromone, eta, distance, demands, capacity, n_nodes, rng):
    visited = np.zeros(n_nodes, dtype=bool)
    visited[0] = True  # депо

    routes = []
    n_remaining = n_nodes - 1  # скільки залишилось обслужити без депо

    while n_remaining > 0:
        route = [0]
        current = 0
        remaining_capacity = capacity

        while True:
            weights = (pheromone[current] ** ALPHA) * (eta[current] ** BETA)
            weights[visited] = 0.0  # відкидаємо тих, кому вже доставили
            weights[demands > remaining_capacity] = 0.0  # відкидаємо тих хто не влізе в кузов

            total = weights.sum()
            if total <= 0:
                break  # машина повна або клієнти закінчилися

            next_city = int(rng.choice(n_nodes, p=weights / total))
            route.append(next_city)
            visited[next_city] = True
            remaining_capacity -= demands[next_city]
            n_remaining -= 1
            current = next_city

        route.append(0)
        routes.append(route)

    total_length = 0.0
    for route in routes:
        for i in range(len(route) - 1):
            total_length += distance[route[i], route[i + 1]]

    return routes, total_length


def deposit(pheromone, routes, amount):
    for route in routes:
        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            pheromone[a, b] += amount
            pheromone[b, a] += amount


def make_cvrp_instance(n_customers, capacity=100.0, seed=42):
    rng = np.random.default_rng(seed)

    coords = np.empty((n_customers + 1, 2))
    coords[0] = [50.0, 50.0]  # депо в центрі квадрату 100x100
    coords[1:] = rng.uniform(0, 100, size=(n_customers, 2))

    distance = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=-1))

    demands = np.zeros(n_customers + 1, dtype=np.float64)
    demands[1:] = rng.integers(1, 21, size=n_customers).astype(np.float64) # попити 1-20

    return distance, demands, float(capacity)
