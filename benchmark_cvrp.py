import csv
import statistics
import time

import sequential_cvrp
import parallel_cvrp
from utils_cvrp import make_cvrp_instance


def bench_cell(run_fn, k_runs, warmup):
    for _ in range(warmup):
        run_fn()
    times, lengths = [], []
    for _ in range(k_runs):
        t0 = time.perf_counter()
        _, length = run_fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
        lengths.append(length)
    return times, lengths


def _stats(values):
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, s


def bench_sequential_cvrp(customer_counts, island_counts, out_csv,
                          capacity=100.0,
                          n_iterations=50, k_runs=3, warmup=1):
    print(f'\n=== sequential_cvrp → {out_csv} ===')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n_customers', 'n_islands', 'ants_per_colony', 'capacity',
                    'n_iterations',
                    'mean_time_sec', 'std_time_sec',
                    'mean_length', 'std_length'])

        for n_customers in customer_counts:
            distance, demands, cap = make_cvrp_instance(n_customers, capacity)
            for n_islands in island_counts:
                ants_per_colony = max(1, n_customers // n_islands)

                times, lengths = bench_cell(
                    lambda: sequential_cvrp.run(distance, demands, cap,
                                                n_islands=n_islands,
                                                ants_per_colony=ants_per_colony,
                                                n_iterations=n_iterations),
                    k_runs, warmup,
                )
                mt, st = _stats(times)
                ml, sl = _stats(lengths)
                w.writerow([n_customers, n_islands, ants_per_colony, cap,
                            n_iterations,
                            f'{mt:.3f}', f'{st:.3f}',
                            f'{ml:.2f}', f'{sl:.2f}'])
                f.flush()
                print(f'  customers={n_customers}, islands={n_islands}: '
                      f'time={mt:.2f}±{st:.2f}s  length={ml:.2f}±{sl:.2f}')


def bench_parallel_cvrp(customer_counts, worker_counts, out_csv,
                        capacity=100.0,
                        n_iterations=50, k_runs=3, warmup=1):
    print(f'\n=== parallel_cvrp → {out_csv} ===')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n_customers', 'n_workers', 'ants_per_colony', 'capacity',
                    'n_iterations',
                    'mean_time_sec', 'std_time_sec',
                    'mean_length', 'std_length'])

        for n_customers in customer_counts:
            distance, demands, cap = make_cvrp_instance(n_customers, capacity)
            for n_workers in worker_counts:
                ants_per_colony = max(1, n_customers // n_workers)

                times, lengths = bench_cell(
                    lambda: parallel_cvrp.run(distance, demands, cap,
                                              n_workers=n_workers,
                                              ants_per_colony=ants_per_colony,
                                              n_iterations=n_iterations),
                    k_runs, warmup,
                )
                mt, st = _stats(times)
                ml, sl = _stats(lengths)
                w.writerow([n_customers, n_workers, ants_per_colony, cap,
                            n_iterations,
                            f'{mt:.3f}', f'{st:.3f}',
                            f'{ml:.2f}', f'{sl:.2f}'])
                f.flush()
                print(f'  customers={n_customers}, workers={n_workers}: '
                      f'time={mt:.2f}±{st:.2f}s  length={ml:.2f}±{sl:.2f}')


def merge_pair_csv(seq_csv, par_csv, out_csv):
    print(f'\n=== merge → {out_csv} ===')

    def _load(path, parallelism_col):
        data = {}
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                key = (int(row['n_customers']), int(row[parallelism_col]))
                data[key] = row
        return data

    seq_data = _load(seq_csv, 'n_islands')
    par_data = _load(par_csv, 'n_workers')
    common = sorted(set(seq_data.keys()) & set(par_data.keys()))

    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n_customers', 'parallelism', 'ants_per_colony', 'capacity',
                    'n_iterations',
                    'seq_mean_time', 'seq_std_time',
                    'par_mean_time', 'par_std_time',
                    'speedup',
                    'seq_mean_length', 'par_mean_length'])
        for n_customers, p_count in common:
            sr, pr = seq_data[(n_customers, p_count)], par_data[(n_customers, p_count)]
            seq_t = float(sr['mean_time_sec'])
            par_t = float(pr['mean_time_sec'])
            speedup = seq_t / par_t if par_t > 0 else float('inf')

            w.writerow([n_customers, p_count,
                        sr['ants_per_colony'], sr['capacity'], sr['n_iterations'],
                        sr['mean_time_sec'], sr['std_time_sec'],
                        pr['mean_time_sec'], pr['std_time_sec'],
                        f'{speedup:.2f}',
                        sr['mean_length'], pr['mean_length']])
            print(f'  n={n_customers}, p={p_count}: '
                  f'seq={seq_t:.2f}s  par={par_t:.2f}s  speedup={speedup:.2f}x')


if __name__ == '__main__':
    N_ITERATIONS = 50
    K_RUNS = 20
    WARMUP = 1
    CAPACITY = 100.0

    bench_sequential_cvrp(
        customer_counts=[50, 75, 100, 150, 250, 350,  500],
        island_counts=[2, 4, 8, 12, 16, 24],
        out_csv='benchmark_sequential_cvrp.csv',
        capacity=CAPACITY,
        n_iterations=N_ITERATIONS, k_runs=K_RUNS, warmup=WARMUP,
    )

    bench_parallel_cvrp(
        customer_counts=[50, 75, 100, 150, 250, 350,  500],
        worker_counts=[2, 4, 8, 12, 16, 24],
        out_csv='benchmark_parallel_cvrp.csv',
        capacity=CAPACITY,
        n_iterations=N_ITERATIONS, k_runs=K_RUNS, warmup=WARMUP,
    )

    merge_pair_csv(
        seq_csv='benchmark_sequential_cvrp.csv',
        par_csv='benchmark_parallel_cvrp.csv',
        out_csv='benchmark_pair_cvrp.csv',
    )

    print('\nDone.')
