"""Аналіз гіперпараметрів CVRP-ACO ±10% від baseline.
Тимчасово патчить utils_cvrp.py для кожної конфігурації, замірює (T_seq, T_par, S, L).
Запускає тільки одну (n_customers, p_count) клітинку — для всіх 6 параметрів × 2 напрямки."""
import csv
import importlib
import re
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import utils_cvrp
import sequential_cvrp
import parallel_cvrp


UTILS_PATH = Path(__file__).parent / 'utils_cvrp.py'
BACKUP_PATH = UTILS_PATH.with_suffix('.py.bak')


# --- клітинка середнього розміру для стабільних замірів ---
CELL = {
    'n_customers': 150,
    'p_count': 8,
    'n_iterations': 50,
    'capacity': 100.0,
}

K_RUNS = 5
WARMUP = 1
DELTA = 0.10  # ±10%

BASELINE = {
    'ALPHA': 1.0,
    'BETA': 3.0,
    'RHO': 0.1,
    'Q': 100.0,
    'TAU_0': 1.0,
    'MIGRATION_BOOST': 3.0,
}

OUT_CSV = 'sensitivity_cvrp.csv'


def _patch_source(original_text, overrides):
    """Замінює рядки виду `KEY = <число>` на нові значення. Повертає модифікований текст."""
    text = original_text
    for key, value in overrides.items():
        pattern = re.compile(rf'^{key}\s*=\s*[\d\.eE+\-]+', re.MULTILINE)
        text = pattern.sub(f'{key} = {value}', text)
    return text


def _make_patched(original_text):
    @contextmanager
    def patched_constants(overrides):
        try:
            UTILS_PATH.write_text(_patch_source(original_text, overrides),
                                  encoding='utf-8')
            # Парент: оновити локальні refs у модулях. Воркери — re-import з диска при spawn.
            importlib.reload(utils_cvrp)
            importlib.reload(sequential_cvrp)
            yield
        finally:
            UTILS_PATH.write_text(original_text, encoding='utf-8')

    return patched_constants


def run_cell():
    """Один прогін клітинки: WARMUP + K_RUNS для seq і par."""
    distance, demands, cap = utils_cvrp.make_cvrp_instance(
        CELL['n_customers'], CELL['capacity'])
    ants = max(1, CELL['n_customers'] // CELL['p_count'])

    seq_kw = dict(distance_matrix=distance, demands=demands, capacity=cap,
                  n_islands=CELL['p_count'], ants_per_colony=ants,
                  n_iterations=CELL['n_iterations'])
    par_kw = dict(distance_matrix=distance, demands=demands, capacity=cap,
                  n_workers=CELL['p_count'], ants_per_colony=ants,
                  n_iterations=CELL['n_iterations'])

    for _ in range(WARMUP):
        sequential_cvrp.run(**seq_kw)
    seq_t, seq_l = [], []
    for _ in range(K_RUNS):
        t0 = time.perf_counter()
        _, length = sequential_cvrp.run(**seq_kw)
        seq_t.append(time.perf_counter() - t0)
        seq_l.append(length)

    for _ in range(WARMUP):
        parallel_cvrp.run(**par_kw)
    par_t, par_l = [], []
    for _ in range(K_RUNS):
        t0 = time.perf_counter()
        _, length = parallel_cvrp.run(**par_kw)
        par_t.append(time.perf_counter() - t0)
        par_l.append(length)

    seq_mt = statistics.mean(seq_t)
    par_mt = statistics.mean(par_t)
    return {
        'seq_mean_time': seq_mt,
        'seq_std_time': statistics.stdev(seq_t) if len(seq_t) > 1 else 0.0,
        'par_mean_time': par_mt,
        'par_std_time': statistics.stdev(par_t) if len(par_t) > 1 else 0.0,
        'speedup': seq_mt / par_mt if par_mt > 0 else float('inf'),
        'seq_mean_length': statistics.mean(seq_l),
        'par_mean_length': statistics.mean(par_l),
    }


def _pct(new, base):
    if base == 0:
        return '—'
    return f'{(new - base) / base * 100:+.1f}%'


def _write_csv(rows, baseline):
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['param', 'delta', 'value',
                    'seq_mean_time', 'seq_std_time',
                    'par_mean_time', 'par_std_time',
                    'speedup',
                    'seq_mean_length', 'par_mean_length',
                    'd_seq_time_pct', 'd_par_time_pct',
                    'd_speedup_pct', 'd_length_pct'])
        for row in rows:
            d_seq = (row['seq_mean_time'] - baseline['seq_mean_time']) / baseline['seq_mean_time'] * 100
            d_par = (row['par_mean_time'] - baseline['par_mean_time']) / baseline['par_mean_time'] * 100
            d_s = (row['speedup'] - baseline['speedup']) / baseline['speedup'] * 100
            d_l = (row['seq_mean_length'] - baseline['seq_mean_length']) / baseline['seq_mean_length'] * 100
            w.writerow([row['param'], row['delta'], row['value'],
                        f'{row["seq_mean_time"]:.3f}', f'{row["seq_std_time"]:.3f}',
                        f'{row["par_mean_time"]:.3f}', f'{row["par_std_time"]:.3f}',
                        f'{row["speedup"]:.3f}',
                        f'{row["seq_mean_length"]:.2f}',
                        f'{row["par_mean_length"]:.2f}',
                        f'{d_seq:+.2f}', f'{d_par:+.2f}',
                        f'{d_s:+.2f}', f'{d_l:+.2f}'])


def main():
    if BACKUP_PATH.exists():
        print(f'⚠ Знайдено {BACKUP_PATH.name} — попередній прогін був перерваний.')
        print('  Відновлюю utils_cvrp.py з backup...')
        BACKUP_PATH.replace(UTILS_PATH)
        print('  Відновлено.\n')

    original = UTILS_PATH.read_text(encoding='utf-8')
    BACKUP_PATH.write_text(original, encoding='utf-8')
    patched_constants = _make_patched(original)

    print(f'Sensitivity analysis: cell n={CELL["n_customers"]}, p={CELL["p_count"]}, '
          f'iters={CELL["n_iterations"]}, K_RUNS={K_RUNS}\n')

    rows = []
    baseline = None

    try:
        # 1. Baseline
        print('=== baseline ===')
        with patched_constants(BASELINE):
            baseline = run_cell()
        rows.append({'param': 'baseline', 'delta': '0%', 'value': '—', **baseline})
        print(f'  seq={baseline["seq_mean_time"]:.2f}±{baseline["seq_std_time"]:.2f}s  '
              f'par={baseline["par_mean_time"]:.2f}±{baseline["par_std_time"]:.2f}s  '
              f'speedup={baseline["speedup"]:.2f}x  '
              f'L={baseline["seq_mean_length"]:.0f}\n')

        # 2. ±10% per parameter
        for param in BASELINE:
            for direction, factor in [('-10%', 1 - DELTA), ('+10%', 1 + DELTA)]:
                overrides = dict(BASELINE)
                overrides[param] = round(BASELINE[param] * factor, 6)

                print(f'=== {param} {direction} (val={overrides[param]}) ===')
                with patched_constants(overrides):
                    result = run_cell()
                rows.append({'param': param, 'delta': direction,
                             'value': overrides[param], **result})
                print(f'  ΔT_seq={_pct(result["seq_mean_time"], baseline["seq_mean_time"])}  '
                      f'ΔT_par={_pct(result["par_mean_time"], baseline["par_mean_time"])}  '
                      f'ΔS={_pct(result["speedup"], baseline["speedup"])}  '
                      f'ΔL={_pct(result["seq_mean_length"], baseline["seq_mean_length"])}\n')

    finally:
        if rows and baseline is not None:
            _write_csv(rows, baseline)
            print(f'\nГотово. → {OUT_CSV}')
        BACKUP_PATH.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
