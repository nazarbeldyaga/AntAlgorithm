"""Візуалізація бенчмарків CVRP-ACO. Читає 3 CSV і генерує 6 графіків."""
import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


SEQ_CSV = 'benchmark_sequential_cvrp.csv'
PAR_CSV = 'benchmark_parallel_cvrp.csv'
PAIR_CSV = 'benchmark_pair_cvrp.csv'


def _load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _setup(ax, x_label, y_label, title=None):
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13, pad=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _save(fig, save_to):
    fig.tight_layout()
    fig.savefig(save_to, dpi=150, bbox_inches='tight')
    print(f'Збережено → {save_to}')
    plt.close(fig)


# ===================== 1. Час послідовного від n_customers =====================
def plot_sequential_time(seq_rows, save_to):
    """Час seq vs n. Усереднюємо по n_islands (час від p майже не залежить),
    тінь = std між різними n_islands."""
    by_n = defaultdict(list)
    for row in seq_rows:
        by_n[int(row['n_customers'])].append(float(row['mean_time_sec']))

    n_values = sorted(by_n.keys())
    means = np.array([np.mean(by_n[n]) for n in n_values])
    stds = np.array([np.std(by_n[n]) for n in n_values])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.fill_between(n_values, means - stds, means + stds,
                    color='steelblue', alpha=0.2, edgecolor='none')
    ax.plot(n_values, means, '-o', color='steelblue',
            linewidth=2.0, markersize=7)
    _setup(ax, 'Кількість клієнтів, n', 'Час прогону, с',
           'Час послідовного ACO для CVRP')
    ax.set_xticks(n_values)
    _save(fig, save_to)


# ===================== 2. Час паралельного від n_customers =====================
def plot_parallel_time(par_rows, save_to):
    """Час par vs n, окрема крива для кожного n_workers."""
    by_p = defaultdict(dict)  # {n_workers: {n_customers: time}}
    for row in par_rows:
        p = int(row['n_workers'])
        n = int(row['n_customers'])
        by_p[p][n] = float(row['mean_time_sec'])

    fig, ax = plt.subplots(figsize=(10, 6.5))
    p_values = sorted(by_p.keys())
    cmap = plt.cm.viridis

    for i, p in enumerate(p_values):
        n_values = sorted(by_p[p].keys())
        times = [by_p[p][n] for n in n_values]
        color = cmap(i / max(1, len(p_values) - 1))
        ax.plot(n_values, times, '-o', color=color,
                linewidth=1.8, markersize=6,
                label=f'p = {p}')

    _setup(ax, 'Кількість клієнтів, n', 'Час прогону, с',
           'Час паралельного ACO залежно від кількості воркерів')
    ax.set_xticks(sorted({int(r['n_customers']) for r in par_rows}))
    ax.legend(frameon=False, fontsize=10, loc='upper left',
              title='Воркерів', title_fontsize=10)
    _save(fig, save_to)


# ===================== 3. Speedup vs n_workers (ключовий графік) =====================
def plot_speedup(pair_rows, save_to):
    """Speedup S(p) = T_seq/T_par, окрема крива для кожного n_customers.
    Сіра пунктирна — ідеальний лінійний speedup y=x."""
    by_n = defaultdict(dict)  # {n_customers: {parallelism: speedup}}
    for row in pair_rows:
        n = int(row['n_customers'])
        p = int(row['parallelism'])
        by_n[n][p] = float(row['speedup'])

    fig, ax = plt.subplots(figsize=(10, 6.5))
    n_values = sorted(by_n.keys())
    cmap = plt.cm.plasma

    for i, n in enumerate(n_values):
        p_values = sorted(by_n[n].keys())
        speeds = [by_n[n][p] for p in p_values]
        color = cmap(i / max(1, len(n_values) - 1) * 0.85)
        ax.plot(p_values, speeds, '-o', color=color,
                linewidth=1.8, markersize=6,
                label=f'n = {n}')

    p_max = max(int(r['parallelism']) for r in pair_rows)
    ax.plot([1, p_max], [1, p_max], '--', color='gray',
            linewidth=1.3, alpha=0.7,
            label='Ідеальний (S = p)')

    _setup(ax, 'Кількість воркерів, p', 'Speedup, S(p) = T_seq / T_par',
           'Прискорення паралельного ACO відносно послідовного')
    ax.set_xticks(sorted({int(r['parallelism']) for r in pair_rows}))
    ax.legend(frameon=False, fontsize=10, loc='upper left',
              title='Розмір задачі', title_fontsize=10)
    _save(fig, save_to)


# ===================== 4. Efficiency vs n_workers =====================
def plot_efficiency(pair_rows, save_to):
    by_n = defaultdict(dict)
    for row in pair_rows:
        n = int(row['n_customers'])
        p = int(row['parallelism'])
        by_n[n][p] = float(row['speedup']) / p

    fig, ax = plt.subplots(figsize=(10, 6.5))
    n_values = sorted(by_n.keys())
    cmap = plt.cm.plasma

    for i, n in enumerate(n_values):
        p_values = sorted(by_n[n].keys())
        effs = [by_n[n][p] for p in p_values]
        color = cmap(i / max(1, len(n_values) - 1) * 0.85)
        ax.plot(p_values, effs, '-o', color=color,
                linewidth=1.8, markersize=6,
                label=f'n = {n}')

    ax.axhline(y=1.0, color='gray', linewidth=1.3, alpha=0.7,
               linestyle='--', label='Ідеальна (E = 1)')

    _setup(ax, 'Кількість воркерів, p', 'Ефективність, E(p) = S(p) / p',
           'Ефективність паралельного ACO')
    ax.set_xticks(sorted({int(r['parallelism']) for r in pair_rows}))
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=10, loc='upper right',
              title='Розмір задачі', title_fontsize=10)
    _save(fig, save_to)


# ===================== 5. Якість розв'язку від n_customers =====================
def plot_length(seq_rows, par_rows, save_to):
    """Довжина найкращого розв'язку. Усереднення по всіх parallelism levels.
    Тінь = std розкид між різними p."""
    seq_by_n, par_by_n = defaultdict(list), defaultdict(list)
    for row in seq_rows:
        seq_by_n[int(row['n_customers'])].append(float(row['mean_length']))
    for row in par_rows:
        par_by_n[int(row['n_customers'])].append(float(row['mean_length']))

    n_values = sorted(seq_by_n.keys())
    seq_m = np.array([np.mean(seq_by_n[n]) for n in n_values])
    seq_s = np.array([np.std(seq_by_n[n]) for n in n_values])
    par_m = np.array([np.mean(par_by_n[n]) for n in n_values])
    par_s = np.array([np.std(par_by_n[n]) for n in n_values])

    fig, ax = plt.subplots(figsize=(10, 6.5))

    ax.fill_between(n_values, seq_m - seq_s, seq_m + seq_s,
                    color='steelblue', alpha=0.2, edgecolor='none')
    ax.plot(n_values, seq_m, '-o', color='steelblue',
            linewidth=2.0, markersize=7, label='Послідовний')

    ax.fill_between(n_values, par_m - par_s, par_m + par_s,
                    color='darkorange', alpha=0.2, edgecolor='none')
    ax.plot(n_values, par_m, '-s', color='darkorange',
            linewidth=2.0, markersize=7, label='Паралельний')

    _setup(ax, 'Кількість клієнтів, n', 'Довжина найкращого розв\'язку',
           'Якість розв\'язку залежно від розміру задачі')
    ax.set_xticks(n_values)
    ax.legend(frameon=False, fontsize=11, loc='upper left')
    _save(fig, save_to)


# ===================== 6. Speedup vs n_customers (альтернативний вид) =====================
def plot_speedup_vs_n(pair_rows, save_to):
    """Як змінюється speedup при збільшенні задачі — для кожного фіксованого p."""
    by_p = defaultdict(dict)
    for row in pair_rows:
        n = int(row['n_customers'])
        p = int(row['parallelism'])
        by_p[p][n] = float(row['speedup'])

    fig, ax = plt.subplots(figsize=(10, 6.5))
    p_values = sorted(by_p.keys())
    cmap = plt.cm.viridis

    for i, p in enumerate(p_values):
        n_values = sorted(by_p[p].keys())
        speeds = [by_p[p][n] for n in n_values]
        color = cmap(i / max(1, len(p_values) - 1))
        ax.plot(n_values, speeds, '-o', color=color,
                linewidth=1.8, markersize=6,
                label=f'p = {p}')

    _setup(ax, 'Кількість клієнтів, n', 'Speedup, S(p)',
           'Speedup залежно від розміру задачі')
    ax.set_xticks(sorted({int(r['n_customers']) for r in pair_rows}))
    ax.legend(frameon=False, fontsize=10, loc='upper left',
              title='Воркерів', title_fontsize=10)
    _save(fig, save_to)


if __name__ == '__main__':
    seq_rows = _load(SEQ_CSV)
    par_rows = _load(PAR_CSV)
    pair_rows = _load(PAIR_CSV)

    plot_sequential_time(seq_rows, save_to='plot_1_sequential_time.png')
    plot_parallel_time(par_rows, save_to='plot_2_parallel_time.png')
    plot_speedup(pair_rows, save_to='plot_3_speedup.png')
    plot_efficiency(pair_rows, save_to='plot_4_efficiency.png')
    plot_length(seq_rows, par_rows, save_to='plot_5_length.png')
    plot_speedup_vs_n(pair_rows, save_to='plot_6_speedup_vs_n.png')

    print('\nГотово. 6 графіків.')
