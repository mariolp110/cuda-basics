"""Reads the CSV lines printed by the programs (results/*.txt) and draws one chart per experiment."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parent.parent / 'results'


def ler(nome):
    linhas = [l.strip()[4:] for l in (PASTA / f'{nome}.txt').read_text().splitlines() if l.startswith('CSV,')]
    cab = linhas[0].split(',')
    return [dict(zip(cab, l.split(','))) for l in linhas[1:]]


def vector_add():
    d = ler('vector_add')
    n = [int(r['n']) for r in d]
    plt.figure(figsize=(7, 4))
    plt.plot(n, [float(r['cpu_ms']) for r in d], 'o-', label='CPU')
    plt.plot(n, [float(r['kernel_ms']) for r in d], 'o-', label='GPU kernel only')
    plt.plot(n, [float(r['h2d_ms']) + float(r['kernel_ms']) + float(r['d2h_ms']) for r in d], 'o-',
             label='GPU kernel + copies')
    plt.xscale('log', base=2); plt.yscale('log')
    plt.xlabel('vector size (elements)'); plt.ylabel('time (ms)'); plt.title('Vector addition')
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(PASTA / 'vector_add.png', dpi=150)


def reduction():
    d = ler('reduction')
    plt.figure(figsize=(7, 4))
    for k in sorted({r['kernel'] for r in d}):
        rs = [r for r in d if r['kernel'] == k]
        plt.plot([int(r['n']) for r in rs], [float(r['gb_per_s']) for r in rs], 'o-', label=k)
    plt.xscale('log', base=2)
    plt.xlabel('vector size (elements)'); plt.ylabel('GB/s (higher is better)'); plt.title('Reduction (sum)')
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(PASTA / 'reduction.png', dpi=150)


def matmul():
    d = ler('matmul')
    plt.figure(figsize=(7, 4))
    for k in ['cpu', 'naive', 'tiled', 'cublas']:
        rs = [r for r in d if r['kernel'] == k]
        if rs:
            plt.plot([int(r['n']) for r in rs], [float(r['gflops']) for r in rs], 'o-', label=k)
    plt.xscale('log', base=2); plt.yscale('log')
    plt.xlabel('matrix size n (n x n)'); plt.ylabel('GFLOP/s (higher is better)'); plt.title('Matrix multiplication')
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(PASTA / 'matmul.png', dpi=150)


if __name__ == '__main__':
    for nome, f in [('vector_add', vector_add), ('reduction', reduction), ('matmul', matmul)]:
        if (PASTA / f'{nome}.txt').exists():
            f()
            print(f'results/{nome}.png')
        else:
            print(f'(no results/{nome}.txt yet)')
