from itertools import cycle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA

from src.defaults import N, GAIN
from src.utils import rate_ordered_by_phase, pca, imaginary, get_projection, calculate_overlap

"""Set default settings"""
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Times'],
    'axes.linewidth': 1.0,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 60,
})

cmap = plt.get_cmap("magma")
# Define the fraction of the colormap to use (e.g. middle 40%)
cmap_min, cmap_max = 0, 1.5

step = 11
num_lines = len(range(0, N, step))

# Sample colors from the restricted portion of the colormap
colors = [cmap(cmap_min + (cmap_max - cmap_min) * i / (num_lines - 1))
        for i in range(num_lines)]

"""Plotting some of Figure 2"""
def figure_2(model):
    fig_width = 8
    nrows = 3
    height_ratios = [6, 2, 4]
    fig_height = sum(height_ratios)

    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = GridSpec(nrows, 1, height_ratios=height_ratios, hspace=0.35)

    N, T = model.params.N, model.params.steps
    T_new = T
    T_start = 0
    time_steps = np.linspace(0, T / 1000, T)

    ax0 = fig.add_subplot(gs[0])
    step = max(1, N // 5)
    for idx in range(0, N, step):
        ax0.plot(time_steps[T_start:T_new], model.R.T[idx, T_start:T_new], lw=1)

    ax1 = fig.add_subplot(gs[1])

    im = ax1.imshow(
        rate_ordered_by_phase(model),
        vmin=model.R.T[:, T_start:T_new].min(), vmax=model.R.T[:, T_start:T_new].max(),
        cmap='plasma', aspect='auto', origin='upper',
        extent=[time_steps[T_start], time_steps[-1], N, 0]
    )
    ax1.set(ylabel='Neuron index', yticks=[0, N], yticklabels=['1', f'{N}'])

    cbar = fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02)
    cbar.set_label('Rate (Hz)', rotation=90, labelpad=8)

    PCs, projected, _ = pca(model.R.T[:, model.params.stim_start: model.params.stim_stop])
    ax2 = fig.add_subplot(gs[2])
    ax2.plot(projected[0], -projected[1], lw=1, color='k')
    ax2.set(xlabel='PC1 projection', ylabel='PC2 projection', aspect='equal')
    ax2.set_box_aspect(1)
    ax2.spines[['top', 'right']].set_visible(False)

    ax1.set_xlabel('Time (s)')
    plt.show()


def _rate_limits(results):
    mins = [model.R.min() for model in results]
    maxs = [model.R.max() for model in results]
    return min(mins), max(maxs)


"""Plotting some of Figure 3"""
def figure_3(results):
    fig = plt.figure(figsize=(10, 8))
    gs = GridSpec(nrows=3, ncols=2, width_ratios=[4, 3], hspace=0.35, wspace=0.25)

    heat_axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    pca_ax = fig.add_subplot(gs[:, 1])
    pca_ax.set_box_aspect(1)
    pca_ax.set_aspect("equal")

    vmin, vmax = _rate_limits(results)

    for ax, model in zip(heat_axes, results):
        N, T = model.params.N, model.params.steps
        time_steps = np.linspace(0, T / 1000, T)

        im = ax.imshow(rate_ordered_by_phase(model), vmin=vmin, vmax=vmax, cmap='plasma', aspect='auto', origin='upper', extent=[time_steps[0], time_steps[-1], N, 0])
        ax.set(ylabel='Neuron index', yticks=[0, N], yticklabels=['1', f'{N}'])
        ax.label_outer()

    cbar = fig.colorbar(im, ax=heat_axes, location='bottom', fraction=0.05, pad=0.07, aspect=30)
    cbar.set_label('Rate (Hz)')

    heat_axes[-1].set_xlabel('Time (s)')

    colours = cycle(plt.cm.tab10.colors)
    start, stop = (3000, 8000)
    for model, colour in zip(results, colours):
        _, scores, _ = pca(model.R.T)
        pca_ax.plot(scores[0, start:stop], scores[1, start:stop], lw=1, color=colour, alpha=0.8)

    pca_ax.set(xlabel='PC1 projection', ylabel='PC2 projection', title='Population trajectory (PCA)')
    pca_ax.spines[['top', 'right']].set_visible(False)

    plt.show()


def figure_4_a(res):
    plt.figure(figsize=(4, 3))
    plt.fill_between(np.arange(N), res, color='.5', lw=2)
    plt.plot(np.zeros(N), 'k--', lw=1)
    plt.xlabel('Sorted neurons')
    plt.ylabel('Modulation capacity')
    plt.tight_layout()
    plt.show()


"""Plotting some of Figure 4"""
def figure_4_b(results, components):
    vmin = min(model.R.min() for model in results)
    vmax = max(model.R.max() for model in results)

    fig_height = 10
    fig = plt.figure(figsize=(10, fig_height))
    gs = GridSpec(nrows=3, ncols=2, width_ratios=[1, 1.3], hspace=0.5, wspace=0.25)

    for idx, model in enumerate(results):
        N = model.params.N

        ax_pca = fig.add_subplot(gs[idx, 0])
        scores = components.T @ model.R.T
        ax_pca.plot(scores[0], scores[1], lw=1, color='k')
        ax_pca.set(xlabel='PC1', ylabel='PC2' if idx == 0 else None, aspect='equal')
        ax_pca.spines[['top', 'right']].set_visible(False)

        ax_heat = fig.add_subplot(gs[idx, 1])
        im = ax_heat.imshow(rate_ordered_by_phase(model), vmin=vmin, vmax=vmax, cmap='plasma', aspect='auto', origin='upper')
        ax_heat.set(yticks=[0, N - 1], yticklabels=['1', f'{N}'], xticks=[], xlabel='')

    cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax).set_label('Rate (Hz)')
    plt.show()


def speed_brake_cell_visual(W, idx, size):
    base_gain = GAIN * np.ones(size)
    pert_gain = GAIN * np.ones(size)
    pert_gain[idx[-1]] += 1
    ot_gain = GAIN * np.ones(size)
    ot_gain[idx[0]] += 1

    lam0 = np.linalg.eigvals(np.diag(base_gain) @ W)
    lam1 = np.linalg.eigvals(np.diag(pert_gain) @ W)
    lam2 = np.linalg.eigvals(np.diag(ot_gain) @ W)
    k1 = lam1.real.argmax()
    k2 = lam2.real.argmax()
    lam1 = lam1[k1]
    lam2 = lam2[k2]
    plt.figure()
    plt.scatter(lam0.real, lam0.imag, s=10)
    plt.scatter(lam1.real, lam1.imag, c="blue", s=8)
    plt.scatter(lam2.real, lam2.imag, c="red", s=8)
    plt.axvline(x=1.0, linestyle='--')
    plt.xlabel('Real lam')
    plt.ylabel('Imag lam')
    plt.axis('equal')
    plt.tight_layout()
    plt.show()
