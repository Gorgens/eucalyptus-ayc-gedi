# -*- coding: utf-8 -*-
"""
Figuras de mapa e tabelas LaTeX do manuscrito de AYC.

Entradas (geradas por resumo_ayc_estados.py e
modelo_relatorio.py):
  resultados/mosaico_reduzido/mosaicos_reduzidos.npz
  resultados/tabelas/ayc_estados.csv
  resultados/tabelas/rf_cv_metricas.csv
  resultados/shape-estados/BR_UF_2022.shp
  resultados/final_df_pot_geo.csv (pontos de fronteira com coordenadas)

Saidas:
  figuras/fig_area_estudo.png      plantios (MapBiomas 2024) e estados
  figuras/fig_ayc_mapas.png        AYC, incerteza total e extrapolacao
  resultados/tabelas/tab_ayc_estados.tex
  resultados/tabelas/tab_rf_cv.tex
"""

import os

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'resultados')
FIG = os.path.join(ROOT, 'figuras')
TAB = os.path.join(RES, 'tabelas')
DPI = 600

STATES = ['MA', 'TO', 'PI', 'BA', 'MG', 'MS']
NAMES = {'MA': 'Maranhão', 'TO': 'Tocantins', 'PI': 'Piauí', 'BA': 'Bahia',
         'MG': 'Minas Gerais', 'MS': 'Mato Grosso do Sul', 'ALL': 'All six states'}

GREEN = LinearSegmentedColormap.from_list('green_seq', [
    '#f2f0c9', '#c9e3a3', '#8fc97f', '#4fa66a', '#26805c', '#135c4c', '#0b3b33'])
BLUE = LinearSegmentedColormap.from_list('blue_seq', [
    '#e8f1fc', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])
ORANGE = LinearSegmentedColormap.from_list('orange_seq', [
    '#fdf0e2', '#f9c891', '#f29a4a', '#d8661f', '#a8440f', '#6e2a08'])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e',
                     'ytick.color': '#52514e'})


def load():
    z = np.load(os.path.join(RES, 'mosaico_reduzido', 'mosaicos_reduzidos.npz'))
    states = gpd.read_file(os.path.join(RES, 'shape-estados', 'BR_UF_2022.shp')).to_crs('EPSG:4326')
    states['SIGLA_UF'] = states['SIGLA_UF'].str.strip()
    return z, states


def frame(ax, states, bounds):
    left, bottom, right, top = bounds
    others = states[~states['SIGLA_UF'].isin(STATES)]
    others.plot(ax=ax, color='#efeeea', edgecolor='#c9c7c1', linewidth=0.3, zorder=0)
    states[states['SIGLA_UF'].isin(STATES)].boundary.plot(ax=ax, color='#3a3936', linewidth=0.5, zorder=3)
    ax.set_xlim(left - 0.5, right + 0.5)
    ax.set_ylim(bottom - 0.5, top + 0.5)
    ax.set_aspect('equal')
    ax.set_facecolor('#ffffff')
    ax.tick_params(labelsize=6.5, length=2)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.0f}°W'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.0f}°S' if v < 0 else f'{v:.0f}°N'))


def label_states(ax, states):
    for _, r in states[states['SIGLA_UF'].isin(STATES)].iterrows():
        p = r.geometry.representative_point()
        ax.text(p.x, p.y, r['SIGLA_UF'], fontsize=7, ha='center', va='center',
                color='#0b0b0b', zorder=4,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))


def fig_study_area(z, states):
    b = z['bounds']
    count = z['ayc_plantation_count'].astype(float)
    res_m = float(z['res'][0]) * 111.32  # km aprox.
    dens = np.where(count > 0, count * 0.09 / (res_m ** 2 * 100) * 100, np.nan)  # % da celula
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    frame(ax, states, b)
    im = ax.imshow(dens, extent=(b[0], b[2], b[1], b[3]), origin='upper', cmap=GREEN,
                   norm=LogNorm(vmin=0.1, vmax=100), interpolation='nearest', zorder=2)
    geo = pd.read_csv(os.path.join(RES, 'final_df_pot_geo.csv'), encoding='utf-8-sig')
    ax.scatter(geo['lon'], geo['lat'], s=4, marker='o', facecolors='none', edgecolors='#c2255c',
               linewidths=0.45, zorder=5, label=f'Boundary points (n = {len(geo):,} pixels)')
    ax.legend(loc='upper left', fontsize=6.5, frameon=False, handletextpad=0.3)
    label_states(ax, states)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.045, pad=0.07)
    cb.set_label('Forest plantation cover in each ~1 km cell (%, MapBiomas 2024)', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_area_estudo.png'), dpi=DPI)
    plt.close(fig)


def fig_maps(z, states):
    b = z['bounds']
    ext = (b[0], b[2], b[1], b[3])
    panels = [
        ('ayc_eligible', '(a) Attainable yield capacity', 'Canopy height (m)', GREEN, None),
        ('unc_eligible', '(b) Total prediction uncertainty', 'σ$_{total}$ (m)', BLUE, None),
        ('ext_eligible', '(c) Extrapolation indicator', 'Covariates outside training range (%)', ORANGE, (0, 18.2)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6))
    for ax, (key, title, unit, cmap, lim) in zip(axes, panels):
        d = z[key]
        v = d[np.isfinite(d)]
        vmin, vmax = lim if lim else (np.percentile(v, 1), np.percentile(v, 99))
        frame(ax, states, b)
        im = ax.imshow(d, extent=ext, origin='upper', cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest', zorder=2)
        ax.set_title(title, loc='left', fontsize=9)
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.045, pad=0.08)
        cb.set_label(unit, fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        cb.outline.set_visible(False)
    label_states(axes[0], states)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_ayc_mapas.png'), dpi=DPI)
    plt.close(fig)


def tables():
    df = pd.read_csv(os.path.join(TAB, 'ayc_estados.csv'))
    geo = pd.read_csv(os.path.join(RES, 'final_df_pot_geo.csv'), encoding='utf-8-sig')
    bp = geo.groupby('SIGLA_UF')['n_ocorrencias_fronteira'].sum()
    bp['ALL'] = bp.sum()
    bpx = geo['SIGLA_UF'].value_counts()
    bpx['ALL'] = len(geo)
    pd.DataFrame({'boundary_points': bp, 'unique_pixels': bpx}).to_csv(
        os.path.join(TAB, 'pontos_fronteira_estados.csv'), index_label='state')
    lines = [r'\begin{tabular}{lrrrrrr}', r'\hline',
             r'State & Area (Mha) & Boundary points & AYC (m) & $\sigma_{\mathrm{total}}$ (m) & Rel. unc. (\%) & Extrap. pixels (\%) \\',
             r'\hline']
    for mask, head in [('eligible', 'Land eligible for silviculture'), ('plantation', 'Current forest plantations (MapBiomas 2024)')]:
        lines.append(r'\multicolumn{7}{l}{\textit{' + head + r'}} \\')
        d = df[df['mask'] == mask].set_index('state')
        for s in STATES + ['ALL']:
            if s not in d.index:
                continue
            r = d.loc[s]
            name = NAMES[s] if s != 'ALL' else r'\textbf{' + NAMES[s] + '}'
            npts = f"{int(bp.get(s, 0)):,}" if mask == 'plantation' else '--'
            lines.append(f"{name} & {r.area_Mha:.2f} & {npts} & {r.ayc_mean_m:.1f} $\\pm$ {r.ayc_sd_m:.1f} & "
                         f"{r.unc_mean_m:.1f} $\\pm$ {r.unc_sd_m:.1f} & {r.unc_rel_pct:.1f} & "
                         f"{r.pct_pixels_extrapolating:.1f} \\\\")
    lines += [r'\hline', r'\end{tabular}']
    open(os.path.join(TAB, 'tab_ayc_estados.tex'), 'w', encoding='utf8').write('\n'.join(lines) + '\n')

    cv = pd.read_csv(os.path.join(TAB, 'rf_cv_metricas.csv'))
    names = {'RMSE': 'RMSE (m)', 'MAE': 'MAE (m)', 'Bias (pred - obs)': 'Bias, predicted $-$ observed (m)',
             'R2': 'R$^2$', 'Underestimation rate (pred < obs)': r'Underestimation rate (\%)',
             'Relative RMSE (RMSE / mean training height)': r'Relative RMSE (\%)'}
    lines = [r'\begin{tabular}{lrr}', r'\hline',
             r'Metric & Mean $\pm$ SD among folds & Pooled out-of-fold \\', r'\hline']
    for _, r in cv.iterrows():
        fmt = '{:.3f}' if r.metric == 'R2' else '{:.2f}' if r.unit == 'm' else '{:.1f}'
        lines.append(f"{names[r.metric]} & {fmt.format(r['mean'])} $\\pm$ {fmt.format(r['sd'])} & {fmt.format(r['pooled'])} \\\\")
    lines += [r'\hline', r'\end{tabular}']
    open(os.path.join(TAB, 'tab_rf_cv.tex'), 'w', encoding='utf8').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    z, states = load()
    fig_study_area(z, states)
    fig_maps(z, states)
    tables()
    print('ok')
