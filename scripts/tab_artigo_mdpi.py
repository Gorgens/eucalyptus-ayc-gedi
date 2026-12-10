# -*- coding: utf-8 -*-
"""
Tabelas LaTeX do manuscrito de AYC no padrao MDPI (booktabs + tabularx),
para a v3 (Forests). Os numeros sao os mesmos de fig_artigo_v3.py.

Entradas:
  resultados/tabelas/ayc_estados.csv
  resultados/tabelas/rf_cv_metricas.csv
  resultados/final_df_pot_geo.csv
Saidas:
  v3/tabelas/tab_rf_cv.tex
  v3/tabelas/tab_ayc_estados.tex
"""

import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TAB = os.path.join(ROOT, 'resultados', 'tabelas')
OUT = os.path.join(ROOT, 'v3', 'tabelas')
GEO = os.path.join(ROOT, 'resultados', 'final_df_pot_geo.csv')
STATES = ['MA', 'TO', 'PI', 'BA', 'MG', 'MS']
NAMES = {'MA': 'Maranhão', 'TO': 'Tocantins', 'PI': 'Piauí', 'BA': 'Bahia',
         'MG': 'Minas Gerais', 'MS': 'Mato Grosso do Sul', 'ALL': 'All six states'}


def tab_states():
    df = pd.read_csv(os.path.join(TAB, 'ayc_estados.csv'))
    geo = pd.read_csv(GEO, encoding='utf-8-sig')
    bp = geo.groupby('SIGLA_UF')['n_ocorrencias_fronteira'].sum()
    bp['ALL'] = bp.sum()
    L = [r'\begin{tabularx}{\fulllength}{lCCCCCC}', r'\toprule',
         r'\textbf{State} & \textbf{Area (Mha)} & \textbf{Boundary Points} & \textbf{AYC (m)} & '
         r'\boldmath$\sigma_{\mathrm{total}}$\unboldmath\ \textbf{(m)} & \textbf{Rel. Unc. (\%)} & '
         r'\textbf{Extrap. Pixels (\%)} \\', r'\midrule']
    blocks = [('eligible', 'Land eligible for silviculture'),
              ('plantation', 'Current forest plantations (MapBiomas 2024)')]
    for i, (mask, head) in enumerate(blocks):
        if i:
            L.append(r'\midrule')
        L.append(r'\multicolumn{7}{l}{\textit{' + head + r'}} \\')
        d = df[df['mask'] == mask].set_index('state')
        for s in STATES + ['ALL']:
            r = d.loc[s]
            npts = f"{int(bp.get(s, 0)):,}" if mask == 'plantation' else '--'
            L.append(f"{NAMES[s]} & {r.area_Mha:.2f} & {npts} & {r.ayc_mean_m:.1f} $\\pm$ {r.ayc_sd_m:.1f} & "
                     f"{r.unc_mean_m:.1f} $\\pm$ {r.unc_sd_m:.1f} & {r.unc_rel_pct:.1f} & "
                     f"{r.pct_pixels_extrapolating:.1f} \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(OUT, 'tab_ayc_estados.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')


def tab_cv():
    cv = pd.read_csv(os.path.join(TAB, 'rf_cv_metricas.csv'))
    names = {'RMSE': 'RMSE (m)', 'MAE': 'MAE (m)', 'Bias (pred - obs)': 'Bias, predicted $-$ observed (m)',
             'R2': 'R$^2$', 'Underestimation rate (pred < obs)': r'Underestimation rate (\%)',
             'Relative RMSE (RMSE / mean training height)': r'Relative RMSE (\%)'}
    L = [r'\begin{tabularx}{\textwidth}{LCC}', r'\toprule',
         r'\textbf{Metric} & \textbf{Mean $\pm$ SD among Folds} & \textbf{Pooled Out-of-Fold} \\', r'\midrule']
    for _, r in cv.iterrows():
        fmt = '{:.3f}' if r.metric == 'R2' else '{:.2f}' if r.unit == 'm' else '{:.1f}'
        L.append(f"{names[r.metric]} & {fmt.format(r['mean'])} $\\pm$ {fmt.format(r['sd'])} & "
                 f"{fmt.format(r['pooled'])} \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(OUT, 'tab_rf_cv.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    tab_states()
    tab_cv()
    print('ok')
