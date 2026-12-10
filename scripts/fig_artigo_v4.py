# -*- coding: utf-8 -*-
"""
Figuras e tabelas da v4 do manuscrito (cenario B: fronteira sem as linhas com
declividade > 15 graus e RH98 > 55 m; RF com as 11 covariaveis da v3).

Reaproveita as funcoes dos scripts da v3, apontando para as entradas do
cenario B (resultados/cenario_b/) e para as saidas da v4 (v4/figuras,
v4/tabelas). Nada da v3 e alterado.

Requer (gerados por modelo_cenario_b.py e
resumo_populacao.py):
  resultados/cenario_b/modelo_rf_cenario_b.pkl
  resultados/cenario_b/fronteira_filtrada.csv
  resultados/cenario_b/tabelas/{rf_cv_metricas, rf_importancia_cv, ayc_estados_cenario_b}.csv
  resultados/cenario_b/mosaicos_reduzidos_cenario_b.npz
  resultados/cenario_b/populacao_gedi.csv.gz

Saidas:
  v4/figuras/fig_area_estudo.png
  v4/figuras/fig_fronteiras_variaveis.png      (novo: painel das fronteiras)
  v4/figuras/fig_rf_importancia.png
  v4/figuras/fig_shap_resumo.png               (SHAP: importancia e beeswarm)
  v4/figuras/fig_shap_dependencia.png          (SHAP: dependencia por variavel;
                                                substitui a dependencia parcial)
  v4/figuras/fig_ayc_mapas.png
  v4/tabelas/tab_rf_cv.tex, tab_ayc_estados.tex
  resultados/cenario_b/final_df_pot_geo.csv    (pixels unicos da fronteira B)
  resultados/cenario_b/tabelas/ayc_estados.csv, rf_importancia.csv,
      rf_modelo_resumo.csv, fronteira_por_variavel.csv,
      shap_valores.csv, shap_importancia.csv, shap_resumo_AT.csv

Uso (da raiz do projeto): .venv/bin/python scripts/fig_artigo_v4.py
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modelo_cenario_b as cb          # noqa: E402
import fig_artigo_v3 as figs           # noqa: E402
import modelo_relatorio as rep       # noqa: E402
import tab_artigo_mdpi as tabs       # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..'))
RES = os.path.join(ROOT, 'resultados')
B = os.path.join(RES, 'cenario_b')
BTAB = os.path.join(B, 'tabelas')
V4 = os.path.join(ROOT, 'v4')
FIG = os.path.join(V4, 'figuras')
TAB = os.path.join(V4, 'tabelas')
GEO_B = os.path.join(B, 'final_df_pot_geo.csv')
DPI = 600

# fronteira (mesmos parametros de modelo_fronteira_geo.py)
COV = ['AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
NBINS, SIGMA, TOP_N = 20, 3, 10
CUMULATIVE = {'AP': ('AP', 500), 'AT': ('AT', 100), 'WC': ('WC', 10)}


# ------------------------------------------------------------ entradas B
def prepare_inputs():
    geo = pd.read_csv(os.path.join(RES, 'final_df_pot_geo.csv'), encoding='utf-8-sig')
    geo[~cb.removal_mask(geo)].to_csv(GEO_B, index=False, encoding='utf-8-sig')
    s = pd.read_csv(os.path.join(BTAB, 'ayc_estados_cenario_b.csv'))
    s.to_csv(os.path.join(BTAB, 'ayc_estados.csv'), index=False, float_format='%.4f')
    zb = dict(np.load(os.path.join(B, 'mosaicos_reduzidos_cenario_b.npz')))
    zv3 = np.load(os.path.join(RES, 'mosaico_reduzido', 'mosaicos_reduzidos.npz'))
    assert np.allclose(zb['bounds'], zv3['bounds'])
    zb['ayc_plantation_count'] = zv3['ayc_plantation_count']   # cobertura de plantio (independe do modelo)
    zb['res'] = zv3['res']
    return zb


# ------------------------------------------------------------ painel das fronteiras
def frontier_by_variable(pop):
    """Refaz a selecao da fronteira por covariavel (com os filtros cumulativos
    da v3) e marca as linhas removidas no cenario B."""
    cur = pop
    sel, popv, edges = [], {}, {}
    for v in COV:
        if v in CUMULATIVE:
            c, thr = CUMULATIVE[v]
            cur = cur[cur[c] >= thr]
        bins = np.linspace(cur[v].min() - 0.1, cur[v].max(), NBINS + 1)
        popv[v], edges[v] = cur[[v, 'GEDI']], bins
        for b in range(NBINS):
            d = cur[(cur[v] > bins[b]) & (cur[v] <= bins[b + 1])]
            if d.empty:
                continue
            d = d[d['GEDI'] <= d['GEDI'].mean() + SIGMA * d['GEDI'].std()]
            t = d.sort_values('GEDI').tail(TOP_N).copy()
            t['var_fronteira'], t['bin'] = v, b
            sel.append(t)
    f = pd.concat(sel, ignore_index=True)
    f['removido_B'] = cb.removal_mask(f)
    return f, popv, edges


def fig_frontier_panel(pop):
    f, popv, edges = frontier_by_variable(pop)
    v3 = pd.read_csv(os.path.join(RES, 'final_df_pot.csv'))
    print(f'fronteira refeita: {len(f)} linhas (v3: {len(v3)}); removidas em B: {f.removido_B.sum()}')
    assert len(f) == len(v3), 'a fronteira refeita nao reproduz a v3'
    f.drop(columns=['MASK']).to_csv(os.path.join(BTAB, 'fronteira_por_variavel.csv'), index=False)

    # paineis em ordem decrescente de importancia SHAP (media de |SHAP|)
    imp = pd.read_csv(os.path.join(BTAB, 'shap_importancia.csv')).set_index('variable')['mean_abs_shap_m']
    order = list(imp.sort_values(ascending=False).index)
    keep_c = '#135c4c'
    fig, axes = plt.subplots(4, 3, figsize=(7.5, 9.6), sharey=True)
    axes = axes.ravel()
    for k, v in enumerate(order):
        ax = axes[k]
        sc = rep.SCALE.get(v, 1)
        p = popv[v]
        hb = ax.hexbin(p[v] / sc, p['GEDI'] / 100, gridsize=55, bins='log', mincnt=1,
                       cmap='Greys', linewidths=0, rasterized=True, vmin=1, vmax=3e4)
        fv = f[f.var_fronteira == v]
        kp = fv[~fv.removido_B]  # apenas os pontos de fronteira usados no modelo
        ax.scatter(kp[v] / sc, kp.GEDI / 100, s=4, color=keep_c, edgecolors='none', zorder=3)
        ax.set_xlabel(rep.LABELS[v], fontsize=7.5)
        ax.set_title(f'({chr(97 + k)}) {v}: {len(kp)} points',
                     loc='left', fontsize=7.5, color='#52514e')
        ax.tick_params(labelsize=6.5)
        if k % 3 == 0:
            ax.set_ylabel('GEDI RH98 (m)', fontsize=7.5)
    lg = axes[-1]
    lg.axis('off')
    h = [plt.Line2D([], [], marker='o', ls='', color=keep_c, ms=3, label='Boundary points (top 10 per bin)')]
    lg.legend(handles=h, loc='upper left', frameon=False, fontsize=7)
    cax = lg.inset_axes([0.05, 0.25, 0.85, 0.07])
    c = fig.colorbar(hb, cax=cax, orientation='horizontal')
    c.set_label('GEDI footprints in plantations (count)', fontsize=7)
    c.ax.tick_params(labelsize=6.5)
    c.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_fronteiras_variaveis.png'), dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------ SHAP
def shap_analysis():
    """SHAP (TreeExplainer, feature_perturbation='tree_path_dependent': exato
    para arvores, usa a distribuicao de treino guardada nos nos) nos pontos de
    fronteira usados no ajuste. Valores em metros de RH98."""
    import joblib
    import shap
    from matplotlib.colors import LinearSegmentedColormap
    m = joblib.load(cb.MODEL_PATH)
    feats = list(m.feature_names_in_)
    X = pd.read_csv(cb.TRAIN_PATH)[feats]
    ex = shap.TreeExplainer(m)
    sv = ex.shap_values(X) / rep.Y_SCALE
    base = float(np.ravel(ex.expected_value)[0]) / rep.Y_SCALE
    err = np.abs(sv.sum(1) + base - m.predict(X) / rep.Y_SCALE).max()
    print(f'SHAP: valor base {base:.2f} m; erro de aditividade max {err:.2e} m')

    S = pd.DataFrame(sv, columns=[f'shap_{f}' for f in feats])
    pd.concat([X.reset_index(drop=True), S], axis=1).to_csv(
        os.path.join(BTAB, 'shap_valores.csv'), index=False, float_format='%.5f')
    mabs = np.abs(sv).mean(0)
    imp = pd.DataFrame({'variable': feats, 'label': [rep.LABELS[f] for f in feats],
                        'group': [rep.GROUP[f] for f in feats], 'mean_abs_shap_m': mabs,
                        'share_pct': 100 * mabs / mabs.sum()}).sort_values('mean_abs_shap_m', ascending=False)
    imp.to_csv(os.path.join(BTAB, 'shap_importancia.csv'), index=False, float_format='%.4f')
    print(imp.round(3).to_string(index=False))
    print('grupos (% de |SHAP|):', imp.groupby('group').share_pct.sum().round(1).to_dict())

    # resumo da temperatura media (equivalente SHAP da queda acima de ~21 graus C)
    at = X['AT'].values / rep.SCALE['AT']
    s_at = sv[:, feats.index('AT')]
    bins = np.arange(np.floor(at.min()), np.ceil(at.max()) + 0.5, 0.5)
    bm = pd.Series(s_at).groupby(pd.cut(at, bins), observed=True).mean()
    mids = np.array([i.mid for i in bm.index])
    cross = mids[np.nonzero(np.diff(np.sign(bm.values)) < 0)[0]]
    pd.DataFrame([dict(
        shap_AT_mean_le19C=s_at[at <= 19].mean(), shap_AT_mean_ge22C=s_at[at >= 22].mean(),
        shap_AT_mean_lt21C=s_at[at < 21].mean(), shap_AT_mean_ge21C=s_at[at >= 21].mean(),
        drop_le19_to_ge22_m=s_at[at <= 19].mean() - s_at[at >= 22].mean(),
        drop_lt21_to_ge21_m=s_at[at < 21].mean() - s_at[at >= 21].mean(),
        zero_crossings_C=';'.join(f'{c:.2f}' for c in cross))]).to_csv(
        os.path.join(BTAB, 'shap_resumo_AT.csv'), index=False, float_format='%.3f')
    print(pd.read_csv(os.path.join(BTAB, 'shap_resumo_AT.csv')).T.to_string())

    order = list(imp.variable)
    cmap = LinearSegmentedColormap.from_list('val', ['#2a78d6', '#d9d7d2', '#c0392b'])

    # (a) importancia media |SHAP| e (b) beeswarm
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1.5]), sharey=True)
    ax = axes[0]
    d = imp.iloc[::-1]
    ax.barh(range(len(d)), d.mean_abs_shap_m, color=[rep.GROUP_COLOR[g] for g in d.group], height=0.68)
    for yy, v in enumerate(d.mean_abs_shap_m):
        ax.text(v + 0.03, yy, f'{v:.2f}', va='center', fontsize=7, color='#52514e')
    ax.set_yticks(range(len(d)), [rep.LABELS[f] for f in d.variable], fontsize=7.5)
    ax.set_xlabel('Mean |SHAP value| (m)', fontsize=8)
    ax.set_xlim(0, d.mean_abs_shap_m.max() * 1.22)
    ax.set_title('(a)', loc='left', fontsize=8)
    hd = [plt.Rectangle((0, 0), 1, 1, color=c) for c in rep.GROUP_COLOR.values()]
    ax.legend(hd, rep.GROUP_COLOR.keys(), frameon=False, loc='lower right', fontsize=7)
    ax.tick_params(axis='y', length=0)
    ax = axes[1]
    rng = np.random.default_rng(42)
    for yy, f in enumerate(d.variable):
        j = feats.index(f)
        x = sv[:, j]
        r = pd.Series(X[f].values).rank(pct=True).values
        # jitter proporcional a densidade local (beeswarm aproximado)
        h, e = np.histogram(x, bins=60)
        dens = h[np.clip(np.digitize(x, e) - 1, 0, len(h) - 1)] / h.max()
        yj = yy + rng.uniform(-1, 1, len(x)) * 0.38 * dens
        sc = ax.scatter(x, yj, c=r, cmap=cmap, s=2.2, edgecolors='none', rasterized=True, vmin=0, vmax=1)
    ax.axvline(0, color='#52514e', lw=0.6)
    ax.set_xlabel('SHAP value (effect on AYC, m)', fontsize=8)
    ax.set_title('(b)', loc='left', fontsize=8)
    ax.tick_params(axis='y', length=0)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 1])
    cbar.ax.set_yticklabels(['Low', 'High'], fontsize=7)
    cbar.set_label('Covariate value', fontsize=7)
    cbar.outline.set_visible(False)
    for a in axes:
        a.tick_params(axis='x', labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_shap_resumo.png'), dpi=DPI)
    plt.close(fig)

    # dependencia SHAP por variavel
    fig, axes = plt.subplots(4, 3, figsize=(7.5, 9.0), sharey=True)
    axes = axes.ravel()
    for k, f in enumerate(order):
        ax = axes[k]
        j = feats.index(f)
        x = X[f].values / rep.SCALE.get(f, 1)
        y = sv[:, j]
        col = rep.GROUP_COLOR[rep.GROUP[f]]
        ax.scatter(x, y, s=3, alpha=0.35, color=col, edgecolors='none', rasterized=True)
        # media em 25 classes de amplitude igual (so classes com >= 5 pontos)
        q = np.linspace(x.min(), x.max(), 26)
        g = pd.Series(y).groupby(pd.cut(x, q, include_lowest=True), observed=True).agg(['mean', 'size'])
        g = g[g['size'] >= 5]
        ax.plot([i.mid for i in g.index], g['mean'].values, color='#0b0b0b', lw=1.1)
        ax.axhline(0, color='#52514e', lw=0.5, ls='--')
        ax.set_xlabel(rep.LABELS[f], fontsize=8)
        ax.set_title(f'({chr(97 + k)}) mean |SHAP| {mabs[j]:.2f} m', loc='left', fontsize=8, color='#52514e')
        ax.tick_params(labelsize=7)
        if k % 3 == 0:
            ax.set_ylabel('SHAP value (m)', fontsize=8)
    axes[-1].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_shap_dependencia.png'), dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    z = prepare_inputs()

    # importancia (impureza) e resumo do modelo
    rep.MODEL, rep.TAB_DIR, rep.TRAIN, rep.FIG_DIR = cb.MODEL_PATH, BTAB, cb.TRAIN_PATH, FIG
    rep.main()
    # a importancia por impureza nao e usada na v4 (apenas SHAP)
    if os.path.exists(os.path.join(FIG, 'fig_rf_importancia.png')):
        os.remove(os.path.join(FIG, 'fig_rf_importancia.png'))
    # a dependencia parcial (gerada por rep.main) e substituida pela analise SHAP na v4
    for pth in (os.path.join(FIG, 'fig_rf_dependencia_parcial.png'), os.path.join(BTAB, 'rf_dependencia_parcial.csv')):
        if os.path.exists(pth):
            os.remove(pth)
    plt.rcParams.update({'font.size': 9})
    shap_analysis()

    # area de estudo e mapas (estilo de fig_artigo_v3.py)
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': True, 'axes.spines.right': True})
    _, states = figs.load()
    figs.RES, figs.FIG, figs.TAB = B, FIG, BTAB
    figs.fig_study_area(z, states)
    figs.fig_maps(z, states)

    # tabelas MDPI
    tabs.TAB, tabs.OUT, tabs.GEO = BTAB, TAB, GEO_B
    tabs.tab_states()
    tabs.tab_cv()

    # painel das fronteiras
    pop = pd.read_csv(os.path.join(B, 'populacao_gedi.csv.gz'))
    print(f'populacao: {len(pop):,} pixels')
    fig_frontier_panel(pop)
    print('ok')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['painel']:  # refaz apenas o painel das fronteiras
        fig_frontier_panel(pd.read_csv(os.path.join(B, 'populacao_gedi.csv.gz')))
    else:
        main()
