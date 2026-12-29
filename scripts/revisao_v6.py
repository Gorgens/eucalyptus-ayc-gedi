# -*- coding: utf-8 -*-
"""
Analises da revisao (rodada 1 -> v6) do manuscrito forests-4798412.

Nao altera o modelo final, os mapas nem os resultados da v4: so usa a fronteira
do cenario B (resultados/v4/fronteira_filtrada.csv, 1902 linhas) e o
modelo final (modelo_rf_v4.pkl).

Etapas:
  cv      validacao cruzada agrupada por pixel (GroupKFold, 10 folds) - R2.2;
          compara com o KFold aleatorio da v4 e gera a tabela da CV da v6.
  colin   colinearidade (Spearman, VIF), sensibilidade com modelos reduzidos
          (GroupKFold) e SHAP compartilhado entre covariaveis termicas - R1.6.
  painel  painel das fronteiras com classes alinhadas a resolucao dos dados
          (remove os "pontos brancos" do hexbin em WC e CC) - R1.7.
  area    Figura 2 com os pixels de fronteira do proprio arquivo de treino
          (resultados/v6/fronteira_pontos_treino.csv).
  all     tudo.

Registros repetidos: um pixel pode ser ponto de fronteira de mais de uma
covariavel e aparece uma vez por covariavel. O arquivo de treino nao tem
identificador de pixel; registros com GEDI e as 11 covariaveis identicos sao
tratados como o mesmo pixel (1711 grupos). Conferido em
modelo_fronteira_pixels.py: os 1711 grupos sao exatamente os 1711
pixels distintos (cubo_id, row, col) do treino.

Saidas:
  resultados/v6/*.csv
  v6/tabelas/tab_rf_cv.tex
  v6/suplementar/{tab_s*.tex, fig_s1_correlacao.png}
  v6/figuras/fig_fronteiras_variaveis.png

Uso (da raiz do projeto): python scripts/revisao_v6.py [cv|colin|painel|area|all]
"""

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import modelo_v4 as cb          # noqa: E402
import modelo_relatorio as rep       # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, '..'))
OUTR = os.path.join(ROOT, 'resultados', 'v6')
V6 = os.path.join(ROOT, 'v6')
FIG = os.path.join(V6, 'figuras')
TAB = os.path.join(V6, 'tabelas')
SUP = os.path.join(V6, 'suplementar')
F = cb.FEATURES
Y = cb.Y_SCALE
DPI = 600
SHORT = {'AP': 'Annual precipitation', 'PS': 'Precipitation seasonality', 'PW': 'Precipitation of wettest month',
         'PD': 'Precipitation of driest month', 'AT': 'Mean annual temperature',
         'TM': 'Max. temperature of warmest month', 'WC': 'Soil water content (33 kPa)', 'CC': 'Clay content',
         'ELEV': 'Elevation', 'SLP': 'Slope', 'CURV': 'Mean curvature'}


def load():
    d = pd.read_csv(cb.TRAIN_PATH)
    g = d.groupby(['GEDI'] + F, sort=False).ngroup().values
    return d, g


def splits(kind, X, g):
    if kind == 'kfold':
        return list(KFold(10, shuffle=True, random_state=42).split(X))
    return list(GroupKFold(10, shuffle=True, random_state=42).split(X, groups=g))


def run_cv(X, y, sp):
    rows, oof = [], np.full(len(y), np.nan)
    for k, (tr, va) in enumerate(sp, 1):
        p = cb.rf().fit(X[tr], y[tr]).predict(X[va])
        oof[va] = p
        a, b = y[va] / Y, p / Y
        rows.append(dict(fold=k, n_val=len(va), RMSE=np.sqrt(np.mean((a - b) ** 2)), MAE=np.mean(np.abs(a - b)),
                         BIAS=np.mean(b - a), UNDER=np.mean(b < a), R2=r2_score(a, b)))
    return pd.DataFrame(rows), oof


def summarize(f, y, oof):
    a, b = y / Y, oof / Y
    mh = a.mean()
    pl = dict(RMSE=np.sqrt(np.mean((a - b) ** 2)), MAE=np.mean(np.abs(a - b)), BIAS=np.mean(b - a),
              UNDER=np.mean(b < a), R2=r2_score(a, b))
    return pd.DataFrame([
        dict(metric='RMSE', unit='m', mean=f.RMSE.mean(), sd=f.RMSE.std(), pooled=pl['RMSE']),
        dict(metric='MAE', unit='m', mean=f.MAE.mean(), sd=f.MAE.std(), pooled=pl['MAE']),
        dict(metric='Bias (pred - obs)', unit='m', mean=f.BIAS.mean(), sd=f.BIAS.std(), pooled=pl['BIAS']),
        dict(metric='R2', unit='-', mean=f.R2.mean(), sd=f.R2.std(), pooled=pl['R2']),
        dict(metric='Underestimation rate (pred < obs)', unit='%', mean=100 * f.UNDER.mean(),
             sd=100 * f.UNDER.std(), pooled=100 * pl['UNDER']),
        dict(metric='Relative RMSE (RMSE / mean training height)', unit='%',
             mean=100 * f.RMSE.mean() / mh, sd=100 * f.RMSE.std() / mh, pooled=100 * pl['RMSE'] / mh)])


NAMES = {'RMSE': 'RMSE (m)', 'MAE': 'MAE (m)', 'Bias (pred - obs)': 'Bias, predicted $-$ observed (m)',
         'R2': 'R$^2$', 'Underestimation rate (pred < obs)': r'Underestimation rate (\%)',
         'Relative RMSE (RMSE / mean training height)': r'Relative RMSE (\%)'}


def fmt(r, v):
    return ('{:.3f}' if r.metric == 'R2' else '{:.2f}' if r.unit == 'm' else '{:.1f}').format(v)


# ------------------------------------------------------------------ cv
def cv():
    d, g = load()
    X, y = d[F].values, d['GEDI'].values
    gser = pd.Series(g)
    rep_pix = (gser.value_counts() > 1).sum()
    res = {}
    for kind in ('kfold', 'group'):
        sp = splits(kind, X, g)
        fold = np.zeros(len(y), int)
        for k, (_, va) in enumerate(sp):
            fold[va] = k
        split_pix = (pd.DataFrame({'g': g, 'f': fold}).groupby('g').f.nunique() > 1).sum()
        f, oof = run_cv(X, y, sp)
        s = summarize(f, y, oof)
        res[kind] = s
        f.to_csv(os.path.join(OUTR, f'cv_{kind}_folds.csv'), index=False, float_format='%.4f')
        s.to_csv(os.path.join(OUTR, f'cv_{kind}_metricas.csv'), index=False, float_format='%.4f')
        pd.DataFrame({'fold': fold + 1, 'observed_m': y / Y, 'predicted_oof_m': oof / Y}).to_csv(
            os.path.join(OUTR, f'cv_{kind}_oof.csv'), index=False, float_format='%.3f')
        print(f'\n[{kind}] grupos (pixels) {g.max() + 1}; pixels com >1 registro {rep_pix}; '
              f'divididos entre folds {split_pix}')
        print(s.round(3).to_string(index=False))

    # tabela principal (agrupada) - mesmo formato da v4
    L = [r'\begin{tabularx}{\textwidth}{LCC}', r'\toprule',
         r'\textbf{Metric} & \textbf{Mean $\pm$ SD among Folds} & \textbf{Pooled Out-of-Fold} \\', r'\midrule']
    for _, r in res['group'].iterrows():
        L.append(f"{NAMES[r.metric]} & {fmt(r, r['mean'])} $\\pm$ {fmt(r, r['sd'])} & {fmt(r, r['pooled'])} \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, 'tab_rf_cv.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')

    # Tabela S1: comparacao dos dois esquemas
    L = [r'\begin{tabularx}{\textwidth}{LCCCC}', r'\toprule',
         r' & \multicolumn{2}{c}{\textbf{Random 10-fold (submitted version)}} & '
         r'\multicolumn{2}{c}{\textbf{Grouped 10-fold by pixel (revised)}} \\',
         r'\textbf{Metric} & \textbf{Mean $\pm$ SD} & \textbf{Pooled} & \textbf{Mean $\pm$ SD} & \textbf{Pooled} \\',
         r'\midrule']
    for (_, a), (_, b) in zip(res['kfold'].iterrows(), res['group'].iterrows()):
        L.append(f"{NAMES[a.metric]} & {fmt(a, a['mean'])} $\\pm$ {fmt(a, a['sd'])} & {fmt(a, a['pooled'])} & "
                 f"{fmt(b, b['mean'])} $\\pm$ {fmt(b, b['sd'])} & {fmt(b, b['pooled'])} \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(SUP, 'tab_s1_cv.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------ colinearidade
def vif(Z):
    R = np.corrcoef(((Z - Z.mean()) / Z.std()).values.T)
    return np.diag(np.linalg.inv(R))


def shap_imp(model, X):
    import shap
    sv = shap.TreeExplainer(model).shap_values(X) / Y
    return sv


def colin():
    d, g = load()
    u = d.drop_duplicates(subset=['GEDI'] + F)
    Z = u[F].astype(float)
    rho = Z.corr(method='spearman')
    rho.to_csv(os.path.join(OUTR, 'colin_spearman.csv'), float_format='%.3f')
    v = pd.Series(vif(Z), index=F)
    print(f'pixels unicos: {len(u)}')
    print('VIF:', v.round(1).to_dict())

    # Figura S1: matriz de correlacao
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(rho.values, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(len(F)):
        for j in range(len(F)):
            ax.text(j, i, f'{rho.values[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                    color='white' if abs(rho.values[i, j]) > 0.7 else '#0b0b0b')
    lab = [f'{f}' for f in F]
    ax.set_xticks(range(len(F)), lab, fontsize=7.5)
    ax.set_yticks(range(len(F)), [f'{SHORT[f]} ({f})' for f in F], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    c = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    c.set_label("Spearman's $\\rho$", fontsize=8)
    c.ax.tick_params(labelsize=7)
    c.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(SUP, 'fig_s1_correlacao.png'), dpi=DPI)
    plt.close(fig)

    # SHAP do modelo final: importancia individual e do grupo termico (AT+TM+ELEV)
    import joblib
    final = joblib.load(cb.MODEL_PATH)
    Xd = d[list(final.feature_names_in_)]
    sv = shap_imp(final, Xd)
    feats = list(final.feature_names_in_)
    th = [feats.index(k) for k in ('AT', 'TM', 'ELEV')]
    mabs = np.abs(sv).mean(0)
    tot = mabs.sum()
    grp_abs = np.abs(sv[:, th].sum(1)).mean()
    print(f'SHAP final: AT {mabs[feats.index("AT")]:.2f} m ({100 * mabs[feats.index("AT")] / tot:.1f}%), '
          f'AT+TM+ELEV soma individual {mabs[th].sum():.2f} m, grupo (|soma|) {grp_abs:.2f} m')

    # Sensibilidade: modelos reduzidos (GroupKFold) + SHAP de AT em cada modelo
    X_all, y = d[F].values, d['GEDI'].values
    sp = splits('group', X_all, g)
    rows = []
    for drop in ([], ['TM', 'ELEV'], ['TM', 'ELEV', 'PS'], ['TM', 'ELEV', 'PS', 'PW']):
        Fr = [f for f in F if f not in drop]
        Xr = d[Fr].values
        f, oof = run_cv(Xr, y, sp)
        s = summarize(f, y, oof).set_index('metric')
        m = cb.rf().fit(d[Fr], y)
        svr = shap_imp(m, d[Fr])
        ma = np.abs(svr).mean(0)
        iat = Fr.index('AT')
        rows.append(dict(model='All 11 covariates' if not drop else 'Without ' + ', '.join(drop),
                         n_cov=len(Fr), vif_max=vif(u[Fr].astype(float)).max(),
                         rmse=s.loc['RMSE', 'mean'], rmse_sd=s.loc['RMSE', 'sd'],
                         mae=s.loc['MAE', 'mean'], r2=s.loc['R2', 'mean'], r2_sd=s.loc['R2', 'sd'],
                         bias=s.loc['Bias (pred - obs)', 'mean'],
                         shap_at_m=ma[iat], shap_at_pct=100 * ma[iat] / ma.sum(),
                         shap_total_m=ma.sum()))
        print(rows[-1])
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(OUTR, 'colin_sensibilidade.csv'), index=False, float_format='%.4f')
    pd.DataFrame(dict(variable=F, vif=v.values, shap_final_m=[mabs[feats.index(f)] for f in F])).to_csv(
        os.path.join(OUTR, 'colin_vif.csv'), index=False, float_format='%.3f')
    pd.DataFrame([dict(at_m=mabs[feats.index('AT')], at_pct=100 * mabs[feats.index('AT')] / tot,
                       thermal_sum_individual_m=mabs[th].sum(), thermal_group_m=grp_abs,
                       thermal_group_pct=100 * grp_abs / tot)]).to_csv(
        os.path.join(OUTR, 'colin_shap_termico.csv'), index=False, float_format='%.3f')

    # Tabela S2: VIF + |rho| maximo
    L = [r'\begin{tabularx}{\textwidth}{LCCC}', r'\toprule',
         r'\textbf{Covariate} & \textbf{VIF} & \textbf{Max.\ $|\rho|$ (with)} & \textbf{Mean $|$SHAP$|$ (m)} \\',
         r'\midrule']
    for f in F:
        r = rho[f].drop(f).abs()
        L.append(f"{SHORT[f]} ({f}) & {v[f]:.1f} & {r.max():.2f} ({r.idxmax()}) & {mabs[feats.index(f)]:.2f} \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(SUP, 'tab_s2_vif.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')

    # Tabela S3: sensibilidade
    L = [r'\begin{tabularx}{\textwidth}{LCCCCC}', r'\toprule',
         r'\textbf{Model} & \textbf{Max.\ VIF} & \textbf{RMSE (m)} & \textbf{R$^2$} & \textbf{Bias (m)} & '
         r'\textbf{AT mean $|$SHAP$|$ (m; \% of total)} \\', r'\midrule']
    for _, r in sens.iterrows():
        L.append(f"{r.model} ({r.n_cov}) & {r.vif_max:.1f} & {r.rmse:.2f} $\\pm$ {r.rmse_sd:.2f} & "
                 f"{r.r2:.3f} $\\pm$ {r.r2_sd:.3f} & {r.bias:+.2f} & {r.shap_at_m:.2f} ({r.shap_at_pct:.1f}) \\\\")
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(SUP, 'tab_s3_sensibilidade.tex'), 'w', encoding='utf8').write('\n'.join(L) + '\n')


# ------------------------------------------------------------------ painel (Figura das fronteiras)
def edges_for(x, target=55):
    """Classes alinhadas a resolucao do dado: largura multipla do passo entre
    valores distintos, com bordas no meio entre valores consecutivos."""
    u = np.unique(x)
    step = np.min(np.diff(u)) if len(u) > 1 else 1.0
    w = max(step, np.ceil((x.max() - x.min()) / target / step) * step)
    return np.arange(x.min() - step / 2, x.max() + w, w)


def painel():
    import fig_artigo_v4 as v4f
    pop = pd.read_csv(os.path.join(cb.OUT, 'populacao_gedi.csv.gz'))
    f, popv, _ = v4f.frontier_by_variable(pop)
    imp = pd.read_csv(os.path.join(cb.OUT, 'tabelas', 'shap_importancia.csv')).set_index('variable')['mean_abs_shap_m']
    order = list(imp.sort_values(ascending=False).index)
    keep_c = '#135c4c'
    ye = np.arange(10, 81, 1.0)
    fig, axes = plt.subplots(4, 3, figsize=(7.5, 9.6), sharey=True)
    axes = axes.ravel()
    for k, v in enumerate(order):
        ax = axes[k]
        p = popv[v]
        x = p[v].values.astype(float)            # unidades armazenadas (inteiras)
        sc = rep.SCALE.get(v, 1)
        xe = edges_for(x)
        H, _, _ = np.histogram2d(x, p['GEDI'].values / 100, bins=[xe, ye])
        H = np.ma.masked_less(H.T, 1)
        mesh = ax.pcolormesh(xe / sc, ye, H, cmap='Greys', norm=matplotlib.colors.LogNorm(1, 3e4),
                             rasterized=True, linewidth=0)
        fv = f[(f.var_fronteira == v) & (~f.removido_B)]
        ax.scatter(fv[v] / sc, fv.GEDI / 100, s=4, color=keep_c, edgecolors='none', zorder=3)
        ax.set_xlabel(rep.LABELS[v], fontsize=7.5)
        ax.set_title(f'({chr(97 + k)}) {v}: {len(fv)} points', loc='left', fontsize=7.5, color='#52514e')
        ax.tick_params(labelsize=6.5)
        if k % 3 == 0:
            ax.set_ylabel('GEDI RH98 (m)', fontsize=7.5)
    lg = axes[-1]
    lg.axis('off')
    h = [plt.Line2D([], [], marker='o', ls='', color=keep_c, ms=3, label='Boundary points (top 10 per bin)')]
    lg.legend(handles=h, loc='upper left', frameon=False, fontsize=7)
    cax = lg.inset_axes([0.05, 0.25, 0.85, 0.07])
    c = fig.colorbar(mesh, cax=cax, orientation='horizontal')
    c.set_label('GEDI observations in plantations (count)', fontsize=7)
    c.ax.tick_params(labelsize=6.5)
    c.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_fronteiras_variaveis.png'), dpi=DPI)
    plt.close(fig)
    print('painel salvo')


def area():
    """Figura 2 (area de estudo) com os pixels de fronteira recuperados do
    proprio arquivo de treino (resultados/v6/fronteira_pontos_treino.csv,
    gerado por modelo_fronteira_pixels.py), no lugar de
    resultados/v4/final_df_pot_geo.csv."""
    import tempfile
    import fig_artigo_v3 as figs
    pts = pd.read_csv(os.path.join(OUTR, 'fronteira_pontos_treino.csv'))
    px = (pts.groupby(['cubo_id', 'row', 'col'])
             .agg(lon=('lon', 'first'), lat=('lat', 'first'), SIGLA_UF=('SIGLA_UF', 'first'),
                  n_ocorrencias_fronteira=('GEDI', 'size')).reset_index())
    B = os.path.join(ROOT, 'resultados', 'v4')
    zb = dict(np.load(os.path.join(B, 'mosaicos_reduzidos_v4.npz')))
    zv3 = np.load(os.path.join(ROOT, 'resultados', 'mosaico_reduzido', 'mosaicos_reduzidos.npz'))
    zb['ayc_plantation_count'] = zv3['ayc_plantation_count']
    zb['res'] = zv3['res']
    _, states = figs.load()
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': True, 'axes.spines.right': True})
    with tempfile.TemporaryDirectory() as tmp:
        px.to_csv(os.path.join(tmp, 'final_df_pot_geo.csv'), index=False, encoding='utf-8-sig')
        figs.RES, figs.FIG = tmp, FIG
        figs.fig_study_area(zb, states)
    por_uf = pts.SIGLA_UF.value_counts()
    print(f'area: {len(px)} pixels ({len(pts)} registros); por estado: {por_uf.to_dict()}')


if __name__ == '__main__':
    for p in (OUTR, FIG, TAB, SUP):
        os.makedirs(p, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if step in ('cv', 'all'):
        cv()
    if step in ('colin', 'all'):
        colin()
    if step in ('painel', 'all'):
        painel()
    if step in ('area', 'all'):
        area()
