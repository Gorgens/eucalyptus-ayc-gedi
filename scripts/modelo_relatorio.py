# -*- coding: utf-8 -*-
"""
Relatorio do ajuste do Random Forest da altura atingivel (AYC).

Fontes:
  - resultados/modelo-rf/kfold_model_pot.pkl (modelo final, ajustado com os
    2.103 pontos de fronteira; scikit-learn 1.6.1);
  - resultados/final_df_pot.csv (pontos de fronteira, faixa das covariaveis);
  - metricas e importancia da CV refeitas por modelo_cv.py
    (rodar antes deste script).

Gera:
  resultados/tabelas/rf_cv_metricas.csv
  resultados/tabelas/rf_importancia.csv
  resultados/tabelas/rf_modelo_resumo.csv
  figuras/fig_rf_importancia.png
  figuras/fig_rf_dependencia_parcial.png

A dependencia parcial usa method='recursion' (exata para arvores: integra
sobre a distribuicao de treino guardada nos pesos dos nos, sem precisar dos
dados de treino). A faixa de cada covariavel no grafico vai do percentil 2,5
ao 97,5 dos pontos de fronteira.
"""

import os

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MODEL = os.path.join(ROOT, 'resultados', 'modelo-rf', 'kfold_model_pot.pkl')
TAB_DIR = os.path.join(ROOT, 'resultados', 'tabelas')
TRAIN = os.path.join(ROOT, 'resultados', 'final_df_pot.csv')
FIG_DIR = os.path.join(ROOT, 'figuras')
DPI = 600

# escala de armazenamento das covariaveis nos cubos (ver notebook, celula 73)
SCALE = {'AT': 10, 'TM': 10, 'SLP': 100, 'CURV': 1e7}
Y_SCALE = 100  # GEDI RH98 armazenado em cm

LABELS = {
    'AP': 'Annual precipitation (mm)',
    'PS': 'Precipitation seasonality (CV, %)',
    'PW': 'Precipitation of wettest month (mm)',
    'PD': 'Precipitation of driest month (mm)',
    'AT': 'Mean annual temperature (°C)',
    'TM': 'Max. temperature of warmest month (°C)',
    'WC': 'Soil water content at 33 kPa (%)',
    'CC': 'Clay content (%)',
    'ELEV': 'Elevation (m)',
    'SLP': 'Slope (°)',
    'CURV': 'Mean curvature (m$^{-1}$)',
}
GROUP = {'AP': 'Climate', 'PS': 'Climate', 'PW': 'Climate', 'PD': 'Climate',
         'AT': 'Climate', 'TM': 'Climate', 'WC': 'Soil', 'CC': 'Soil',
         'ELEV': 'Terrain', 'SLP': 'Terrain', 'CURV': 'Terrain'}
GROUP_COLOR = {'Climate': '#2a78d6', 'Soil': '#b5651d', 'Terrain': '#3a9d5d'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e'})


def split_thresholds(model, j):
    th = [e.tree_.threshold[e.tree_.feature == j] for e in model.estimators_]
    return np.concatenate(th)


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    m = joblib.load(MODEL)
    feats = list(m.feature_names_in_)

    cv = pd.read_csv(os.path.join(TAB_DIR, 'rf_importancia_cv.csv')).set_index('variable')
    CV_IMPORTANCE = cv['importance_cv_mean'].to_dict()
    train = pd.read_csv(TRAIN)
    y_mean = train['GEDI'].mean() / Y_SCALE

    # ---------- resumo do modelo ----------
    depths = [e.get_depth() for e in m.estimators_]
    leaves = [e.get_n_leaves() for e in m.estimators_]
    summ = [
        ('n_estimators', m.n_estimators), ('max_features', m.max_features),
        ('max_depth', m.max_depth), ('min_samples_leaf', m.min_samples_leaf),
        ('bootstrap', m.bootstrap), ('random_state', m.random_state),
        ('n_training_points', int(m.estimators_[0].tree_.weighted_n_node_samples[0])),
        ('mean_training_height_m', round(y_mean, 3)),
        ('tree_depth_mean', round(float(np.mean(depths)), 1)),
        ('tree_depth_range', f'{min(depths)}-{max(depths)}'),
        ('leaves_per_tree_mean', round(float(np.mean(leaves)), 1)),
        ('cv_scheme', '10-fold KFold, shuffle=True, random_state=42'),
        ('sklearn_version', '1.6.1'),
    ]
    pd.DataFrame(summ, columns=['item', 'value']).to_csv(
        os.path.join(TAB_DIR, 'rf_modelo_resumo.csv'), index=False)

    # ---------- importancia ----------
    imp = pd.DataFrame({
        'variable': feats,
        'label': [LABELS[f] for f in feats],
        'group': [GROUP[f] for f in feats],
        'importance_cv_mean': [CV_IMPORTANCE[f] for f in feats],
        'importance_cv_sd': [cv.loc[f, 'importance_cv_sd'] for f in feats],
        'importance_final_model': m.feature_importances_,
    }).sort_values('importance_cv_mean', ascending=False)
    imp.to_csv(os.path.join(TAB_DIR, 'rf_importancia.csv'), index=False, float_format='%.4f')
    print(imp.to_string(index=False))
    print('group totals (CV):', imp.groupby('group')['importance_cv_mean'].sum().round(3).to_dict())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    d = imp.iloc[::-1]
    ax.barh(d['label'], d['importance_cv_mean'] * 100,
            color=[GROUP_COLOR[g] for g in d['group']], height=0.68)
    for yy, v in enumerate(d['importance_cv_mean'] * 100):
        ax.text(v + 1.6, yy, f'{v:.1f}', va='center', fontsize=8, color='#52514e')
    ax.set_xlabel('Mean decrease in impurity (% of total, mean of 10 CV folds)')
    sd = imp.iloc[::-1]['importance_cv_sd'] * 100
    ax.errorbar(d['importance_cv_mean'] * 100, range(len(d)), xerr=sd, fmt='none', ecolor='#52514e', elinewidth=0.7, capsize=1.5)
    ax.set_xlim(0, imp['importance_cv_mean'].max() * 100 * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    ax.legend(handles, GROUP_COLOR.keys(), frameon=False, loc='lower right')
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_rf_importancia.png'), dpi=DPI)
    plt.close(fig)

    # ---------- dependencia parcial ----------
    X_train = train[feats]
    order = list(imp['variable'])
    pd_rows = []
    fig, axes = plt.subplots(4, 3, figsize=(7.5, 9.0), sharey=True)
    axes = axes.ravel()
    for k, f in enumerate(order):
        # grade restrita a faixa p2,5-p97,5 (com poucos valores unicos o sklearn
        # ignora 'percentiles' e usa todos os valores, inclusive zeros = ausentes)
        q_lo, q_hi = np.percentile(X_train[f], [2.5, 97.5])
        X_f = X_train[(X_train[f] >= q_lo) & (X_train[f] <= q_hi)]
        r = partial_dependence(m, X_f, [f], method='recursion',
                               grid_resolution=100, percentiles=(0, 1))
        gx = np.asarray(r['grid_values'][0]) / SCALE.get(f, 1)
        gy = np.asarray(r['average'][0]) / Y_SCALE
        pd_rows += [dict(variable=f, x=a, partial_dependence_m=b) for a, b in zip(gx, gy)]
        ax = axes[k]
        ax.plot(gx, gy, color=GROUP_COLOR[GROUP[f]], lw=1.6)
        dec = np.percentile(X_train[f], np.arange(10, 100, 10)) / SCALE.get(f, 1)
        ax.plot(dec, np.full(dec.size, 0), '|', color='#52514e', ms=5,
                transform=ax.get_xaxis_transform())
        ax.set_xlabel(LABELS[f], fontsize=8)
        ax.set_title(f'({chr(97 + k)}) importance {100 * CV_IMPORTANCE[f]:.1f}%', loc='left',
                     fontsize=8, color='#52514e')
        ax.tick_params(labelsize=7)
        if k % 3 == 0:
            ax.set_ylabel('Partial dependence\nof AYC (m)', fontsize=8)
    axes[-1].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig_rf_dependencia_parcial.png'), dpi=DPI)
    plt.close(fig)
    pd.DataFrame(pd_rows).to_csv(os.path.join(TAB_DIR, 'rf_dependencia_parcial.csv'),
                                 index=False, float_format='%.5f')


if __name__ == '__main__':
    main()
