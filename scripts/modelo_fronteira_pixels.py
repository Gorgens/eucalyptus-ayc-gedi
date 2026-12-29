# -*- coding: utf-8 -*-
"""
Round 2 (v6): arquivo de pontos de fronteira COM coordenadas, identico ao
conjunto que treinou o modelo do cenario B (resultados/v4/
fronteira_filtrada.csv, 1902 linhas).

Motivo: resultados/v4/final_df_pot_geo.csv foi gerado por uma nova
selecao da fronteira (modelo_fronteira_geo.py). Essa nova selecao difere do treino:
35 registros do treino nao aparecem nele e 34 pixels dele nao estao no treino
(provavelmente por empates de altura no corte dos 10 maiores pixels de cada
classe, ja que o sort nao e estavel).

Procedimento:
  1. Le resultados/final_df_pot.csv (2103 linhas, fronteira original, na ordem
     de concatenacao por covariavel: AP, PS, PW, PD, AT, TM, WC, CC, ELEV, SLP,
     CURV).
  2. Atribui a cada linha a covariavel que a selecionou: o numero de pontos por
     covariavel e recalculado na populacao GEDI (nao depende de empates), e
     cada linha e validada contra a classe e o limiar de altura do top-10.
  3. Aplica o filtro do cenario B (SLP > 15 graus e GEDI > 55 m) e confere que
     o resultado e identico a fronteira_filtrada.csv.
  4. Recupera cubo_id, row, col, lon, lat por casamento exato dos 13 valores
     com resultados/v4/populacao_gedi.csv.gz (exige par unico).
  5. Anexa o estado (BR_UF_2022) e grava:
       resultados/v6/fronteira_pontos_treino.csv  (1902 registros)
       resultados/v6/fronteira_removidos_declividade.csv (201 registros)

Uso: python scripts/modelo_fronteira_pixels.py
"""

import os

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RES = os.path.join(ROOT, 'resultados')
OUT = os.path.join(RES, 'v6')

BANDS = ['MASK', 'GEDI', 'AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
ORDER = ['AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
CUMULATIVE = {'AP': ('AP', 500), 'AT': ('AT', 100), 'WC': ('WC', 10)}
NBINS, SIGMA, TOP = 20, 3, 10
SLP_MAX, GEDI_MAX = 15 * 100, 55 * 100


def frontier_blocks(pop):
    """Para cada covariavel: numero de pontos selecionados e, por classe,
    (limite inferior, limite superior, altura minima do top-10)."""
    cur = pop
    out = []
    for var in ORDER:
        if var in CUMULATIVE:
            c, thr = CUMULATIVE[var]
            cur = cur[cur[c] >= thr]
        bins = np.linspace(cur[var].min() - 0.1, cur[var].max(), NBINS + 1)
        classes, n = [], 0
        for b in range(NBINS):
            d = cur[(cur[var] > bins[b]) & (cur[var] <= bins[b + 1])]
            if d.empty:
                continue
            d = d[d['GEDI'] <= d['GEDI'].mean() + SIGMA * d['GEDI'].std()]
            top = d['GEDI'].sort_values().tail(TOP)
            classes.append((bins[b], bins[b + 1], top.min(), len(top)))
            n += len(top)
        out.append((var, n, classes))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    pop = pd.read_csv(os.path.join(RES, 'v4', 'populacao_gedi.csv.gz'))
    orig = pd.read_csv(os.path.join(RES, 'final_df_pot.csv'))
    train = pd.read_csv(os.path.join(RES, 'v4', 'fronteira_filtrada.csv'))

    # 1-2. covariavel de selecao de cada linha
    blocks = frontier_blocks(pop)
    total = sum(n for _, n, _ in blocks)
    assert total == len(orig), f'soma dos blocos {total} != {len(orig)}'
    var_col, cls_col = [], []
    i = 0
    for var, n, classes in blocks:
        seg = orig.iloc[i:i + n]
        k = 0
        for lo, hi, hmin, nt in classes:
            part = seg.iloc[k:k + nt]
            assert ((part[var] > lo) & (part[var] <= hi)).all(), f'{var}: linha fora da classe'
            assert (part['GEDI'] >= hmin).all(), f'{var}: linha abaixo do top-10'
            k += nt
        var_col += [var] * n
        cls_col += [j + 1 for j, (_, _, _, nt) in enumerate(classes) for _ in range(nt)]
        i += n
    orig = orig.copy()
    orig['var_fronteira'] = var_col
    orig['classe_fronteira'] = cls_col

    # 3. filtro do cenario B
    rm = (orig['SLP'] > SLP_MAX) & (orig['GEDI'] > GEDI_MAX)
    kept = orig[~rm].reset_index(drop=True)
    assert kept[BANDS].equals(train[BANDS].reset_index(drop=True)), 'treino difere de fronteira_filtrada.csv'

    # 4. coordenadas por casamento exato com a populacao
    nmatch = pop.groupby(BANDS).size()
    def attach(df):
        cnt = nmatch.reindex(pd.MultiIndex.from_frame(df[BANDS])).values
        assert (cnt == 1).all(), 'registro sem par unico na populacao'
        m = df.merge(pop, on=BANDS, how='left')
        assert len(m) == len(df)
        return m
    kept = attach(kept)
    removed = attach(orig[rm].reset_index(drop=True))

    # 5. estado
    shp = os.path.join(RES, 'shape-estados', 'BR_UF_2022.shp')
    ufs = gpd.read_file(shp)[['SIGLA_UF', 'geometry']].to_crs('EPSG:4326')
    ufs['SIGLA_UF'] = ufs['SIGLA_UF'].str.strip()
    def uf(df):
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs='EPSG:4326')
        j = gpd.sjoin(g, ufs, how='left', predicate='within')
        j = j[~j.index.duplicated()]
        assert j['SIGLA_UF'].notna().all(), 'ponto fora dos estados'
        return pd.DataFrame(j.drop(columns=['geometry', 'index_right']))
    kept, removed = uf(kept), uf(removed)

    cols = ['cubo_id', 'row', 'col', 'lon', 'lat', 'SIGLA_UF', 'var_fronteira', 'classe_fronteira'] + BANDS
    kept[cols].to_csv(os.path.join(OUT, 'fronteira_pontos_treino.csv'), index=False)
    removed[cols].to_csv(os.path.join(OUT, 'fronteira_removidos_declividade.csv'), index=False)

    px = kept.groupby(['cubo_id', 'row', 'col']).size()
    pxr = removed.groupby(['cubo_id', 'row', 'col']).size()
    print(f'treino: {len(kept)} registros, {len(px)} pixels distintos, {(px > 1).sum()} repetidos')
    print(f'removidos: {len(removed)} registros, {len(pxr)} pixels distintos, '
          f'estados {sorted(removed.SIGLA_UF.unique())}')
    print('por estado (registros):')
    print(kept.SIGLA_UF.value_counts().to_string())
    print('por covariavel (registros):')
    print(kept.var_fronteira.value_counts().reindex(ORDER).to_string())


if __name__ == '__main__':
    main()
