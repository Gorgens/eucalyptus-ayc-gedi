# -*- coding: utf-8 -*-
"""
Refaz a fronteira de eficiencia usada para treinar a CPA (ver
gee_cubos_fronteira_modelo.ipynb, celulas 44-66), mas anexando a cada ponto informacoes geograficas
(cubo_id, linha/coluna do pixel, longitude, latitude, estado e regiao) que o
notebook original descarta ao ler os cubos com reshape().

Nao sobrescreve nada: le diretamente cubos-atual/cubo_<id>.tif (mesma fonte
usada para gerar df-silvicultura/df-fronteira) e escreve um arquivo NOVO,
df-fronteira/final_df_pot_geo.csv, ao lado do final_df_pot.csv existente.

Reproduz fielmente o procedimento original, inclusive sua peculiaridade de
filtros cumulativos (AP>=500 aplicado a partir do bloco AP, AT>=100 a partir
do bloco AT, WC>=10 a partir do bloco WC - cada filtro permanece ativo para
todas as variaveis processadas depois dele, exatamente como em pot.ipynb):
  - 20 bins de amplitude igual por covariavel;
  - corte de outlier de altura (GEDI) acima de 3 desvios-padrao, DENTRO de
    cada bin;
  - os 10 pixels de maior altura remanescentes em cada bin sao retidos.

Diferenca deliberada (decisao do autor, 2026-07-30): o procedimento original
concatena a fronteira das 11 covariaveis sem remover duplicatas - um mesmo
pixel pode aparecer mais de uma vez se for top-10 em mais de uma covariavel.
Aqui, os pontos sao deduplicados por (cubo_id, row, col) antes de salvar, e o
numero de covariaveis para as quais cada pixel foi selecionado fica registrado
na coluna `n_ocorrencias_fronteira` - evita pseudo-replicacao num ajuste de
modelo misto.
"""

import glob
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUBE_DIR = os.path.join(BASE_DIR, 'cubos-atual')
STATE_SHP = os.path.join(BASE_DIR, 'shape-estados', 'BR_UF_2022.shp')
OUT_DIR = os.path.join(BASE_DIR, 'df-fronteira')
OUT_PATH = os.path.join(OUT_DIR, 'final_df_pot_geo.csv')

FILENAME_RE = re.compile(r'^cubo_(\d+)\.tif$')

COLUMN_NAMES = ['MASK', 'GEDI', 'AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
COVARIATE_ORDER = ['AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']

NBINS = 20
SIGMA_TRIM = 3
TOP_N = 10

# limiares de validade minima, aplicados cumulativamente na mesma ordem do
# notebook original (persistem para todas as variaveis processadas depois)
CUMULATIVE_FILTERS = {
    'AP': ('AP', '>=', 500),
    'AT': ('AT', '>=', 100),
    'WC': ('WC', '>=', 10),
}


def read_cube_population(cube_path, cubo_id):
    """Le um cubo e devolve um DataFrame so com os pixels MASK==1 & GEDI>1000,
    ja com cubo_id, row, col, lon, lat anexados."""
    with rasterio.open(cube_path) as src:
        arr = src.read()  # (13, H, W)
        transform = src.transform

    bands = {name: arr[i] for i, name in enumerate(COLUMN_NAMES)}
    valid = (bands['MASK'] == 1) & (bands['GEDI'] > 1000)
    if not np.any(valid):
        return None

    rows, cols = np.nonzero(valid)

    # transform afim vetorizado (raster north-up: b = d = 0, mas mantido geral)
    a, b, c, d, e, f = transform.a, transform.b, transform.c, transform.d, transform.e, transform.f
    col_c = cols + 0.5
    row_c = rows + 0.5
    lon = a * col_c + b * row_c + c
    lat = d * col_c + e * row_c + f

    data = {
        'cubo_id': cubo_id,
        'row': rows,
        'col': cols,
        'lon': lon,
        'lat': lat,
    }
    for name in COLUMN_NAMES:
        data[name] = bands[name][valid]

    return pd.DataFrame(data)


def build_population():
    cube_paths = sorted(glob.glob(os.path.join(CUBE_DIR, 'cubo_*.tif')))
    if not cube_paths:
        raise FileNotFoundError(f'Nenhum cubo encontrado em {CUBE_DIR}')

    frames = []
    for path in cube_paths:
        fname = os.path.basename(path)
        match = FILENAME_RE.match(fname)
        if not match:
            continue
        cubo_id = int(match.group(1))
        df = read_cube_population(path, cubo_id)
        if df is not None:
            frames.append(df)
            print(f'Cubo {cubo_id}: {len(df)} pixels validos (MASK==1 & GEDI>1000)')

    population = pd.concat(frames, ignore_index=True)
    print(f'\nPopulacao total: {len(population)} pixels em {len(frames)} cubos '
          f'(esperado: 851.228 pixels / 208 cubos, ver memoria masks-semantics)')
    return population


def build_frontier(population):
    current_df = population
    lista_fronteiras = []

    for var in COVARIATE_ORDER:
        if var in CUMULATIVE_FILTERS:
            col, op, thr = CUMULATIVE_FILTERS[var]
            assert op == '>='
            current_df = current_df[current_df[col] >= thr]

        min_var, max_var = current_df[var].min(), current_df[var].max()
        bins = np.linspace(min_var - 0.1, max_var, num=NBINS + 1)

        border_list = []
        for b in range(NBINS):
            bin_data = current_df[(current_df[var] > bins[b]) & (current_df[var] <= bins[b + 1])]
            if bin_data.empty:
                continue
            no_outliers = bin_data[bin_data['GEDI'] <= bin_data['GEDI'].mean() + SIGMA_TRIM * bin_data['GEDI'].std()]
            sorted_bin = no_outliers.sort_values(by='GEDI')
            border_list.append(sorted_bin.tail(TOP_N))

        var_frontier = pd.concat(border_list, ignore_index=True) if border_list else current_df.iloc[0:0]
        var_frontier = var_frontier.copy()
        var_frontier['var_fronteira'] = var
        lista_fronteiras.append(var_frontier)
        print(f'{var}: {len(var_frontier)} pontos de fronteira '
              f'(populacao de entrada nesse bloco: {len(current_df)} pixels)')

    fronteiras_df = pd.concat(lista_fronteiras, ignore_index=True)
    print(f'\nTotal de linhas antes de deduplicar (com possiveis repeticoes '
          f'do mesmo pixel entre variaveis): {len(fronteiras_df)}')
    return fronteiras_df


def dedup_frontier(fronteiras_df):
    occurrences = (
        fronteiras_df.groupby(['cubo_id', 'row', 'col'])['var_fronteira']
        .apply(lambda s: ','.join(sorted(set(s))))
        .rename('vars_fronteira')
    )
    n_occurrences = (
        fronteiras_df.groupby(['cubo_id', 'row', 'col']).size().rename('n_ocorrencias_fronteira')
    )

    dedup = fronteiras_df.drop_duplicates(subset=['cubo_id', 'row', 'col'], keep='first').copy()
    dedup = dedup.drop(columns=['var_fronteira'])
    dedup = dedup.merge(occurrences, on=['cubo_id', 'row', 'col'], how='left')
    dedup = dedup.merge(n_occurrences, on=['cubo_id', 'row', 'col'], how='left')

    print(f'Pontos unicos apos deduplicar por (cubo_id, row, col): {len(dedup)} '
          f'(original final_df_pot.csv tinha 2.103 linhas, com repeticoes)')
    return dedup


def join_state(dedup_df):
    geometry = [Point(xy) for xy in zip(dedup_df['lon'], dedup_df['lat'])]
    points = gpd.GeoDataFrame(dedup_df, geometry=geometry, crs='EPSG:4326')

    states = gpd.read_file(STATE_SHP)[['SIGLA_UF', 'NM_UF', 'NM_REGIAO', 'geometry']]
    states = states.to_crs('EPSG:4326')

    joined = gpd.sjoin(points, states, how='left', predicate='within')
    joined = joined.drop(columns=['geometry', 'index_right'], errors='ignore')
    for col in ('SIGLA_UF', 'NM_UF', 'NM_REGIAO'):
        joined[col] = joined[col].str.strip()

    n_missing = joined['SIGLA_UF'].isna().sum()
    if n_missing:
        print(f'Aviso: {n_missing} pontos nao caíram dentro de nenhum poligono estadual '
              f'(possivelmente por precisao de borda) - SIGLA_UF/NM_UF/NM_REGIAO ficam vazios.')

    return pd.DataFrame(joined)


def main():
    population = build_population()
    fronteiras_df = build_frontier(population)
    dedup_df = dedup_frontier(fronteiras_df)
    final_df = join_state(dedup_df)

    ordered_cols = (
        ['cubo_id', 'row', 'col', 'lon', 'lat', 'SIGLA_UF', 'NM_UF', 'NM_REGIAO']
        + COLUMN_NAMES
        + ['vars_fronteira', 'n_ocorrencias_fronteira']
    )
    final_df = final_df[ordered_cols]

    os.makedirs(OUT_DIR, exist_ok=True)
    final_df.to_csv(OUT_PATH, index=False, encoding='utf-8-sig')
    print(f'\nArquivo novo salvo em: {OUT_PATH}')
    print(f'Linhas: {len(final_df)}, colunas: {list(final_df.columns)}')
    print('\nDistribuicao por estado:')
    print(final_df['SIGLA_UF'].value_counts(dropna=False))


if __name__ == '__main__':
    main()
