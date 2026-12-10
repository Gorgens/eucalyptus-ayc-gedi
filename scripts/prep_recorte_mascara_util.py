# -*- coding: utf-8 -*-
"""
Recorta cada máscara de uso silvicultural (UTIL_SILVI_<id>.tif, valores 0/1)
pelo limite real da sua célula, definido em grade100/Grade_interesse_100.shp
(coluna 'id'). Mesmo procedimento de prep_recorte_potencial.py / silviclimate_real_clip.py.

A máscara já vem recortada pela geometria da célula na exportação do GEE
(ver gee_mascara_util_silvicultura.ipynb), mas o recorte local aqui garante
que ela caia exatamente na mesma grade de pixels dos produtos já clipados
(predicted_pot_clip, predicted_real_clip, etc.), eliminando pequenos desvios
de borda (1 pixel) observados entre a exportação do GEE e o recorte local.
"""

import os
import glob
import re

import geopandas as gpd
import rasterio
from rasterio.mask import mask

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'util-silvicultura')
CLIP_DIR = os.path.join(BASE_DIR, 'util-silvicultura-clip')
GRID_SHP = os.path.join(BASE_DIR, 'grade100', 'Grade_interesse_100.shp')

MASK_NODATA = 0  # fora da célula = área não considerada, mesma semântica do valor 0 da máscara

FILENAME_RE = re.compile(r'^UTIL_SILVI_(\d+)\.tif$')


def load_grid():
    gdf = gpd.read_file(GRID_SHP)
    gdf['id'] = gdf['id'].astype(int)
    return gdf.set_index('id')


def clip_cell(src_path, geometry, out_path):
    with rasterio.open(src_path) as src:
        out_image, out_transform = mask(src, [geometry], crop=True, nodata=MASK_NODATA)
        out_meta = src.meta.copy()

    out_meta.update({
        'driver': 'GTiff',
        'height': out_image.shape[1],
        'width': out_image.shape[2],
        'transform': out_transform,
        'nodata': MASK_NODATA,
    })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, 'w', **out_meta) as dst:
        dst.write(out_image)


def clip_all(grid):
    src_paths = sorted(glob.glob(os.path.join(SRC_DIR, 'UTIL_SILVI_*.tif')))
    if not src_paths:
        raise FileNotFoundError(f'Nenhum tif encontrado em {SRC_DIR}')

    for src_path in src_paths:
        fname = os.path.basename(src_path)
        match = FILENAME_RE.match(fname)
        if not match:
            print(f'{fname}: nome fora do padrão, pulando.')
            continue

        cell_id = int(match.group(1))
        if cell_id not in grid.index:
            print(f'Célula {cell_id}: sem polígono correspondente na grade, pulando.')
            continue

        geometry = grid.loc[cell_id, 'geometry']
        out_path = os.path.join(CLIP_DIR, fname)

        try:
            clip_cell(src_path, geometry, out_path)
            print(f'Célula {cell_id}: máscara recortada -> {out_path}')
        except Exception as e:
            print(f'Célula {cell_id}: erro ao recortar máscara: {e}')


if __name__ == '__main__':
    grid = load_grid()
    clip_all(grid)
