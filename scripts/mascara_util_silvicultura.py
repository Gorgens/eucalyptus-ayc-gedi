# -*- coding: utf-8 -*-
"""
Aplica a máscara de uso silvicultural (util-silvicultura-clip/UTIL_SILVI_<id>.tif,
gerada por prep_recorte_mascara_util.py) sobre os produtos já
recortados por célula: camadas de predição (potencial, real, cenários SSP245/
SSP585) e camadas de diferença (ssp245-pot, ssp585-pot).

A diferença potencial-real NÃO passa por aqui - ela usa a máscara de plantio
(ver mascara_plantio.py) e já sai mascarada diretamente de
silviclimate_differences.py.

Para cada célula, os pixels em que a máscara != 1 (água, área rochosa etc.)
são convertidos para nodata (-9999) na camada de saída. A máscara é realinhada
(nearest neighbor) à grade exata de cada raster de entrada antes de aplicada,
pois algumas células têm desvio de 1 pixel entre a máscara (exportada do GEE)
e os produtos (recortados localmente) mesmo após o recorte pela mesma grade.

As saídas ficam em pastas espelhadas com sufixo "_masked", preservando os
produtos originais sem máscara.
"""

import os
import glob
import re

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASK_DIR = os.path.join(BASE_DIR, 'util-silvicultura-clip')

NODATA = -9999

MASK_FILENAME_RE = re.compile(r'^UTIL_SILVI_(\d+)\.tif$')

LAYERS = [
    dict(
        label='potencial',
        src_dir=os.path.join(BASE_DIR, 'predicted_pot_clip'),
        pattern=re.compile(r'^potencial_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_pot_clip_masked'),
    ),
    # 'real' removido: agora usa exclusivamente a mascara de plantio (ver
    # mascara_plantio.py) - rodar essa entrada aqui sobrescreveria
    # predicted_real_clip_masked de volta para a mascara util-silvicultura.
    dict(
        label='SSP245',
        src_dir=os.path.join(BASE_DIR, 'predicted_cenarios_clip', 'SSP245'),
        pattern=re.compile(r'^potencial_SSP245_(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_cenarios_clip_masked', 'SSP245'),
    ),
    dict(
        label='SSP585',
        src_dir=os.path.join(BASE_DIR, 'predicted_cenarios_clip', 'SSP585'),
        pattern=re.compile(r'^potencial_SSP585_(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_cenarios_clip_masked', 'SSP585'),
    ),
    # dif_pot_real removido: silviclimate_differences.py agora escreve a
    # diferenca pot-real ja mascarada direto em differences_masked/pot_real
    # (entradas ja vem mascaradas pela mascara de plantio - ver
    # mascara_plantio.py).
    dict(
        label='dif_ssp245_pot',
        src_dir=os.path.join(BASE_DIR, 'differences', 'ssp245_pot'),
        pattern=re.compile(r'^dif_ssp245_pot_(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'differences_masked', 'ssp245_pot'),
    ),
    dict(
        label='dif_ssp585_pot',
        src_dir=os.path.join(BASE_DIR, 'differences', 'ssp585_pot'),
        pattern=re.compile(r'^dif_ssp585_pot_(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'differences_masked', 'ssp585_pot'),
    ),
    dict(
        label='incerteza_rf_pot',
        src_dir=os.path.join(BASE_DIR, 'predicted_pot_uncertainty_rf_clip'),
        pattern=re.compile(r'^incerteza_rf_pot_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_pot_uncertainty_rf_clip_masked'),
    ),
    dict(
        label='extrapolacao_pot',
        src_dir=os.path.join(BASE_DIR, 'predicted_pot_extrapolation_clip'),
        pattern=re.compile(r'^extrapolacao_pot_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_pot_extrapolation_clip_masked'),
    ),
]


def index_masks():
    masks = {}
    for path in sorted(glob.glob(os.path.join(MASK_DIR, 'UTIL_SILVI_*.tif'))):
        match = MASK_FILENAME_RE.match(os.path.basename(path))
        if match:
            masks[int(match.group(1))] = path
    return masks


def load_mask_aligned(mask_path, dst_transform, dst_crs, dst_shape):
    with rasterio.open(mask_path) as msrc:
        mask_data = msrc.read(1)
        mask_transform = msrc.transform
        mask_crs = msrc.crs

    if mask_data.shape == dst_shape and mask_transform == dst_transform and mask_crs == dst_crs:
        return mask_data

    mask_aligned = np.zeros(dst_shape, dtype=mask_data.dtype)
    reproject(
        source=mask_data,
        destination=mask_aligned,
        src_transform=mask_transform,
        src_crs=mask_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
    )
    return mask_aligned


def apply_mask(src_path, mask_path, out_path):
    with rasterio.open(src_path) as src:
        data = src.read(1)
        profile = src.profile.copy()
        nodata = src.nodata if src.nodata is not None else NODATA
        dst_transform = src.transform
        dst_crs = src.crs
        dst_shape = src.shape

    mask_aligned = load_mask_aligned(mask_path, dst_transform, dst_crs, dst_shape)

    data = data.copy()
    data[mask_aligned != 1] = nodata
    profile.update(nodata=nodata)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(data, 1)


def apply_to_layer(layer, masks):
    src_paths = sorted(glob.glob(os.path.join(layer['src_dir'], '*.tif')))
    if not src_paths:
        print(f"{layer['label']}: nenhum tif encontrado em {layer['src_dir']}, pulando camada.")
        return

    for src_path in src_paths:
        fname = os.path.basename(src_path)
        match = layer['pattern'].match(fname)
        if not match:
            print(f'{fname}: nome fora do padrão, pulando.')
            continue

        cell_id = int(match.group(1))
        mask_path = masks.get(cell_id)
        if mask_path is None:
            print(f"{layer['label']} célula {cell_id}: sem máscara correspondente, pulando.")
            continue

        out_path = os.path.join(layer['out_dir'], fname)
        try:
            apply_mask(src_path, mask_path, out_path)
            print(f"{layer['label']} célula {cell_id}: máscara aplicada -> {out_path}")
        except Exception as e:
            print(f"{layer['label']} célula {cell_id}: erro ao aplicar máscara: {e}")


if __name__ == '__main__':
    masks = index_masks()
    if not masks:
        raise FileNotFoundError(
            f'Nenhuma máscara recortada encontrada em {MASK_DIR}. '
            'Rode prep_recorte_mascara_util.py antes.'
        )

    for layer in LAYERS:
        apply_to_layer(layer, masks)
        print('-' * 50)
