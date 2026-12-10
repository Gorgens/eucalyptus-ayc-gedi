# -*- coding: utf-8 -*-
"""
Aplica a mascara de plantio atual (banda MASK de cubos-atual/cubo_<id>.tif -
pixels que HOJE tem plantio de eucalipto, ver memoria "masks-semantics") sobre
os produtos de altura ainda sem recorte por mascara: predicted_pot_clip e
predicted_real_clip.

Diferenca do util-silvicultura (mascara_util_silvicultura.py): aquela mascara e
"classes de uso elegiveis para silvicultura" (bem mais ampla - cobre 90-99% do
territorio dos estados nucleo do estudo); esta e "tem plantio agora" (esparsa).

Camadas:
  - real:            predicted_real_clip -> predicted_real_clip_masked
                      (REFAZ/substitui o predicted_real_clip_masked existente,
                      que usava a mascara util-silvicultura - alturas reais so
                      fazem sentido onde ha plantio de fato, entao a mascara de
                      plantio e a correta para essa camada, nao a de elegibilidade)
  - potencial_plantio: predicted_pot_clip -> predicted_pot_clip_masked_plantio
                      (versao ADICIONAL do potencial, ao lado da ja existente
                      predicted_pot_clip_masked/util-silvicultura - permite
                      comparar potencial x real no mesmo recorte espacial)

Cenarios (SSP245/SSP585) nao usam essa mascara - continuam so com
util-silvicultura (mascara_util_silvicultura.py).
"""

import os
import re

from mascara_util_silvicultura import apply_to_layer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASK_DIR = os.path.join(BASE_DIR, 'cubos-atual')

MASK_FILENAME_RE = re.compile(r'^cubo_(\d+)\.tif$')

LAYERS = [
    dict(
        label='real',
        src_dir=os.path.join(BASE_DIR, 'predicted_real_clip'),
        pattern=re.compile(r'^real_cubo_(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_real_clip_masked'),
    ),
    dict(
        label='potencial_plantio',
        src_dir=os.path.join(BASE_DIR, 'predicted_pot_clip'),
        pattern=re.compile(r'^potencial_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_pot_clip_masked_plantio'),
    ),
    dict(
        label='incerteza_rf_real',
        src_dir=os.path.join(BASE_DIR, 'predicted_real_uncertainty_rf_clip'),
        pattern=re.compile(r'^incerteza_rf_real_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_real_uncertainty_rf_clip_masked'),
    ),
    dict(
        label='extrapolacao_real',
        src_dir=os.path.join(BASE_DIR, 'predicted_real_extrapolation_clip'),
        pattern=re.compile(r'^extrapolacao_real_cubo(\d+)\.tif$'),
        out_dir=os.path.join(BASE_DIR, 'predicted_real_extrapolation_clip_masked'),
    ),
]


def index_masks():
    import glob
    masks = {}
    for path in sorted(glob.glob(os.path.join(MASK_DIR, 'cubo_*.tif'))):
        match = MASK_FILENAME_RE.match(os.path.basename(path))
        if match:
            masks[int(match.group(1))] = path
    return masks


if __name__ == '__main__':
    masks = index_masks()
    if not masks:
        raise FileNotFoundError(f'Nenhum cubo encontrado em {MASK_DIR}.')

    for layer in LAYERS:
        apply_to_layer(layer, masks)
        print('-' * 50)
