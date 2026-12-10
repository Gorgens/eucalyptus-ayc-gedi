# -*- coding: utf-8 -*-
"""
Extrai dos cubos (resultados/cubos-atual) a populacao de pixels usada na
analise de fronteira: MASK == 1 (plantio) e GEDI > 1000 (RH98 > 10 m),
com cubo_id, linha, coluna, lon, lat e as 13 bandas. Mesmo criterio de
modelo_fronteira_geo.py.

Saida: resultados/cenario_b/populacao_gedi.csv.gz
"""

import glob
import os
import re
import time

import numpy as np
import pandas as pd
import rasterio

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CUBE_DIR = os.path.join(ROOT, 'resultados', 'cubos-atual')
OUT = os.path.join(ROOT, 'resultados', 'cenario_b', 'populacao_gedi.csv.gz')
BANDS = ['MASK', 'GEDI', 'AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']


def main():
    frames = []
    paths = sorted(glob.glob(os.path.join(CUBE_DIR, 'cubo_*.tif')))
    t0 = time.time()
    for i, p in enumerate(paths):
        cid = int(re.match(r'^cubo_(\d+)\.tif$', os.path.basename(p)).group(1))
        with rasterio.open(p) as s:
            mg = s.read([1, 2])
            valid = (mg[0] == 1) & (mg[1] > 1000)
            if valid.any():
                rows, cols = np.nonzero(valid)
                arr = s.read()
                t = s.transform
                d = {'cubo_id': cid, 'row': rows, 'col': cols,
                     'lon': t.c + (cols + 0.5) * t.a, 'lat': t.f + (rows + 0.5) * t.e}
                for k, b in enumerate(BANDS):
                    d[b] = arr[k][valid]
                frames.append(pd.DataFrame(d))
        if (i + 1) % 25 == 0:
            print(f'{i + 1}/{len(paths)} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    pop = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pop.to_csv(OUT, index=False)
    print(f'populacao: {len(pop):,} pixels em {len(frames)} cubos -> {OUT}')


if __name__ == '__main__':
    main()
