#!/usr/bin/env python3
"""PARTE 4 · Convierte las etiquetas de labelme (.json) en máscaras PNG de IDs 0-5.

Cada JSON de labelme tiene polígonos con un nombre de etiqueta. Aquí se pintan
en una máscara del tamaño de la foto con el ID de la clase. Lo que no se dibuja
queda en 0 (sin_clase: cielo, postes, vallas, señales, muros sueltos...).

Reglas:
  - Los polígonos se pintan en el orden en que aparecen en el JSON; el último
    se queda encima. Dibuja primero lo grande (edificio, suelo) y después lo
    pequeño o lo que está delante (vegetación, vehículo, persona).
  - La etiqueta 'ignorar' marca píxeles dudosos (valor 255): no se evalúan.
  - Una etiqueta que no esté en la lista da error (para cazar erratas).

Uso:
  python3 scripts/labelme_to_masks.py --input data/eval/imagenes \
      --output data/eval/referencia --preview data/eval/referencia_preview
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

IDS = {'sin_clase': 0, 'edificio': 1, 'vegetacion': 2, 'suelo': 3, 'persona': 4, 'vehiculo': 5}
IGNORAR = 255
COLORES = {0: (128, 128, 128), 1: (230, 80, 60), 2: (60, 180, 75),
           3: (170, 140, 100), 4: (255, 215, 0), 5: (50, 120, 230), IGNORAR: (0, 0, 0)}


def convertir(ruta_json):
    datos = json.loads(ruta_json.read_text(encoding='utf-8'))
    h, w = int(datos['imageHeight']), int(datos['imageWidth'])
    mascara = np.zeros((h, w), np.uint8)
    for forma in datos['shapes']:
        etiqueta = forma['label'].strip().lower()
        if etiqueta == 'ignorar':
            valor = IGNORAR
        elif etiqueta in IDS:
            valor = IDS[etiqueta]
        else:
            sys.exit(f'{ruta_json.name}: etiqueta desconocida "{forma["label"]}". '
                     f'Válidas: {", ".join(IDS)} e ignorar')
        if forma.get('shape_type', 'polygon') != 'polygon':
            sys.exit(f'{ruta_json.name}: solo se admiten polígonos, no {forma["shape_type"]}')
        pts = np.round(np.array(forma['points'], dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mascara, [pts], int(valor))
    return mascara


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, type=Path, help='carpeta con las fotos y los .json de labelme')
    ap.add_argument('--output', required=True, type=Path, help='carpeta de salida de las máscaras')
    ap.add_argument('--preview', type=Path, help='carpeta opcional con la foto y la máscara superpuestas')
    args = ap.parse_args()

    fotos = sorted(args.input.glob('*.png'))
    if not fotos:
        sys.exit(f'No hay PNG en {args.input}')
    sin_json = [f.name for f in fotos if not f.with_suffix('.json').exists()]
    if sin_json:
        print(f'AVISO: {len(sin_json)} fotos sin etiquetar (se saltan): {sin_json}')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)

    hechas = 0
    for foto in fotos:
        ruta_json = foto.with_suffix('.json')
        if not ruta_json.exists():
            continue
        mascara = convertir(ruta_json)
        img = cv2.imread(str(foto))
        if img is None or img.shape[:2] != mascara.shape:
            sys.exit(f'{foto.name}: la foto no coincide con el tamaño del JSON')
        cv2.imwrite(str(args.output / foto.name), mascara)
        if args.preview:
            color = np.zeros_like(img)
            for valor, rgb in COLORES.items():
                color[mascara == valor] = rgb[::-1]          # OpenCV usa BGR
            mezcla = cv2.addWeighted(img, 0.55, color, 0.45, 0)
            cv2.imwrite(str(args.preview / foto.name), np.hstack([img, mezcla]))
        pct = {k: 100 * float((mascara == v).mean()) for k, v in IDS.items()}
        print(f'{foto.name}: ' + ' '.join(f'{k[:4]} {p:.1f}%' for k, p in pct.items() if p > 0)
              + (f' ignorar {100 * float((mascara == IGNORAR).mean()):.1f}%' if (mascara == IGNORAR).any() else ''))
        hechas += 1
    print(f'{hechas} máscaras en {args.output}/')


if __name__ == '__main__':
    main()
