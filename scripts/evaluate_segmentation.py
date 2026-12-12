#!/usr/bin/env python3
"""PARTE 4 · Evaluación de la segmentación frente a etiquetas hechas a mano.

Compara las máscaras predichas por el modelo (IDs 0-5, salida de
scripts/segment_images.py) con las máscaras de referencia etiquetadas a mano.

Calcula, juntando todas las imágenes y también imagen por imagen:
  - matriz de confusión 6x6 (filas = referencia, columnas = predicción)
  - IoU por clase = TP / (TP + FP + FN)
  - mIoU = media del IoU de las clases que aparecen en la referencia
  - precisión por píxel (accuracy)
  - (extra) precisión y recall por clase, para entender los errores

Uso:
  python3 scripts/evaluate_segmentation.py \
      --pred data/eval/predicciones --ref data/eval/referencia \
      --output outputs/eval/768 --figure docs/figuras/p4_confusion_768.png

Formato de las máscaras (PNG, un canal, mismo tamaño):
  - referencia: valores 0-5 (opcional 255 = "no etiquetado", se ignora)
  - predicción: valores 0-5. segment_images.py las guarda como
    "<n>_<nombre>_raw_labels.png"; aquí se empareja con "<nombre>.png".
Solo depende de numpy y OpenCV (matplotlib solo si se pide --figure).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# Mismos IDs y nombres que semantic_mapping/config/classes.yaml
CLASES = ['sin_clase', 'edificio', 'vegetacion', 'suelo', 'persona', 'vehiculo']
N = len(CLASES)
IGNORAR = 255  # valor de la referencia para píxeles sin etiquetar


def leer_mascara(ruta):
    """Lee un PNG de un solo canal como matriz uint8 (H, W)."""
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'No se puede leer {ruta}')
    if img.ndim != 2:
        sys.exit(f'{ruta.name}: la máscara debe tener un solo canal (mono8), '
                 f'tiene forma {img.shape}. Si es RGB, convierte a IDs 0-5.')
    return img


def clave(nombre):
    """Nombre común de foto y máscara predicha.

    '0003_cam0_0003_00085.012_raw_labels.png' y 'cam0_0003_00085.012.png'
    dan la misma clave: 'cam0_0003_00085.012'.
    """
    stem = Path(nombre).stem
    stem = re.sub(r'_raw_labels$', '', stem)
    stem = re.sub(r'^\d{4}_(?=cam\d)', '', stem)   # prefijo de orden de segment_images.py
    return stem


def emparejar(dir_pred, dir_ref):
    """Devuelve [(clave, ruta_ref, ruta_pred)] para las imágenes que están en ambas."""
    refs = {clave(p.name): p for p in sorted(dir_ref.glob('*.png'))}
    # solo las máscaras de etiquetas de la predicción (no overlays ni *_valid.png)
    preds = {}
    for p in sorted(dir_pred.glob('*.png')):
        if p.name.endswith('_comparison_valid.png'):
            continue
        if 'raw_labels' in p.name or clave(p.name) in refs:
            preds[clave(p.name)] = p
    pares = [(k, refs[k], preds[k]) for k in refs if k in preds]
    sin_pred = sorted(set(refs) - set(preds))
    if sin_pred:
        print(f'AVISO: {len(sin_pred)} referencias sin predicción: {sin_pred}')
    if not pares:
        sys.exit('No hay ninguna pareja referencia-predicción. Revisa los nombres.')
    return pares


def matriz_confusion(ref, pred):
    """Matriz N x N: fila = clase real, columna = clase predicha. Ignora 255."""
    valido = ref != IGNORAR
    r = ref[valido].astype(np.int64)
    p = pred[valido].astype(np.int64)
    # Cada pareja (real, predicha) se convierte en un índice único y se cuenta.
    conteo = np.bincount(r * N + p, minlength=N * N)
    return conteo.reshape(N, N)


def metricas(cm):
    """Calcula las métricas a partir de una matriz de confusión."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp      # eran la clase pero se predijo otra
    fp = cm.sum(axis=0) - tp      # se predijo la clase pero era otra
    pix_ref = cm.sum(axis=1)
    pix_pred = cm.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = tp / (tp + fp + fn)
        precision = tp / pix_pred
        recall = tp / pix_ref
    iou[(tp + fp + fn) == 0] = np.nan          # clase que no aparece en ningún sitio
    presente = pix_ref > 0                     # clases presentes en la referencia
    miou = float(np.nanmean(iou[presente])) if presente.any() else float('nan')
    total = cm.sum()
    return dict(iou=iou, precision=precision, recall=recall, presente=presente,
                pix_ref=pix_ref, pix_pred=pix_pred, miou=miou,
                accuracy=float(tp.sum() / total) if total else float('nan'))


def f(x, dec=4):
    """Número -> texto con coma decimal; NaN -> '—'."""
    return '—' if x is None or np.isnan(x) else f'{x:.{dec}f}'.replace('.', ',')


def imprimir_tabla(m, cm):
    print('\nMatriz de confusión (píxeles; filas = referencia, columnas = predicción)')
    print(' ' * 12 + ''.join(f'{c[:9]:>11}' for c in CLASES))
    for i, c in enumerate(CLASES):
        print(f'{c:<12}' + ''.join(f'{int(v):>11}' for v in cm[i]))
    print(f'\n{"clase":<12}{"IoU":>9}{"precisión":>11}{"recall":>9}{"píx. ref":>13}{"píx. pred":>13}')
    for i, c in enumerate(CLASES):
        marca = '' if m['presente'][i] else '  (no está en la referencia: fuera del mIoU)'
        print(f'{c:<12}{f(m["iou"][i]):>9}{f(m["precision"][i]):>11}{f(m["recall"][i]):>9}'
              f'{int(m["pix_ref"][i]):>13}{int(m["pix_pred"][i]):>13}{marca}')
    print(f'\nmIoU = {f(m["miou"])}    precisión por píxel = {f(m["accuracy"])}')


def figura_confusion(cm, ruta):
    """Guarda la matriz de confusión normalizada por filas (recall) con matplotlib."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    suma = cm.sum(axis=1, keepdims=True).astype(float)
    norm = np.divide(cm, suma, out=np.zeros_like(cm, dtype=float), where=suma > 0)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(N), CLASES, rotation=35, ha='right')
    ax.set_yticks(range(N), CLASES)
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Referencia (manual)')
    for i in range(N):
        for j in range(N):
            if suma[i, 0] > 0:
                ax.text(j, i, f'{100 * norm[i, j]:.1f}', ha='center', va='center',
                        color='white' if norm[i, j] > 0.5 else 'black', fontsize=9)
    ax.set_title('Matriz de confusión (% de cada clase real)')
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', required=True, type=Path, help='carpeta con las máscaras predichas')
    ap.add_argument('--ref', required=True, type=Path, help='carpeta con las máscaras manuales')
    ap.add_argument('--output', default=Path('outputs/eval'), type=Path)
    ap.add_argument('--figure', type=Path, help='PNG de salida de la matriz de confusión')
    args = ap.parse_args()

    pares = emparejar(args.pred, args.ref)
    args.output.mkdir(parents=True, exist_ok=True)
    cm_total = np.zeros((N, N), np.int64)
    filas = []
    for nombre, ruta_ref, ruta_pred in pares:
        ref, pred = leer_mascara(ruta_ref), leer_mascara(ruta_pred)
        if ref.shape != pred.shape:
            sys.exit(f'{nombre}: tamaños distintos, ref {ref.shape} y pred {pred.shape}')
        malos = np.unique(ref[(ref >= N) & (ref != IGNORAR)])
        if malos.size or pred.max() >= N:
            sys.exit(f'{nombre}: valores fuera de 0-{N - 1} '
                     f'(ref {malos.tolist()}, pred máx {int(pred.max())})')
        cm = matriz_confusion(ref, pred)
        cm_total += cm
        m = metricas(cm)
        filas.append(dict(imagen=nombre, pixeles=int(cm.sum()),
                          ignorados=int((ref == IGNORAR).sum()),
                          miou=m['miou'], accuracy=m['accuracy'],
                          **{f'iou_{c}': m['iou'][i] for i, c in enumerate(CLASES)}))

    m = metricas(cm_total)
    print(f'{len(pares)} imágenes evaluadas')
    imprimir_tabla(m, cm_total)

    # ---- CSV / JSON ----
    with open(args.output / 'confusion_global.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['referencia\\prediccion'] + CLASES)
        for i, c in enumerate(CLASES):
            w.writerow([c] + cm_total[i].tolist())
    with open(args.output / 'metricas_por_clase.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['clase', 'iou', 'precision', 'recall', 'pixeles_ref', 'pixeles_pred', 'en_referencia'])
        for i, c in enumerate(CLASES):
            w.writerow([c, m['iou'][i], m['precision'][i], m['recall'][i],
                        int(m['pix_ref'][i]), int(m['pix_pred'][i]), bool(m['presente'][i])])
    with open(args.output / 'metricas_por_imagen.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    resumen = dict(imagenes=len(pares), miou=m['miou'], accuracy=m['accuracy'],
                   iou={c: (None if np.isnan(m['iou'][i]) else float(m['iou'][i])) for i, c in enumerate(CLASES)},
                   clases_en_referencia=[c for i, c in enumerate(CLASES) if m['presente'][i]],
                   pred_dir=str(args.pred), ref_dir=str(args.ref))
    (args.output / 'metricas.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.figure:
        figura_confusion(cm_total, args.figure)
        print(f'Figura: {args.figure}')
    print(f'Resultados en {args.output}/')


if __name__ == '__main__':
    main()
