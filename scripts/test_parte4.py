"""Pruebas de los scripts de la parte 4 con datos sintéticos de resultado conocido.

Ejecutar:  python3 -m pytest scripts/test_parte4.py -v
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import evaluate_segmentation as ev  # noqa: E402


def test_matriz_e_iou_a_mano():
    # 10 píxeles: 4 edificio(1), 4 suelo(3), 2 vegetación(2)
    ref = np.array([[1, 1, 1, 1, 3, 3, 3, 3, 2, 2]], np.uint8)
    pred = np.array([[1, 1, 1, 3, 3, 3, 3, 3, 2, 1]], np.uint8)
    cm = ev.matriz_confusion(ref, pred)
    assert cm[1, 1] == 3 and cm[1, 3] == 1 and cm[3, 3] == 4 and cm[2, 2] == 1 and cm[2, 1] == 1
    m = ev.metricas(cm)
    # edificio: TP=3, FP=1 (veg->edif), FN=1 (edif->suelo)  => 3/5
    assert abs(m['iou'][1] - 3 / 5) < 1e-12
    # suelo: TP=4, FP=1, FN=0 => 4/5 ;  vegetación: TP=1, FP=0, FN=1 => 1/2
    assert abs(m['iou'][3] - 4 / 5) < 1e-12 and abs(m['iou'][2] - 1 / 2) < 1e-12
    assert abs(m['accuracy'] - 8 / 10) < 1e-12
    # mIoU solo con las clases presentes en la referencia (1, 2 y 3)
    assert abs(m['miou'] - (3 / 5 + 1 / 2 + 4 / 5) / 3) < 1e-12


def test_ignora_255_y_clase_ausente():
    ref = np.array([[255, 255, 1, 1]], np.uint8)
    pred = np.array([[4, 4, 1, 4]], np.uint8)   # persona solo se predice, no está en la referencia
    cm = ev.matriz_confusion(ref, pred)
    assert cm.sum() == 2
    m = ev.metricas(cm)
    assert not m['presente'][4]
    assert abs(m['miou'] - 0.5) < 1e-12          # solo cuenta edificio: 1/(1+1+0)... TP=1,FN=1 -> 0.5


def test_clave_empareja_nombres_de_segment_images():
    assert ev.clave('0003_cam0_0003_00085.012_raw_labels.png') == 'cam0_0003_00085.012'
    assert ev.clave('cam0_0003_00085.012.png') == 'cam0_0003_00085.012'


def test_script_completo(tmp_path):
    rng = np.random.default_rng(0)
    pred_dir, ref_dir = tmp_path / 'pred', tmp_path / 'ref'
    pred_dir.mkdir(); ref_dir.mkdir()
    for i in range(3):
        ref = rng.integers(0, 6, (40, 60), dtype=np.uint8)
        pred = ref.copy()
        pred[:10] = 0                              # un error conocido
        cv2.imwrite(str(ref_dir / f'cam0_000{i}_0001{i}.000.png'), ref)
        cv2.imwrite(str(pred_dir / f'000{i}_cam0_000{i}_0001{i}.000_raw_labels.png'), pred)
        cv2.imwrite(str(pred_dir / f'000{i}_cam0_000{i}_0001{i}.000_raw_overlay.png'),
                    np.zeros((4, 4, 3), np.uint8))   # no debe confundirse con una máscara
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(AQUI / 'evaluate_segmentation.py'),
                        '--pred', str(pred_dir), '--ref', str(ref_dir), '--output', str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert (out / 'confusion_global.csv').exists() and (out / 'metricas.json').exists()
