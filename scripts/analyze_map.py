#!/usr/bin/env python3
"""PARTE 4 · Análisis del mapa semántico 3D (salida de la parte 3).

Lee semantic_map.npz y semantic_map_stats.json de una pasada completa y calcula:
  1. Vóxeles por clase, separando los NO votados (ninguna foto los vio) de los
     votados como 'sin_clase'.
  2. Confianza por vóxel = máx(votos) / suma(votos), solo vóxeles con votos.
  3. Histograma de votos por vóxel.
  4. Efecto de min_votes (1, 2, 3, 5) sin repetir la pasada.
  5. (extra) confianza según nº de votos, empates y qué clase compite con la ganadora.
  6. (extra) inclinación del plano del suelo y vistas aérea y lateral del mapa dibujadas con matplotlib.

Uso:
  python3 scripts/analyze_map.py --run-dir outputs/20261209-113551 \
      --output outputs/eval --figures docs/figuras

Solo numpy y matplotlib. No modifica nada de las partes 1-3.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Mismos IDs, nombres y colores que semantic_mapping/config/classes.yaml
CLASES = ['sin_clase', 'edificio', 'vegetacion', 'suelo', 'persona', 'vehiculo']
COLORES = np.array([[128, 128, 128], [230, 80, 60], [60, 180, 75],
                    [170, 140, 100], [255, 215, 0], [50, 120, 230]], np.uint8)
GRIS_SIN_VOTOS = np.array([215, 215, 215], np.uint8)   # vóxel que ninguna foto vio
N = len(CLASES)
MIN_VOTES = [1, 2, 3, 5]


def pct(a, b):
    return 100.0 * a / b if b else float('nan')


def escribir_csv(ruta, cabecera, filas):
    with open(ruta, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(cabecera)
        w.writerows(filas)


# --------------------------------------------------------------------- 1
def tabla_clases(votes, stats, out):
    total = votes.sum(axis=1)
    votado = total > 0
    n_total, n_votado = len(votes), int(votado.sum())
    ganadora = votes.argmax(axis=1)
    # Clase ganadora solo entre los votados. Los no votados van aparte.
    cuenta = np.bincount(ganadora[votado], minlength=N)
    sin_votos = n_total - n_votado

    # Comprobación cruzada con el JSON de la parte 3: allí voxels_per_class["0"]
    # suma los no votados y los votados como sin_clase.
    vpc = {int(k): v for k, v in stats['voxels_per_class'].items()}
    coincide = (vpc[0] == cuenta[0] + sin_votos and
                all(vpc[c] == cuenta[c] for c in range(1, N)))
    print(f'Comprobación con semantic_map_stats.json: {"OK, coincide" if coincide else "NO COINCIDE"}')

    filas = [[CLASES[c], int(cuenta[c]), pct(cuenta[c], n_votado), pct(cuenta[c], n_total)]
             for c in range(N)]
    filas.append(['(no votado)', sin_votos, float('nan'), pct(sin_votos, n_total)])
    filas.append(['TOTAL', n_total, 100.0 if n_votado else float('nan'), 100.0])
    escribir_csv(out / 'tabla_voxeles_por_clase.csv',
                 ['clase', 'voxeles', 'pct_de_votados', 'pct_del_total'], filas)
    print(f'\nVóxeles totales {n_total}, con votos {n_votado} ({pct(n_votado, n_total):.1f} %), '
          f'sin votos {sin_votos} ({pct(sin_votos, n_total):.1f} %)')
    for f in filas:
        print(f'  {f[0]:<12}{f[1]:>10}  {f[2]:>6.2f} % de votados  {f[3]:>6.2f} % del total')
    return dict(n_total=n_total, n_votado=n_votado, sin_votos=sin_votos,
                coincide_con_json=bool(coincide))


# --------------------------------------------------------------------- 2-3-5
def confianza_y_votos(votes, out, figs):
    total = votes.sum(axis=1)
    v = votes[total > 0].astype(np.float64)
    t = total[total > 0].astype(np.float64)
    conf = v.max(axis=1) / t
    res = dict(
        confianza_media=float(conf.mean()), confianza_mediana=float(np.median(conf)),
        pct_confianza_1=pct((conf == 1).sum(), len(conf)),
        pct_confianza_menor_0_6=pct((conf < 0.6).sum(), len(conf)),
        votos_media=float(t.mean()), votos_mediana=float(np.median(t)),
        votos_p95=float(np.percentile(t, 95)), votos_max=int(t.max()),
        pct_un_voto=pct((t == 1).sum(), len(t)),
        pct_menos_de_5_votos=pct((t < 5).sum(), len(t)))

    # Confianza según nº de votos: con pocos votos es fácil tener confianza 1.
    tramos = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 49), (50, 10 ** 9)]
    filas, medias = [], []
    for lo, hi in tramos:
        m = (t >= lo) & (t <= hi)
        nombre = f'{lo}' if lo == hi else (f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+')
        filas.append([nombre, int(m.sum()), pct(m.sum(), len(t)),
                      float(conf[m].mean()) if m.any() else float('nan'),
                      pct((conf[m] == 1).sum(), m.sum())])
        medias.append(filas[-1][3])
    escribir_csv(out / 'confianza_por_votos.csv',
                 ['votos_por_voxel', 'voxeles', 'pct_de_votados', 'confianza_media', 'pct_confianza_1'], filas)
    res['confianza_por_tramo_de_votos'] = {f[0]: dict(voxeles=f[1], confianza_media=f[3]) for f in filas}

    # Empates y clase que compite con la ganadora (segunda más votada).
    orden = np.sort(v, axis=1)
    primera, segunda = orden[:, -1], orden[:, -2]
    res['voxeles_con_empate'] = int(((primera == segunda) & (primera > 0)).sum())
    res['pct_con_empate'] = pct(res['voxeles_con_empate'], len(t))
    disputado = segunda > 0
    ganadora = v.argmax(axis=1)
    v2 = v.copy()
    v2[np.arange(len(v2)), ganadora] = -1
    segunda_clase = v2.argmax(axis=1)
    mat = np.zeros((N, N), np.int64)
    np.add.at(mat, (ganadora[disputado], segunda_clase[disputado]), 1)
    res['voxeles_disputados'] = int(disputado.sum())
    res['pct_disputados'] = pct(disputado.sum(), len(t))
    escribir_csv(out / 'ganadora_vs_segunda.csv', ['ganadora\\segunda'] + CLASES,
                 [[CLASES[i]] + mat[i].tolist() for i in range(N)])
    pares = sorted(((int(mat[i, j]), CLASES[i], CLASES[j]) for i in range(N) for j in range(N) if i != j),
                   reverse=True)[:5]
    res['pares_mas_disputados'] = [dict(ganadora=a, segunda=b, voxeles=n) for n, a, b in pares]

    # por clase ganadora: confianza media
    res['confianza_media_por_clase'] = {
        CLASES[c]: (float(conf[ganadora == c].mean()) if (ganadora == c).any() else None) for c in range(N)}

    print(f'\nConfianza media {res["confianza_media"]:.3f}; mediana {res["confianza_mediana"]:.3f}; '
          f'{res["pct_confianza_1"]:.1f} % de los vóxeles tienen confianza 1')
    print(f'Votos por vóxel: media {res["votos_media"]:.1f}, mediana {res["votos_mediana"]:.0f}, '
          f'p95 {res["votos_p95"]:.0f}, máx {res["votos_max"]}; {res["pct_un_voto"]:.1f} % con un solo voto')
    print('Confianza según votos:', {f[0]: round(f[3], 3) for f in filas})
    print(f'Vóxeles disputados (≥2 clases con votos): {res["pct_disputados"]:.1f} %; empates {res["pct_con_empate"]:.2f} %')
    print('Pares más disputados:', res['pares_mas_disputados'])

    # ---- figuras ----
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.hist(conf, bins=np.linspace(0.15, 1.0, 35), color='#2b6f8a')
    ax.set_yscale('log')
    ax.set_xlabel('Confianza del vóxel = votos de la clase ganadora / votos totales')
    ax.set_ylabel('Vóxeles (escala log)')
    ax.set_title(f'Confianza por vóxel (n = {len(conf):,}; media {res["confianza_media"]:.3f})'.replace(',', '.'))
    fig.tight_layout(); fig.savefig(figs / 'p4_hist_confianza.png', dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4))
    # Votos enteros: una barra por valor hasta 100; lo que pasa de 100 va en la última barra.
    ax.hist(np.minimum(t, 101), bins=np.arange(0.5, 102.5, 1), color='#7a5aa6')
    ax.set_yscale('log')
    ax.axvline(np.median(t), color='k', ls='--', lw=1, label=f'mediana = {np.median(t):.0f}')
    ax.set_xlabel('Votos por vóxel (la última barra agrupa los vóxeles con más de 100)')
    ax.set_ylabel('Vóxeles (escala log)')
    ax.set_title('Votos acumulados por vóxel (solo vóxeles con votos)')
    ax.legend(); fig.tight_layout(); fig.savefig(figs / 'p4_hist_votos.png', dpi=150); plt.close(fig)
    return res


# --------------------------------------------------------------------- 4
def efecto_min_votes(votes, n_total, out, figs):
    total = votes.sum(axis=1)
    ganadora = votes.argmax(axis=1)
    filas, res = [], {}
    base = int((total >= 1).sum())
    for k in MIN_VOTES:
        m = total >= k
        cuenta = np.bincount(ganadora[m], minlength=N)
        n = int(m.sum())
        conf = (votes[m].max(axis=1) / total[m]).mean() if n else float('nan')
        filas.append([k, n, pct(n, n_total), base - n] + cuenta.tolist() +
                     [pct(cuenta[c], n) for c in range(N)] + [float(conf)])
        res[k] = dict(voxeles_con_clase=n, pct_del_total=pct(n, n_total), perdidos_vs_k1=base - n,
                      reparto_pct={CLASES[c]: pct(cuenta[c], n) for c in range(N)},
                      confianza_media=float(conf))
    cab = (['min_votes', 'voxeles_con_clase', 'pct_del_total', 'perdidos_vs_k1'] +
           [f'n_{c}' for c in CLASES] + [f'pct_{c}' for c in CLASES] + ['confianza_media'])
    escribir_csv(out / 'efecto_min_votes.csv', cab, filas)
    print('\nEfecto de min_votes (vóxeles que conservan clase; reparto entre ellos):')
    for f in filas:
        reparto = ' '.join(f'{CLASES[c][:4]} {f[4 + N + c]:.1f}' for c in range(N))
        print(f'  k={f[0]}: {f[1]:>9} vóxeles ({f[2]:.1f} % del total, -{f[3]}) | {reparto} | conf {f[-1]:.3f}')

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ks = [str(k) for k in MIN_VOTES]
    base_bar = np.zeros(len(MIN_VOTES))
    for c in range(N):
        vals = np.array([f[4 + N + c] for f in filas])
        axs[0].bar(ks, vals, bottom=base_bar, color=COLORES[c] / 255, label=CLASES[c])
        base_bar += vals
    axs[0].set_xlabel('min_votes'); axs[0].set_ylabel('% de los vóxeles con clase')
    axs[0].set_title('Reparto de clases'); axs[0].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
    axs[1].bar(ks, [f[1] for f in filas], color='#2b6f8a')
    for i, f in enumerate(filas):
        axs[1].text(i, f[1], f'{f[2]:.1f} %', ha='center', va='bottom', fontsize=8)
    axs[1].set_xlabel('min_votes'); axs[1].set_ylabel('Vóxeles con clase')
    axs[1].set_title('Vóxeles que se conservan (% sobre el total del mapa)')
    fig.tight_layout(); fig.savefig(figs / 'p4_min_votes.png', dpi=150); plt.close(fig)
    return res


# --------------------------------------------------------------------- 6
def vistas_mapa(c, votes, figs, max_puntos=1_500_000, semilla=0):
    """Vistas aérea y lateral con matplotlib (alternativa reproducible a CloudCompare)."""
    total = votes.sum(axis=1)
    etiqueta = votes.argmax(axis=1)
    color = COLORES[etiqueta].copy()
    color[total == 0] = GRIS_SIN_VOTOS
    # Recorte de valores extremos (puntos sueltos lejos del mapa) para encuadrar bien.
    lo, hi = np.percentile(c, 0.2, axis=0), np.percentile(c, 99.8, axis=0)
    dentro = np.all((c >= lo) & (c <= hi), axis=1)
    idx = np.flatnonzero(dentro)
    rng = np.random.default_rng(semilla)
    if len(idx) > max_puntos:
        idx = rng.choice(idx, max_puntos, replace=False)

    leyenda = [plt.Line2D([], [], marker='s', ls='', color=COLORES[i] / 255, label=CLASES[i]) for i in range(N)]
    leyenda.append(plt.Line2D([], [], marker='s', ls='', color=GRIS_SIN_VOTOS / 255, label='sin votos'))

    def dibujar(x, y, orden, titulo, xl, yl, nombre, tam):
        idx_o = idx[np.argsort(orden[idx])]            # lo más cercano al observador, encima
        fig, ax = plt.subplots(figsize=(9, 7) if nombre.endswith('arriba.png') else (10, 4.5))
        ax.scatter(x[idx_o], y[idx_o], c=color[idx_o] / 255, s=tam, marker='s', linewidths=0, rasterized=True)
        ax.set_aspect('equal'); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(titulo)
        ax.legend(handles=leyenda, fontsize=7, loc='upper right', framealpha=0.9)
        fig.tight_layout(); fig.savefig(figs / nombre, dpi=170); plt.close(fig)

    dibujar(c[:, 0], c[:, 1], c[:, 2], 'Mapa semántico, vista aérea (frame odom)', 'x (m)', 'y (m)',
            'p4_mapa_arriba.png', 0.9)
    # Lateral: se elige el eje horizontal más largo; lo más cercano a la cámara va encima.
    ext = hi - lo
    eje, prof = (0, 1) if ext[0] >= ext[1] else (1, 0)
    dibujar(c[:, eje], c[:, 2], -c[:, prof], f'Mapa semántico, vista lateral (eje {"xy"[eje]} frente a z)',
            f'{"xy"[eje]} (m)', 'z (m)', 'p4_mapa_lateral.png', 0.6)
    return dict(puntos_dibujados=int(len(idx)), recorte_percentiles=[0.2, 99.8])


# --------------------------------------------------------------------- 7
def plano_suelo(c, votes, min_votes=3):
    """Ajusta un plano z = a*x + b*y + d a los vóxeles de suelo.

    Sirve para ver si el mapa está inclinado respecto al frame odom (inclinación del
    frame inicial o deriva vertical de la odometría). No es una evaluación de la
    segmentación: solo describe la geometría del mapa.
    """
    total = votes.sum(axis=1)
    m = (votes.argmax(axis=1) == 3) & (total >= min_votes)
    p = c[m]
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    (a, b, d), *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
    resid = p[:, 2] - A @ np.array([a, b, d])
    pendiente = float(np.hypot(a, b))
    res = dict(voxeles_suelo=int(m.sum()), min_votes=min_votes, a_dz_dx=float(a), b_dz_dy=float(b),
               inclinacion_grados=float(np.degrees(np.arctan(pendiente))),
               residuo_std_m=float(resid.std()), residuo_p5_p95_m=[float(x) for x in np.percentile(resid, [5, 95])],
               z_p5_p95_m=[float(x) for x in np.percentile(p[:, 2], [5, 95])])
    print(f'\nPlano del suelo ({res["voxeles_suelo"]} vóxeles, ≥{min_votes} votos): inclinación '
          f'{res["inclinacion_grados"]:.1f}°, residuo std {res["residuo_std_m"]:.2f} m, '
          f'z entre {res["z_p5_p95_m"][0]:.1f} y {res["z_p5_p95_m"][1]:.1f} m (p5-p95)')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True, type=Path, help='carpeta outputs/<fecha> con el .npz y el stats.json')
    ap.add_argument('--output', default=Path('outputs/eval'), type=Path, help='CSV y JSON de resultados')
    ap.add_argument('--figures', default=Path('docs/figuras'), type=Path, help='PNG de salida')
    ap.add_argument('--no-render', action='store_true', help='no dibujar las vistas del mapa (más rápido)')
    args = ap.parse_args()

    stats = json.loads((args.run_dir / 'semantic_map_stats.json').read_text(encoding='utf-8'))
    d = np.load(args.run_dir / 'semantic_map.npz')
    votes, centroides = d['votes'], d['centroids']
    print(f'Mapa: {len(votes)} vóxeles de {float(d["voxel_size"])} m, parámetros {stats.get("parameters")}')
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    resumen = dict(run_dir=str(args.run_dir), voxel_size=float(d['voxel_size']))
    resumen['clases'] = tabla_clases(votes, stats, args.output)
    resumen['confianza_votos'] = confianza_y_votos(votes, args.output, args.figures)
    resumen['min_votes'] = efecto_min_votes(votes, len(votes), args.output, args.figures)
    resumen['pasada'] = {k: stats.get(k) for k in
                         ['clouds_received', 'pairs_processed', 'pairs_without_motion_compensation',
                          'points_in', 'points_observed', 'time_ms_mean', 'time_ms_p95']}
    if stats.get('points_in'):
        resumen['pasada']['pct_puntos_en_foto'] = pct(stats['points_observed'], stats['points_in'])
    resumen['plano_suelo'] = plano_suelo(centroides, votes)
    if not args.no_render:
        resumen['render'] = vistas_mapa(centroides, votes, args.figures)
    (args.output / 'analisis_mapa.json').write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nResultados en {args.output}/ y figuras en {args.figures}/')


if __name__ == '__main__':
    main()
