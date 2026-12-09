"""PARTE 3 · Mapa semántico 3D por vóxeles con votación (Joel Expósito Bajo).

No es un nodo de ROS: semantic_mapper_node lo usa para acumular las nubes
etiquetadas. Solo depende de numpy, así que se prueba sin el contenedor.

Idea:
  - El espacio se divide en cubos (vóxeles) de lado `voxel_size`.
  - Cada vóxel guarda la suma de sus puntos (para su centroide) y un contador
    de votos por clase.
  - Cada vez que un punto cae en la foto, vota por la clase de su píxel.
    Un mismo vóxel se ve desde muchas posiciones; la clase final es la más votada.
    Así se corrigen errores puntuales de la segmentación y de la sincronización
    (bordes de objetos, personas que pasan...).
  - Los puntos que no caen en la foto añaden geometría pero no votan.
"""
import json

import numpy as np

_OFFSET = 1 << 20          # índices de vóxel en [-2^20, 2^20): ±105 km con 0,1 m
_MASK = (1 << 21) - 1


class VoxelVoteMap:

    def __init__(self, voxel_size, num_classes, initial_capacity=1 << 16):
        if voxel_size <= 0:
            raise ValueError('voxel_size debe ser positivo')
        self.voxel_size = float(voxel_size)
        self.num_classes = int(num_classes)
        self._row_of = {}                      # clave del vóxel -> fila de los arrays
        self._size = 0
        self._sum = np.zeros((initial_capacity, 3), np.float64)
        self._npoints = np.zeros(initial_capacity, np.int64)
        self._votes = np.zeros((initial_capacity, self.num_classes), np.uint32)

    def __len__(self):
        return self._size

    # ------------------------------------------------------------ acumulación
    def voxel_keys(self, points):
        """Clave entera única de 64 bits para el vóxel de cada punto (N, 3)."""
        ijk = np.floor(points / self.voxel_size).astype(np.int64) + _OFFSET
        if ijk.size and (ijk.min() < 0 or ijk.max() > _MASK):
            raise ValueError('Punto fuera del rango representable del mapa')
        return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]

    def integrate(self, points, labels, observed):
        """Añade una nube ya expresada en el frame del mapa.

        points:   (N, 3) coordenadas en el frame del mapa
        labels:   (N,) clase de cada punto
        observed: (N,) bool, True si el punto cayó dentro de la foto (vota)
        """
        points = np.asarray(points, np.float64)
        if len(points) == 0:
            return
        labels = np.asarray(labels, np.int64)
        observed = np.asarray(observed, bool) & (labels >= 0) & (labels < self.num_classes)

        keys, inverse = np.unique(self.voxel_keys(points), return_inverse=True)
        inverse = inverse.reshape(-1)
        n_unique = len(keys)

        rows = np.fromiter((self._row_of.get(k, -1) for k in keys.tolist()),
                           dtype=np.int64, count=n_unique)
        new = rows < 0
        n_new = int(new.sum())
        if n_new:
            self._reserve(self._size + n_new)
            rows[new] = np.arange(self._size, self._size + n_new)
            self._row_of.update(zip(keys[new].tolist(), rows[new].tolist()))
            self._size += n_new

        # Agregamos primero por vóxel de esta nube y luego sumamos al mapa
        # (cada fila aparece una sola vez, así que la suma con índices es segura).
        for d in range(3):
            self._sum[rows, d] += np.bincount(inverse, weights=points[:, d], minlength=n_unique)
        self._npoints[rows] += np.bincount(inverse, minlength=n_unique)
        vote_index = inverse[observed] * self.num_classes + labels[observed]
        votes = np.bincount(vote_index, minlength=n_unique * self.num_classes)
        self._votes[rows] += votes.reshape(n_unique, self.num_classes).astype(np.uint32)

    def _reserve(self, needed):
        capacity = len(self._npoints)
        if needed <= capacity:
            return
        while capacity < needed:
            capacity *= 2
        self._sum = _grow(self._sum, capacity)
        self._npoints = _grow(self._npoints, capacity)
        self._votes = _grow(self._votes, capacity)

    # --------------------------------------------------------------- consulta
    def centroids(self):
        """(M, 3) centroide de los puntos de cada vóxel."""
        n = self._size
        return self._sum[:n] / self._npoints[:n, None]

    def vote_counts(self):
        """(M, num_classes) votos recibidos por cada clase."""
        return self._votes[:self._size].copy()

    def total_votes(self):
        return self._votes[:self._size].sum(axis=1)

    def labels(self, min_votes=1):
        """(M,) clase ganadora de cada vóxel; 0 si tiene menos de `min_votes` votos.

        En caso de empate gana la clase de menor ID (np.argmax).
        """
        votes = self._votes[:self._size]
        labels = votes.argmax(axis=1).astype(np.uint8)
        labels[votes.sum(axis=1) < max(1, min_votes)] = 0
        return labels

    def confidence(self):
        """(M,) fracción de votos de la clase ganadora (0 si no tiene votos)."""
        votes = self._votes[:self._size].astype(np.float64)
        total = votes.sum(axis=1)
        conf = np.zeros(self._size)
        np.divide(votes.max(axis=1), total, out=conf, where=total > 0)
        return conf

    def select(self, min_votes=1, include_unlabeled=True):
        """Vóxeles a publicar/guardar: (centroides, clases, votos totales)."""
        labels = self.labels(min_votes)
        keep = np.ones(len(labels), bool) if include_unlabeled else labels > 0
        return self.centroids()[keep], labels[keep], self.total_votes()[keep]

    # ---------------------------------------------------------------- guardado
    def save(self, ply_path, colors, min_votes=1, include_unlabeled=True, extra_stats=None):
        """Guarda el mapa para la evaluación (Parte 4).

        - <ply_path>: nube binaria con x y z, color RGB, clase y nº de votos
          (se abre con CloudCompare, MeshLab, Open3D...).
        - <base>.npz: centroides, votos por clase, nº de puntos por vóxel.
        - <base>_stats.json: resumen (vóxeles por clase, parámetros, tiempos...).
        Devuelve el diccionario de estadísticas.
        """
        base = ply_path[:-4] if ply_path.endswith('.ply') else ply_path
        points, labels, votes = self.select(min_votes, include_unlabeled)
        write_ply(ply_path, points, labels, votes, colors)

        n = self._size
        np.savez_compressed(base + '.npz', centroids=self.centroids(),
                            votes=self._votes[:n], npoints=self._npoints[:n],
                            labels=self.labels(min_votes), voxel_size=self.voxel_size)

        all_labels = self.labels(min_votes)
        stats = {
            'voxel_size': self.voxel_size,
            'voxels_total': int(n),
            'voxels_saved': int(len(points)),
            'voxels_with_votes': int((self.total_votes() > 0).sum()),
            'voxels_per_class': {int(c): int((all_labels == c).sum())
                                 for c in range(self.num_classes)},
            'mean_confidence_voted': float(self.confidence()[self.total_votes() > 0].mean())
            if n and (self.total_votes() > 0).any() else 0.0,
        }
        if extra_stats:
            stats.update(extra_stats)
        with open(base + '_stats.json', 'w') as f:
            json.dump(stats, f, indent=2)
        return stats


def _grow(array, capacity):
    out = np.zeros((capacity,) + array.shape[1:], array.dtype)
    out[:len(array)] = array
    return out


def write_ply(path, points, labels, votes, colors):
    """PLY binario: x y z (float), red green blue (uchar), label (uchar), votes (uint).

    colors: array (num_classes, 3) uint8 con el color de cada clase.
    """
    colors = np.asarray(colors, np.uint8)
    dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                      ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                      ('label', 'u1'), ('votes', '<u4')])
    data = np.empty(len(points), dtype)
    data['x'], data['y'], data['z'] = points[:, 0], points[:, 1], points[:, 2]
    rgb = colors[labels]
    data['red'], data['green'], data['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    data['label'] = labels
    data['votes'] = np.minimum(votes, np.iinfo(np.uint32).max)
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(points)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'property uchar label\nproperty uint votes\nend_header\n')
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(data.tobytes())
