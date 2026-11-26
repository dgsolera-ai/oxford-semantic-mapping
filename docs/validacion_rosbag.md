# Validación con la grabación real

La parte 1 se comprobó con la rosbag pública de Keble College 02, correspondiente a la secuencia que Dennis identifica como `1710255615_2024-03-12-15-00-16`.

## Integridad y extracción

- Archivo: `1710255615_2024-03-12-15-00-16_0_blurred_filtered_compressed.db3`.
- Tamaño: 11 696 852 992 bytes.
- SHA256 verificado: `12a36d1cdc4db903982013c086826e77aed7243ed0b7ca769bf3f9159486a918`.
- Duración declarada: 299,99 segundos; 140 729 mensajes; 5969 imágenes de cam0.
- Se extrajeron 12 imágenes con `extract_images.py`, desde el segundo 10 y con separación de 25 segundos respecto al primer mensaje de cámara. `manifest.csv` conserva tiempos de bag, tiempos de sensor, frame, dimensiones y tópico.

Fuente: [rosbag pública de Keble College 02](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/tree/main/sequences/2024-03-12-keble-college-02/raw/ros2bag/1710255615_2024-03-12-15-00-16_0).

## Prueba del nodo

Se creó un fragmento de 40 mensajes consecutivos de cam0 a partir del segundo 30. Se conservaron los mensajes serializados y sus tiempos originales; no se generaron imágenes ni cabeceras ficticias.

El fragmento se reprodujo mediante `ros2 bag play --clock --rate 0.25`. El nodo utilizó SegFormer B0 en CUDA dentro de la imagen Docker de la asignatura. Un segundo nodo recibió las etiquetas por ROS y contrastó cada cabecera con la de entrada.

**Resultado final: 40 imágenes de entrada y 40 etiquetas recibidas.** Se verificaron timestamp de adquisición, frame_id, tamaño 1440 × 1080, formato mono8, paso de fila, número de bytes, IDs entre 0 y 5 y ausencia de duplicados.

En la primera prueba, sin calentamiento al arrancar, llegaron 39 de 40 etiquetas. Se añadió una pasada previa para inicializar CUDA antes de aceptar imágenes. La repetición final recibió 40 de 40. Se conservan ambos informes para mostrar la incidencia y su corrección. El calentamiento usa una matriz vacía, no publica datos y no se cuenta como imagen evaluada.

Esta prueba verifica el transporte y contrato del módulo a velocidad de reproducción reducida. No demuestra ausencia de pérdidas a 20 Hz ni valida la sincronización con el LiDAR. Esa integración corresponde a Joel.

## Reproducción de la comprobación

Después de preparar las dependencias y los pesos según `parte1.md`:

```bash
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}:$PWD/semantic_mapping:${PYTHONPATH:-}"
python3 scripts/validate_bag_segmentation.py data/bag/keble02 \
  --model data/models/segformer-b0-cityscapes --output outputs/validacion_rosbag
```

La ejecución produce un fragmento de cámara, un registro de reproducción y `report.json`. Los fragmentos y la bag completa están excluidos de Git.
