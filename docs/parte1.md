# Parte 1 · Segmentación de imágenes

Responsable: Carlos Pérez Amat. El módulo convierte una imagen RGB en una matriz de clases semánticas. La proyección de Dennis consume directamente esa matriz. El mapa global y la sincronización con LIO corresponden a Joel; la evaluación con anotaciones y la memoria conjunta, a Paulino.

## Interfaz que se mantiene

| Elemento | Contrato |
|---|---|
| Entrada Python | `numpy.ndarray` RGB, `uint8`, forma `(alto, ancho, 3)` |
| Salida Python | `numpy.ndarray` de IDs, `uint8`, forma `(alto, ancho)` |
| Entrada ROS | `/alphasense_driver_ros/cam0/debayered/image/compressed`, `sensor_msgs/CompressedImage` |
| Salida ROS | `/semantic/labels`, `sensor_msgs/Image`, `mono8` |
| Geometría | Coordenadas de la imagen fisheye original, sin recorte ni giro |
| Tiempo | Se copia el `header` original completo, incluidos `stamp` y `frame_id` |
| Clase 0 | Sin clase objetivo, predicción rechazada por umbral o zona sin cobertura |

Se conserva la resolución original de Oxford, 1440 × 1080. El tamaño interno de inferencia es configurable y nunca cambia la geometría de salida. La imagen coloreada es solo una figura; no se pasa a `labels_for_points`.

Un nodo procesa una sola cámara. Para ampliar a cam1/cam2, Joel debe instanciar nodos con tópicos de salida separados y asociar cada uno con su calibración. Mezclar cámaras en `/semantic/labels` impediría saber qué calibración corresponde a cada imagen.

## Modelo y clases

Se usa SegFormer B0 ajustado a Cityscapes. Es un modelo de segmentación semántica con 19 categorías urbanas. Su vocabulario incluye edificio, vegetación, carretera y acera, además de personas y vehículos. Esto permite cubrir superficies extensas del mapa. Un detector de instancias entrenado en COCO no resuelve por sí solo esas superficies; SAM necesitaría además un mecanismo para dar significado a sus máscaras.

Checkpoint: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024`.
Revisión fijada: `21b3847fae21ddee674abd31129307b6a1235bd9`.
No se ha reentrenado el modelo con Oxford. Se usa FP32 y `eval()` con `inference_mode()`.

| ID | Clase del proyecto | RGB | Categorías de Cityscapes |
|---|---|---|---|
| 0 | sin_clase | 128, 128, 128 | cielo, muro, valla, poste, semáforo y señal |
| 1 | edificio | 230, 80, 60 | building |
| 2 | vegetacion | 60, 180, 75 | vegetation |
| 3 | suelo | 170, 140, 100 | road, sidewalk, terrain |
| 4 | persona | 255, 215, 0 | person, rider |
| 5 | vehiculo | 50, 120, 230 | car, truck, bus, train, motorcycle, bicycle |

Los seis IDs y colores originales de Dennis se mantienen. No se añaden señales como nueva clase sin acordar una ampliación de la interfaz. `terrain` incluye terreno bajo según Cityscapes; hierba y arbustos pueden producir transiciones entre suelo y vegetación. Un ciclista puede generar píxeles de persona y de vehículo. `sin_clase` no significa necesariamente que el modelo desconozca el objeto: también recoge clases reconocidas que no están en la lista acordada.

El mapeo se hace por nombre de clase y se valida al cargar los pesos. Un checkpoint ADE20K o COCO se rechaza para impedir que sus números se interpreten como los de Cityscapes.

## Flujo de procesamiento

1. Descomprimir JPEG/PNG con OpenCV y convertir BGR a RGB.
2. Redimensionar internamente y normalizar con los parámetros del checkpoint.
3. Ejecutar SegFormer en el dispositivo solicitado.
4. Interpolar los logits a la resolución original mediante interpolación bilineal.
5. Elegir la categoría con mayor logit y aplicar la tabla de clases.
6. Devolver la matriz `uint8`. En ROS se publica con el `header` original.

El umbral de confianza es 0 por defecto. Si se activa, los píxeles cuya probabilidad máxima queda por debajo del umbral pasan a 0. Esa probabilidad no es una garantía de acierto ni una incertidumbre calibrada.

El nodo usa entrada BEST_EFFORT con profundidad 1, compatible con QoS de sensores. Cuando el cálculo es más lento que la cámara, permite descartar imágenes antiguas. La salida es RELIABLE con profundidad 5. Joel debe configurar su sincronizador para tolerar imágenes ausentes y latencia de inferencia, usando los tiempos de adquisición.

Antes de anunciar que está preparado, el nodo hace una pasada de calentamiento con una matriz vacía del tamaño interno de la red. Esa matriz no se publica ni cuenta como resultado. `warmup_iterations` permite ajustar este calentamiento; evita trasladar la inicialización de CUDA al primer fotograma de la bag.

## Instalación dentro del contenedor de clase

Desde la raíz del repositorio en el contenedor Linux, con GPU expuesta mediante `--gpus all`:

```bash
bash scripts/setup_segmentation.sh cuda
```

Instala PyTorch 2.6.0 con CUDA 12.4 y las dependencias en `/tmp/oxford-semantic-mapping-deps` dentro del contenedor, y descarga los pesos fijados a `data/models/segformer-b0-cityscapes`. No modifica el Python global. La ruta de dependencias se puede configurar con `SEGMENTATION_DEPS` en ambos scripts. Se usa el sistema de archivos de Linux porque instalar miles de archivos de Python en una carpeta de Windows compartida con Docker resultó muy lento. Al recrear el contenedor hay que preparar otra vez sus dependencias. CUDA 12.4 debe ser compatible con el controlador; se ha probado con el controlador 566.14 y RTX 4060 Laptop. Para CPU, usar `cpu`; ese modo no representa el rendimiento de GPU.

Para comandos manuales:

```bash
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="${SEGMENTATION_DEPS:-/tmp/oxford-semantic-mapping-deps}:$PWD/semantic_mapping:${PYTHONPATH:-}"
```

La descarga del modelo se hace una vez, con red. La demo usa `local_files_only=true` para funcionar sin red. Las licencias de los pesos y del dataset son independientes de la licencia del código; consultar sus fuentes oficiales.

## Ejecución de la parte 1

```bash
bash scripts/run_segmentation.sh /ruta/a/la/rosbag 0.25 cuda
```

Compila el paquete, carga el modelo local, espera a que esté preparado y reproduce la bag con reloj simulado. Al terminar detiene el nodo. El factor 0.25 es una configuración conservadora para la demo, no una medida de velocidad del sistema. Para observar la salida desde otra terminal:

```bash
ros2 topic info /semantic/labels --verbose
ros2 topic hz /semantic/labels
```

También se entrega `ros2 launch semantic_mapping segmentation.launch.py params_file:=/ruta/params.yaml`. El lanzamiento general del repositorio conserva la integración pendiente de Joel; no se presenta como un mapa 3D terminado.

## Uso desde Python

```python
import cv2
from semantic_mapping.segmentation import Segmenter
from semantic_mapping.projection import labels_for_points, load_calibration

segmenter = Segmenter(model='data/models/segformer-b0-cityscapes',
                      local_files_only=True, device='cuda')
rgb = cv2.cvtColor(cv2.imread('imagen.jpg'), cv2.COLOR_BGR2RGB)
labels = segmenter.segment(rgb)
calib = load_calibration('data/calibration', 'cam0')
# points debe estar en el frame pandar y corresponder al instante de la imagen.
point_labels = labels_for_points(points, labels, calib)
```

## Extracción de muestras

Desde la bag, preservando tiempo y frame en `manifest.csv`:

```bash
python3 scripts/extract_images.py /ruta/bag --camera cam0 --interval 10 --count 24 --output data/muestras
```

Sin la bag, el muestreador público obtiene solo imágenes seleccionadas del ZIP remoto, comprueba CRC y guarda un manifiesto de procedencia:

```bash
python3 scripts/sample_public_images.py --sequence 2024-03-12-keble-college-02 --count 12 --output data/keble02
```

Las posiciones se reparten uniformemente en la lista temporal de la cámara. No se seleccionan por el resultado del modelo. Las fotos del ZIP público no sustituyen una prueba de sincronización con la bag; permiten validar la segmentación y la geometría de imagen.

## Comparación de configuraciones y fisheye

```bash
bash scripts/download_data.sh
python3 scripts/segment_images.py data/keble02 --output outputs/b0-768 \
  --model data/models/segformer-b0-cityscapes --local-files-only \
  --width 768 --height 576 --warmup 5 --repeats 3 \
  --calibration data/calibration --camera cam0
python3 scripts/segment_images.py data/keble02 --output outputs/b0-1024 \
  --model data/models/segformer-b0-cityscapes --local-files-only \
  --width 1024 --height 768 --warmup 5 --repeats 3 \
  --calibration data/calibration --camera cam0
```

Cada ejecución guarda máscaras PNG de un canal, superposiciones, tiempos por imagen y un resumen JSON. Con calibración compara la imagen original con una rectificada mediante el modelo fisheye de OpenCV. Las etiquetas rectificadas se devuelven a la imagen original usando vecino más próximo. Las zonas sin cobertura reciben 0 y se excluyen de la comparación entre predicciones.

La discrepancia entre ambas predicciones mide sensibilidad a la transformación. **No mide exactitud, IoU ni mejora de calidad.** Hace falta una referencia anotada por Paulino para concluir qué configuración es más precisa. La zona central usada en la comparación es el rectángulo del 50 % central de anchura y altura; el borde es el resto del soporte común.

El cronómetro sincroniza CUDA antes y después de cada inferencia. Incluye preprocesado, transferencias, red, recuperación de resolución y etiquetas en CPU. El tiempo total añade rectificación y retorno geométrico cuando procede. Excluye carga inicial del modelo, calentamiento, lectura/escritura de archivos y transporte ROS. El pico de memoria es memoria asignada por PyTorch, no toda la memoria ocupada por el proceso.

## Verificación

```bash
python3 -m pytest semantic_mapping/test -q
python3 scripts/smoke_ros.py data/keble02/IMAGEN.jpg \
  --model data/models/segformer-b0-cityscapes
```

El segundo comando necesita ROS y CUDA reales. Publica un JPEG y comprueba por el middleware la salida mono8, dimensiones, IDs, tamaño del mensaje y preservación exacta del header.

Los resultados medidos y las limitaciones están en `resultados_parte1.md`.

## Fuentes técnicas

- [SegFormer: artículo original](https://arxiv.org/abs/2105.15203).
- [Checkpoint de NVIDIA](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024).
- [Documentación SegFormer](https://huggingface.co/docs/transformers/model_doc/segformer).
- [Oxford Spires: descripción y secuencias](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/).
- [Archivos públicos de Oxford Spires](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset).
- [Modelo fisheye de OpenCV](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html).
