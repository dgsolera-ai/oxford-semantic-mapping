# Resultados de la parte 1

Pruebas realizadas el 26 de noviembre de 2026. Responsable: Carlos Pérez Amat.

## Datos y selección de secuencia

Se descargaron 40 imágenes originales de cam0 del Oxford Spires Dataset, repartidas uniformemente en el tiempo: 12 de Keble College 01, 12 de Keble College 02, 8 de Observatory Quarter 01 y 8 de Christ Church 01. El muestreo se hizo antes de ejecutar el modelo. Cada fotografía tiene un manifiesto con archivo de origen y CRC32. No se utilizan imágenes sintéticas para los resultados de segmentación.

La grabación citada por Dennis, `1710255615_2024-03-12-15-00-16`, corresponde a **2024-03-12-keble-college-02**. La identidad se comprobó en el árbol público de rosbags de Oxford. Esta secuencia se mantiene para la integración del grupo.

| Secuencia | Muestra | Observación visual |
|---|---:|---|
| Keble College 01 | 12 | Patios, árboles, arbustos, pasillos e interiores oscuros |
| Keble College 02 | 12 | Fachadas, césped, arbustos, caminos y entrada a un interior oscuro |
| Observatory Quarter 01 | 8 | Fachadas de distintos tipos, vegetación, calle y numerosos aparcabicicletas |
| Christ Church 01 | 8 | Arquitectura, patios, personas y cambios fuertes de iluminación e inclinación |

**Selección para explorar variedad urbana: Observatory Quarter 01.** Dentro de la muestra revisada combina las principales superficies con bicicletas y calle. **Selección de integración: Keble College 02**, para utilizar los mismos datos que Dennis. La primera es una recomendación de experimento; no se ha cambiado la secuencia del equipo ni el tópico acordado. No se afirma que sea la secuencia más variada de las 24 del dataset, ya que se han comparado cuatro.

El archivo `sequence_comparison.csv` describe la proporción de píxeles predichos y la presencia de clases por imagen. El umbral de presencia es 0,05 % de los píxeles. Es una medida descriptiva de las predicciones, no una anotación de la escena ni una métrica de exactitud. Por ejemplo, la fracción media predicha como vehículo es 7,26 % en Observatory y 0,24 % en Keble 02; la revisión visual confirma abundancia de bicicletas en Observatory, pero no valida cada píxel de esas máscaras.

## Entorno y protocolo

- Imagen Docker de la asignatura `robotica_inteligente_grado:latest`, Ubuntu 24.04 y ROS 2 Jazzy.
- NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB; controlador 566.14.
- Python 3.12.3, PyTorch 2.6.0+cu124, Transformers 4.46.3, OpenCV 4.6.0.
- SegFormer B0 Cityscapes, revisión `21b3847fae21ddee674abd31129307b6a1235bd9`, FP32.
- Lote de una imagen, cinco inferencias de calentamiento y tres repeticiones por imagen.
- CUDA sincronizada; lectura/escritura de archivos y carga del modelo excluidas del tiempo.

Se compararon dos resoluciones internas manteniendo salida 1440 × 1080 y el mismo checkpoint. No se ejecutaron otros modelos en paralelo sobre la GPU durante estas mediciones. La variación del equipo portátil y la carga general pueden afectar a los tiempos; las repeticiones no constituyen una prueba de capacidad sostenida durante toda una grabación.

## Tiempo por imagen

Resultados de las 12 imágenes de Keble 02: 36 mediciones por configuración y tratamiento geométrico.

| Entrada de la red | Tratamiento | Media (ms) | Mediana (ms) | P95 (ms) | 1000/media (img/s) |
|---|---|---:|---:|---:|---:|
| 768 × 576 | Fisheye original | 53,55 | 50,92 | 64,85 | 18,67 |
| 768 × 576 | Rectificar y devolver etiquetas | 57,11 | 55,68 | 68,66 | 17,51 |
| 1024 × 768 | Fisheye original | 75,91 | 72,95 | 94,14 | 13,17 |
| 1024 × 768 | Rectificar y devolver etiquetas | 77,79 | 76,40 | 90,33 | 12,86 |

El pico de memoria asignada por PyTorch fue 279,95 MiB a 768 × 576 y 474,97 MiB a 1024 × 768. No representa el consumo total de la GPU.

Se mantiene **768 × 576 sobre la imagen original** como configuración predeterminada por su menor coste y por conservar todo el campo de visión. La resolución mayor queda disponible para la comparación de calidad con anotaciones. Su superioridad en exactitud no se ha demostrado.

La cámara publica a 20 Hz. Los 18,67 img/s medidos no garantizan procesar todos los fotogramas a velocidad original. El nodo descarta imágenes antiguas cuando es necesario. El mapa completo añadirá el coste de proyección, sincronización y acumulación; no se extrapola esta cifra a la frecuencia final del sistema.

## Efecto fisheye

Se usa la calibración oficial de cam0 y `balance=0`. La comparación se realiza después de devolver la máscara rectificada a la geometría original y solo en el soporte común.

| Entrada de la red | Píxeles con cobertura común | Discrepancia total | Centro | Borde |
|---|---:|---:|---:|---:|
| 768 × 576 | 76,17 % | 6,78 % | 7,06 % | 6,64 % |
| 1024 × 768 | 76,17 % | 5,48 % | 3,52 % | 6,44 % |

El 23,83 % restante de los píxeles originales queda fuera de la cobertura utilizable de esta vista rectificada y recibe etiqueta 0. Las discrepancias incluyen cambios de escala, interpolación, campo visible y contexto de la red; no aíslan una única causa óptica.

En dos de las imágenes interiores oscuras, la discrepancia a 768 × 576 supera el 20 %. Es evidencia de inestabilidad entre tratamientos en esas escenas. No permite concluir cuál de las dos predicciones es correcta.

## Revisión cualitativa y límites

En las muestras exteriores se observan regiones coherentes de fachada, camino y arbustos. Se ven errores en límites finos, mobiliario y zonas oscuras. Las imágenes interiores contienen píxeles predichos como vegetación o vehículo en posiciones visualmente dudosas. Son fallos que deben incluirse en la discusión.

La matriz de confusión, precisión por clase y mIoU no se calculan sin etiquetas de referencia. Esa anotación corresponde a Paulino. Las máscaras producidas y los manifiestos permiten hacer esa evaluación sin repetir la extracción. No se han inventado valores de exactitud.

## Comprobaciones de software

- Las seis pruebas originales de Dennis siguen pasando.
- Ocho pruebas adicionales comprueban clases, colores, compatibilidad con su proyección, retorno geométrico de la rectificación y tratamiento de entradas incompatibles.
- Las 14 pruebas pasan en Windows y dentro del Docker de la asignatura.
- El paquete compila con `colcon` dentro de ROS 2 Jazzy.
- Una prueba real publica un JPEG como `CompressedImage`, ejecuta SegFormer en CUDA y recibe `Image mono8` por ROS. Verifica cabecera original, dimensiones, IDs y número de bytes. Resultado: PASS.
- Se extrajeron 12 fotografías de la rosbag completa. En la prueba final de reproducción de un fragmento real se recibieron 40 etiquetas para 40 imágenes a velocidad 0,25×. El calentamiento inicial evita trasladar la inicialización de CUDA al primer fotograma.

Los CSV/JSON completos y las imágenes de cada experimento se entregan en la carpeta de validación. El estado de la prueba adicional de reproducción desde rosbag se recoge en `validacion_rosbag.md`.

## Qué sigue perteneciendo al trabajo del grupo

Joel debe completar el mapa global, sincronización, TF, votación, RViz y el comando único del sistema. Paulino debe anotar referencias, medir exactitud, evaluar la nube y ensamblar la memoria. La prueba de este módulo no certifica un mapa 3D completo ni sustituye la demostración conjunta en el laboratorio.
