# Parte 4 · Evaluación del mapa semántico 3D

Responsable: Paulino Sanchiz Martínez. 13 de diciembre de 2026.

Mide la calidad de la segmentación (Parte 1) y analiza el mapa que construye la Parte 3.
No modifica el código de las partes 1, 2 y 3. Los números de este documento salen de
`scripts/evaluate_segmentation.py` y `scripts/analyze_map.py`; los CSV/JSON originales están en
[`docs/evidencias/parte4/`](evidencias/parte4/).

## Estado

| Tarea | Estado |
|---|---|
| A · Evaluar la segmentación (confusión, IoU, mIoU) | **Hecha** con 12 fotos de Keble College 02 etiquetadas a mano, en dos configuraciones (768 × 576 y 1024 × 768). |
| B · Analizar el mapa 3D | **Hecha** con la pasada completa `outputs/20261209-113551`. |
| Figuras del mapa con CloudCompare | Hechas (lateral, aérea y detalle, ver §2.5). |

---

## 1. Tarea A · Segmentación frente a referencia manual

### Protocolo

1. Extraer las 12 fotos de Carlos (una cada 25 s desde el segundo 10) de la rosbag de Keble College 02:
   `python3 scripts/extract_images.py <bag> --output data/eval/imagenes --start 10 --interval 25 --count 12`
2. Segmentarlas con la configuración del nodo (768 × 576) y con la alternativa (1024 × 768), en carpetas distintas:
   `python3 scripts/segment_images.py data/eval/imagenes --output data/eval/pred_768 --model data/models/segformer-b0-cityscapes --local-files-only`
   `python3 scripts/segment_images.py data/eval/imagenes --output data/eval/pred_1024 --width 1024 --height 768 --model data/models/segformer-b0-cityscapes --local-files-only`
3. Etiquetar a mano en `data/eval/referencia/` (PNG 1440 × 1080, un canal, valores 0-5, mismo nombre que la foto)
   siguiendo las reglas de `classes.yaml`: cielo, postes, vallas, señales y muros sueltos = 0; césped y tierra = suelo (3).
   Opcionalmente, `255` marca píxeles dudosos que no se evalúan.
4. Evaluar cada configuración:
   `python3 scripts/evaluate_segmentation.py --pred data/eval/pred_768 --ref data/eval/referencia --output outputs/eval/768 --figure docs/figuras/p4_confusion_768.png`
   y lo mismo con `1024`.

Las máscaras predichas son `<n>_<foto>_raw_labels.png`; el script las empareja solo con `<foto>.png`.

### Resultados

Referencia: 12 fotos de Keble College 02 etiquetadas a mano con polígonos (labelme), 18.662.400 píxeles en total. Ningún píxel se marcó como `ignorar`
(la suma de la matriz coincide con 12 × 1440 × 1080). Evaluado en una RTX 3050 Laptop de 4 GB, FP32, lote 1.

| Clase | Píxeles ref. | IoU 768 × 576 | IoU 1024 × 768 |
|---|---:|---:|---:|
| sin_clase | 3.339.426 | 0,5672 | 0,5377 |
| edificio | 8.785.181 | 0,7637 | 0,7594 |
| vegetación | 411.425 | 0,3704 | 0,3190 |
| suelo | 6.090.145 | 0,8058 | 0,7827 |
| persona | 0 | — | — |
| vehículo | 36.223 | 0,3761 | 0,4220 |
| **mIoU** (5 clases presentes en la referencia) | | **0,5766** | **0,5642** |
| Precisión por píxel | | 0,8391 | 0,8259 |

Tiempo por imagen, medido con `segment_images.py` sobre las mismas 12 fotos (36 mediciones por configuración, 5 pasadas de calentamiento):

| Resolución interna | Media ms | P95 ms | img/s | Pico de memoria PyTorch |
|---|---:|---:|---:|---:|
| 768 × 576 | 56,04 | 59,62 | 17,84 | 279,94 MiB |
| 1024 × 768 | 100,63 | 109,59 | 9,94 | 474,97 MiB |

Los tiempos son de una RTX 3050 Laptop; los de la Parte 1 (53,55 y 75,91 ms) son de una RTX 4060 Laptop, por eso no coinciden. El pico de memoria sí coincide exactamente con el de la Parte 1.

Matrices de confusión: `figuras/p4_confusion_768.png` y `figuras/p4_confusion_1024.png`. CSV y JSON en
`evidencias/parte4/segmentacion_768/` y `evidencias/parte4/segmentacion_1024/`.

![Confusión 768](figuras/p4_confusion_768.png)
![Confusión 1024](figuras/p4_confusion_1024.png)

**Comparación de configuraciones**
- **1024 × 768 no mejora a 768 × 576**: mIoU 0,564 frente a 0,577 y precisión por píxel 0,826 frente a 0,839, con casi el doble de tiempo (100,6 frente a 56,0 ms). Con solo 12 fotos y sin medir la incertidumbre, una diferencia de 1,2 puntos de mIoU no permite decir que 768 sea mejor, solo que 1024 no compensa su coste. Esto respalda la elección de la Parte 1.
- La única clase donde 1024 sale por delante es vehículo (0,422 frente a 0,376), pero hay solo 36.223 píxeles de referencia (0,19 % del total) y no es una diferencia fiable.

**Por clase (768 × 576)**
- **Mejores: suelo (0,806) y edificio (0,764)**, las dos clases con más píxeles.
- **Peor: vegetación (0,370).** El recall es alto (0,895) pero la precisión baja (0,387): el modelo predice 950.473 píxeles de vegetación frente a 411.425 en la referencia (2,3 veces más). De lo que predice como vegetación, el 38,7 % es suelo en la referencia y el 19,3 % edificio. El 6,0 % del suelo de la referencia se predice como vegetación (8,6 % a 1024 × 768). Hipótesis sin comprobar: el modelo etiqueta partes del césped como vegetación y no como terreno, y las zonas de edificio cubiertas de plantas o con arbustos delante también se le van a vegetación.
- **sin_clase (0,567) frente a edificio:** la mayor confusión fuera de la diagonal es de 953.303 píxeles de `sin_clase` en la referencia predichos como edificio (28,5 % de `sin_clase`). Hay dos explicaciones que esta evaluación no puede separar: que el modelo extienda «edificio» sobre tejados, chimeneas o bordes con el cielo, y que la referencia, hecha con polígonos gruesos, deje sin dibujar parte de esas zonas. También hay 444.664 píxeles de edificio predichos como `sin_clase`. Parte de este error es, por tanto, ruido de la etiqueta manual.
- **vehículo (0,376):** el 24,3 % de sus píxeles de referencia se predicen como edificio. Con 36.223 píxeles en pocas fotos, es un indicio y no una medida.
- **persona:** no se etiquetó ninguna persona y el modelo predice 4.424 píxeles (0,02 % del total). La clase queda fuera del mIoU, así que **no se puede evaluar** con estas 12 fotos.

**Criterio de etiquetado**: el cielo no se dibuja (queda en `sin_clase`, igual que postes, señales y vallas según `classes.yaml`); el césped y el camino son `suelo`; arbustos y setos son `vegetacion`; los polígonos de edificio siguen el contorno de tejados y chimeneas. En la foto de interior, las paredes de ladrillo y el arco son `edificio` y las baldosas son `suelo`; el techo, las escaleras y los carteles quedan sin dibujar (`sin_clase`).

### Precauciones al interpretar

- Con solo 8-12 imágenes de una misma secuencia, el IoU de las clases con pocos píxeles (persona, vehículo) será muy ruidoso. Una clase que no esté en la referencia queda fuera del mIoU (así lo pide el encargo) y el script lo avisa.
- La comparación 768 × 576 frente a 1024 × 768 cierra la pregunta que dejó abierta la Parte 1 (`resultados_parte1.md`: «su exactitud frente a 1024 × 768 queda pendiente de la anotación»). El resultado está en la sección anterior.
- Hay que etiquetar siguiendo la agrupación de clases del grupo, no la de Cityscapes; si no, se contaría como error del modelo una decisión de clases.

---

## 2. Tarea B · Análisis del mapa 3D

### 2.1 Pasada analizada

Pasada completa del 9 de diciembre de 2026 (`outputs/20261209-113551`): 3.006 nubes recibidas y 3.005 parejas
nube-imagen procesadas, vóxel de 0,10 m, `min_votes = 1`. De los 173.132.184 puntos de LiDAR de entrada, 56.707.529 cayeron dentro de la foto
de cam0 (32,8 %); solo esos puntos votan. Se descarta la pasada del 2 de diciembre (parcial, 349 parejas) y la del 9 de
diciembre a las 11:11 (interrumpida, sin mapa guardado).

### 2.2 Vóxeles por clase

El mapa tiene 3.236.503 vóxeles, de los que 2.073.182 (64,1 %) recibieron algún voto y 1.163.321 (35,9 %) ninguno.
El JSON de la Parte 3 suma ambos grupos en `voxels_per_class["0"]`; aquí se separan, y el recuento coincide con el suyo
(el script lo comprueba).

| Clase | Vóxeles | % de los votados | % del total |
|---|---:|---:|---:|
| sin_clase | 24.266 | 1,17 | 0,75 |
| edificio | 1.183.051 | 57,06 | 36,55 |
| vegetacion | 170.347 | 8,22 | 5,26 |
| suelo | 684.445 | 33,01 | 21,15 |
| persona | 1.083 | 0,05 | 0,03 |
| vehiculo | 9.990 | 0,48 | 0,31 |
| **sin votos** (ninguna foto los vio) | 1.163.321 | — | 35,94 |
| TOTAL | 3.236.503 | 100,00 | 100,00 |

- **Un tercio del mapa no tiene clase por falta de observación, no porque el modelo dijera «sin clase».** Solo se usa cam0 (la cámara delantera) y solo el 32,8 % de los puntos cae en la foto; el LiDAR ve 360°. Es coherente con la limitación «solo se usa cam0» de la Parte 3.
- **El mapa es mayoritariamente edificio (57,1 %) y suelo (33,0 %)**, lo esperable en un patio rodeado de fachadas. Es un reparto de predicciones, no una medida de acierto.
- **Vegetación 8,2 %.** El césped cuenta como suelo (Cityscapes lo llama `terrain`), así que no suma aquí.
- **Persona (1.083 vóxeles, 0,05 %) y vehículo (9.990, 0,48 %) son clases casi vacías**; cualquier métrica sobre ellas se apoya en muy pocos datos.

### 2.3 Confianza y votos por vóxel

Confianza = votos de la clase ganadora / votos totales del vóxel, solo vóxeles con votos.

| Medida | Valor |
|---|---:|
| Confianza media | 0,951 |
| Confianza mediana | 1,0 |
| Vóxeles con confianza 1 | 80,4 % |
| Vóxeles con confianza < 0,6 | 3,8 % |
| Votos por vóxel: media / mediana / p95 / máx. | 27,4 / 8 / 112 / 1.170 |
| Vóxeles con un solo voto | 5,6 % |
| Vóxeles con menos de 5 votos | 36,7 % |

![Confianza](figuras/p4_hist_confianza.png)
![Votos](figuras/p4_hist_votos.png)

| Votos por vóxel | Vóxeles | % de los votados | Confianza media | % con confianza 1 |
|---|---:|---:|---:|---:|
| 1 | 115.441 | 5,6 % | 1,000 | 100,0 % |
| 2 | 401.107 | 19,3 % | 0,997 | 99,3 % |
| 3-4 | 244.114 | 11,8 % | 0,958 | 90,5 % |
| 5-9 | 295.183 | 14,2 % | 0,947 | 83,4 % |
| 10-49 | 684.385 | 33,0 % | 0,931 | 71,6 % |
| 50+ | 332.952 | 16,1 % | 0,918 | 59,2 % |

- **La confianza media alta (0,951) es engañosa.** Un vóxel con 1-2 votos tiene confianza casi 1 por construcción (1,000 con un voto), mientras que los de 50 o más votos bajan a 0,918, y solo el 59,2 % de ellos tiene confianza 1.
- **Confianza alta significa que las vistas coinciden, no que acierten.** Si la red falla igual desde todos los ángulos (mismo muro mal clasificado siempre), el vóxel sale con confianza 1 y es incorrecto. Solo la referencia manual puede medir el acierto.
- **Los votos son pocos en muchos vóxeles** (mediana 8; 36,7 % con menos de 5), así que la «votación entre varias vistas» de la Parte 3 apenas actúa en buena parte del mapa.
- **Confianza media por clase ganadora:** edificio 0,969, suelo 0,952, vehículo 0,933, vegetación 0,853, sin_clase 0,762, persona 0,685. Vegetación, sin_clase y persona son las clases donde las vistas más discrepan.

#### Qué clase compite con la ganadora

Un 19,6 % de los vóxeles votados (405.388) recibió votos de al menos dos clases. Segunda clase más votada, por clase ganadora (vóxeles; `·` = 0):

| ganadora \ segunda | sin_clase | edificio | vegetacion | suelo | persona | vehiculo |
|---|---:|---:|---:|---:|---:|---:|
| **sin_clase** | · | 10.706 | 953 | 1.692 | 14 | 275 |
| **edificio** | 65.065 | · | 51.502 | 35.629 | 1.717 | 19.992 |
| **vegetacion** | 3.148 | 25.127 | · | 50.986 | 67 | 1.847 |
| **suelo** | 10.697 | 25.331 | 94.541 | · | 962 | 2.333 |
| **persona** | 20 | 266 | 88 | 327 | · | 27 |
| **vehiculo** | 183 | 834 | 472 | 580 | 7 | · |

- **El par más disputado es suelo ↔ vegetación** (94.541 vóxeles ganados por suelo con vegetación de segunda, 50.986 al revés): el borde entre césped (suelo) y arbustos o setos.
- **Edificio con sin_clase de segunda** (65.065) y **con vegetación de segunda** (51.502): probablemente bordes de fachada con cielo, muros y vallas (que van a 0) y con árboles o setos delante. Es una hipótesis; no se ha comprobado sobre las imágenes.
- **Edificio con vehículo de segunda** (19.992) es compatible con la limitación de la Parte 3 de que no se modela la oclusión (un punto tras un objeto puede heredar la clase del objeto delantero). Tampoco está comprobado.
- **Empates:** 29.482 vóxeles (1,42 %). En un empate gana el ID más bajo (`argmax`), de modo que `sin_clase` (0) gana a cualquier otra clase.

### 2.4 Efecto de `min_votes` (sin repetir la pasada)

Se recalcula con los votos guardados en el `.npz`. «Vóxeles con clase» son los que tienen al menos `min_votes` votos; el resto quedaría como `sin_clase` en el mapa guardado. El reparto es entre los vóxeles que conservan la clase.

| `min_votes` | Vóxeles con clase | % del mapa | Perdidos vs. 1 | edificio | vegetación | suelo | sin_clase | vehículo | persona | Confianza media |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.073.182 | 64,1 % | 0 | 57,1 % | 8,2 % | 33,0 % | 1,17 % | 0,48 % | 0,052 % | 0,951 |
| 2 | 1.957.741 | 60,5 % | 115.441 | 56,3 % | 8,0 % | 34,2 % | 1,11 % | 0,44 % | 0,052 % | 0,948 |
| 3 | 1.556.634 | 48,1 % | 516.548 | 56,7 % | 8,4 % | 33,5 % | 0,98 % | 0,42 % | 0,052 % | 0,935 |
| 5 | 1.312.520 | 40,6 % | 760.662 | 56,3 % | 8,1 % | 34,3 % | 0,77 % | 0,41 % | 0,056 % | 0,931 |

![min_votes](figuras/p4_min_votes.png)

- **Exigir más votos quita muchos vóxeles pero casi no cambia el reparto de clases.** Con `min_votes = 3` se pierde el 24,9 % de los vóxeles votados (con 2, el 5,6 %; con 5, el 36,7 %) y edificio, suelo y vegetación se mueven menos de un punto porcentual.
- **La confianza media baja al subir `min_votes`** (0,951 con 1, 0,931 con 5), al revés de lo que se esperaría. Se van primero los vóxeles de 1-2 votos, que tenían confianza ≈ 1 por construcción (§2.3). La confianza no sirve como criterio de calidad.
- **No podemos decir si el mapa con `min_votes` alto es más correcto**: no hay referencia en 3D. Lo único medible es el compromiso: más limpio frente a menos cobertura. Elegir el valor es una decisión del grupo.

### 2.5 Figuras del mapa

Generadas con `analyze_map.py` (matplotlib, reproducibles). Color por clase ganadora; gris claro = vóxeles sin votos.

![Vista aérea](figuras/p4_mapa_arriba.png)
![Vista lateral](figuras/p4_mapa_lateral.png)

Capturas de `semantic_map.ply` en CloudCompare, coloreado por clase (rojo = edificio, verde = vegetación, marrón = suelo, azul = vehículo, gris = sin clase, que incluye los vóxeles sin votos):

![Vista lateral](figuras/p4_cc_lateral.png)
![Vista aérea](figuras/p4_cc_aerea.png)
![Detalle de fachada con vegetación](figuras/p4_cc_detalle.png)

### 2.6 Observación: el suelo del mapa no es horizontal

En la vista lateral el suelo sube de izquierda a derecha. Se ha ajustado un plano a los 521.712 vóxeles de suelo con al menos 3 votos:
inclinación de **8,0°** respecto al plano horizontal del frame `odom`, con z entre -12,2 y -2,1 m (percentiles 5-95) y desviación del residuo de 0,83 m.

Un patio universitario debería ser casi llano, así que esto apunta a un problema de la geometría y no de la segmentación. Hay dos causas posibles, sin distinguir: (a) el frame `odom` de rko_lio se inicializa con el primer escaneo (el log dice «Odometry map frame initialized with first lidar scan») y no está alineado con la gravedad, y (b) deriva vertical de la odometría. Habría que comparar con el desnivel real o con la trayectoria de referencia del dataset antes de afirmarlo. El residuo de 0,83 m mezcla además aceras, bordillos y fachadas clasificadas como suelo.
No es un fallo de las partes 1-3 por sí mismo.

**Comprobación posterior.** Se repitió la pasada completa con `initialization_phase:=true`, que
alinea `odom` con la gravedad usando la IMU al arrancar. rko_lio estimó una inclinación inicial
de 9,4°, pero la del suelo solo bajó a **5,7°** (z entre -2,4 y 4,6 m, p5-p95) y el reparto de
clases cambió menos de un punto. La causa principal es, por tanto, la **deriva vertical de la
odometría** (b), no el arranque. Los resultados de este documento siguen siendo los de la
pasada `20261209-113551`.

---

## 3. Límites de esta evaluación

- No hay etiquetas en 3D: todo lo del mapa describe cómo se comporta la votación, no si las clases son correctas. La exactitud solo se mide en 2D (Tarea A), sobre 12 fotos de una sola secuencia.
- La referencia la ha etiquetado una sola persona con polígonos gruesos; no se ha medido el acuerdo entre anotadores, así que parte de la confusión puede ser ruido de etiquetado.
- Una sola secuencia (Keble College 02) y una sola pasada: no se ha medido la variación entre ejecuciones.
- Los tiempos de la pasada (media 29 ms por nube) salen de `semantic_map_stats.json` de la pasada completa del 9 de diciembre y no se han vuelto a medir aquí.

## 4. Reproducir

```bash
python3 scripts/analyze_map.py --run-dir outputs/20261209-113551 --output outputs/eval --figures docs/figuras
python3 scripts/evaluate_segmentation.py --pred data/eval/pred_768 --ref data/eval/referencia --output outputs/eval/768 --figure docs/figuras/p4_confusion_768.png
python3 -m pytest scripts/test_parte4.py -v
```
