# Prompt para comprobar el sistema con Claude Code

Si quieres que Claude Code te acompañe en la comprobación:

1. Abre Claude Code en la carpeta del repositorio, con la rama `parte3-integracion` bajada.
2. Copia **todo** el bloque de abajo y pégalo como primer mensaje.
3. Claude irá paso a paso: ejecuta los comandos, te explica qué ha salido, te pide que
   mires RViz o las imágenes cuando haga falta y arregla lo que falle.

---

```text
Hola. Somos un grupo de 4 de Robótica Inteligente (UA, curso 2026/27), Práctica II,
opción 4: mapa semántico 3D con ROS 2 Jazzy a partir de las imágenes y el LiDAR del
Oxford Spires Dataset. El repositorio es este (rama parte3-integracion). Háblame
siempre en castellano.

Reparto:
  Parte 1 - segmentación con SegFormer (Carlos)
  Parte 2 - proyección cámara-LiDAR (Dennis)
  Parte 3 - integración ROS 2 y mapa 3D (Joel)
  Parte 4 - evaluación y memoria (Paulino)

Las partes 1, 2 y 3 están programadas y los 28 tests pasan, pero la Parte 3 NUNCA se ha
ejecutado con la rosbag real, porque Joel no la tiene. Yo sí tengo la bag, el contenedor
Docker de la asignatura y el oxford_spires.yaml de rko_lio de la Práctica I. Quiero que
me ayudes a comprobar que todo funciona con datos reales y a arreglar lo que no funcione.

ANTES DE NADA, lee estos ficheros para entender el sistema:
  README.md
  docs/comprobacion.md   <- la guía que vamos a seguir, paso a paso
  docs/parte3.md         <- arquitectura y decisiones de la Parte 3
  docs/parte1.md, docs/validacion_rosbag.md
  semantic_mapping/semantic_mapping/semantic_mapper_node.py, geometry.py, voxel_map.py,
  projection.py
  semantic_mapping/config/params.yaml, scripts/run.sh, scripts/smoke_mapper.py
Después hazme un resumen corto de lo que vamos a hacer y pregúntame lo que necesites
saber: dónde está la bag, cómo se llama el contenedor, si tengo GPU, etc.

ENTORNO:
- Todo lo de ROS se ejecuta DENTRO del contenedor de la asignatura (ROS 2 Jazzy, rko_lio
  instalado por apt). Si tú estás fuera del contenedor, ejecuta los comandos con
    docker exec <contenedor> bash -lc 'source /opt/ros/jazzy/setup.bash && cd <repo> && ...'
  Pregúntame el nombre del contenedor (en la asignatura suele ser robotica_inteligente_grado)
  y la ruta del repo dentro de él.
- Los procesos largos (rko_lio, ros2 bag play, run.sh) lánzalos en segundo plano,
  guardando la salida en un fichero de log, y lee los logs. No los dejes bloqueando.
- RViz y las imágenes las tengo que mirar yo: cuando haga falta, dime exactamente qué
  tengo que mirar y qué debería ver. Yo te describo lo que veo o te paso capturas.

CÓMO TRABAJAR:
- Sigue docs/comprobacion.md en orden (pasos 0 a 6). En cada paso ejecuta los comandos,
  enséñame lo importante de la salida y compáralo con lo que la guía dice que debería
  salir (✅/❌). No pases al siguiente paso si el actual falla: primero diagnostica.
- Cosas que la Parte 3 da por supuestas y que NO se han podido verificar sin la bag.
  Compruébalas con datos reales:
    1. Que rko_lio publica la nube corregida en /rko_lio/deskewed_scan cuando se lanza
       con publish_deskewed_scan:=true, que su frame_id es el base_frame del
       oxford_spires.yaml y que publica la TF odom -> base_frame.
    2. El frame_id de /hesai/pandar y el base_frame y extrínseco LiDAR->base del
       oxford_spires.yaml. Con eso decide si el extrínseco que usa el mapper (línea
       "Extrínseco ... -> ..." del log) es el correcto. Lee el apartado "¿Qué
       extrínseco base→LiDAR usará el mapper?" de la guía: ojo, rko_lio usa
       [qx,qy,qz,qw,x,y,z] y nuestro parámetro usa [x,y,z,qx,qy,qz,qw].
    3. Que la segmentación y rko_lio dan suficientes parejas sincronizadas
       (línea "parejas=..." del log) y que la velocidad de la bag es adecuada.
    4. Que en RViz los colores caen sobre su objeto (fachadas rojas, vegetación verde,
       suelo marrón) y no salen desplazados ni en espejo.
- Si algo falla, busca la causa en el código y en los logs antes de cambiar nada.
  Preferencia para arreglarlo:
    primero parámetros (params.yaml, argumentos de run.sh),
    luego el código de la Parte 3.
  Si el problema parece estar en la Parte 1 o la Parte 2, explícamelo y no lo cambies
  sin preguntarme: son de otros compañeros.
- Si cambias código, ejecuta después python3 -m pytest semantic_mapping/test y
  python3 scripts/smoke_mapper.py data/calibration, y repite el paso que fallaba.
- No hagas commit ni push sin preguntarme, y nunca a main. Trabajamos en
  parte3-integracion. Nunca subas la bag, data/, outputs/ ni pesos de modelos.

AL TERMINAR, escribe docs/resultados_comprobacion.md con:
  - fecha, equipo (GPU, CPU) y versión de la bag;
  - resultado de cada paso (✅/❌) con las cifras importantes:
    parejas procesadas, puntos_en_foto, tiempo de proceso medio y p95,
    vóxeles por clase (de semantic_map_stats.json);
  - los frames y el extrínseco que se han usado al final;
  - qué ha fallado, cómo se ha arreglado y qué cambios de código o parámetros se han hecho;
  - las capturas que conviene incluir en la memoria (overlay.png, RViz) y dónde están.
Ese fichero es lo que le pasaré a Joel y a Paulino para la memoria.
```
