# Mapa semántico de bloques (vocabulario abierto)

Mapa 3D en vivo donde cada bloque (cubo de rejilla, 5 cm por defecto) guarda un embedding visión-lenguaje
(Perception Encoder, PE-Core-B-16). Se puede consultar con cualquier palabra ("silla", "puerta", "cable"), se
clasifica contra una lista de clases y se puede planificar una ruta hasta lo que se pide.

Complementa a `ros2_semantics_node`: aquel proyecta las clases cerradas de SAM3 sobre la nube de RTAB-Map; este
guarda embeddings, así que las clases y las consultas se pueden cambiar en cualquier momento sin volver a pasar
las imágenes por el modelo.

## Piezas

```text
ros2_segmentation_vlm/
  semantic_map/
    mapper_node.py     # cámara RGB-D + pose (TF) -> mapa de bloques, consultas, mapa de calor
    online_map.py      # el mapa: fusión de embeddings por bloque + filtro de ocupación
    features.py        # embeddings densos PE / CLIP por parche
    console.py         # escribir consultas, umbral, clases, guardar
    plan_node.py       # ruta del robot a la consulta (SOLO planifica, no mueve el robot)
  robot_link/
    zip_send.py        # en el robot: comprime RGB-D (JPEG + PNG sin pérdida) y reenvía la odometría
    odom_udp.py        # en el robot: odometría de la red cableada del Go2 -> zip_send (UDP local)
    zip_recv.py        # en el PC: descomprime y pone imágenes + odometría en el reloj del PC
launch/semantic_map.launch.py
rviz/semantic_map.rviz
config/semantic_map_ontology.json
```

## Cómo funciona

- **Bloques**: cada píxel con profundidad cae en una celda de rejilla; la celda promedia los embeddings de todas las
  vistas que la ven (pesados por ángulo y distancia, con olvido a partir de ~20 vistas).
- **Clases**: matriz de cosenos bloques × clases (`classes:="floor, wall, chair"` o los nombres de un JSON de
  clases de este repo con `semantic_classes_path`). Cada bloque toma la clase con mayor similitud.
- **Consultas**: `prob` (por defecto) = probabilidad softmax de que la consulta gane a las demás clases; en rojo
  los bloques ≥ 0.5. `cosine` = similitud coseno pura. `/semantic_map/heat` colorea todos los bloques por su
  puntuación (azul bajo, rojo alto), estirado al rango de cada consulta.
- **Detecciones** (qué cuenta como "la silla"): (1) bloques candidatos con P ≥ `det_block` (0.3, permisivo);
  (2) se agrupan los que se tocan en la rejilla y se descartan grupos de menos de `det_min` (5) bloques;
  (3) **filtro absoluto**: el embedding medio del grupo debe llegar a P ≥ `threshold` (0.5, `t` en la consola)
  frente a las clases; si el objeto no está, no pasa nada; (4) **ranking**: softmax *entre* los grupos que pasan
  (temperatura `det_rank_T` 100), la probabilidad de que cada uno sea "el bueno". En RViz: cajas con etiqueta
  "#1 chair 0.82"; `/semantic_map/detections` (JSON); el planificador va al #1 y `next` pasa al siguiente.
- **Filtro de ocupación** (log-odds, estilo OctoMap): cada vista que ve una superficie en el bloque suma +0.85,
  cada vista que ve *a través* de él (la profundidad cae claramente detrás) suma −0.6, acotado a [−2, 2]. Se muestra
  por encima de 1.0 (2 vistas) y se borra por debajo de −0.5. Quita el ruido, y las personas u objetos que se han
  ido desaparecen tras 2 vistas del sitio vacío. Sin clases ni pasadas extra del modelo.
- **Pose**: TF `map -> cámara`. En el Go2: odometría del propio robot (`/utlidar/robot_odom`, patas + IMU) bajo
  RTAB-Map, que añade los cierres de lazo. Con odometría visual sola, un pasillo plano salía con ~35° de pendiente.

## Requisitos (PC)

- ROS 2 Humble, `rtabmap_launch`.
- Un entorno Python con `torch` y `open_clip_torch` para PE (p. ej. conda). Los pesos de PE-Core-B-16 se descargan
  la primera vez; después `HF_HUB_OFFLINE=1`.
- El nodo del mapa se lanza con ese Python (`python:=...` en el launch; por defecto el env de conda `nico_clip` si
  existe). El resto de nodos usan el Python del sistema.

## Lanzamiento con el Go2

En el robot (3 terminales; no hace falta compilar allí, basta con copiar `zip_send.py` y `odom_udp.py`):

```bash
# 1. cámara (USB 2 en el puerto del Go2: 6 fps)
ros2 run realsense2_camera realsense2_camera_node --ros-args -r __ns:=/camera -r __node:=camera \
  -p rgb_camera.profile:=424x240x6 -p depth_module.profile:=640x480x6 -p align_depth.enable:=true \
  -p pointcloud.enable:=false -p enable_gyro:=false -p enable_accel:=false -p enable_infra1:=false -p enable_infra2:=false

# 2. odometría del Go2 (está en la red cableada eth0)
printf '<?xml version="1.0" encoding="UTF-8" ?>\n<CycloneDDS><Domain><General><NetworkInterfaceAddress>eth0</NetworkInterfaceAddress></General></Domain></CycloneDDS>\n' > ~/cyclonedds_eth0.xml
export CYCLONEDDS_URI=file://$HOME/cyclonedds_eth0.xml && python3 ~/odom_udp.py

# 3. envío al PC por Wi-Fi (wlan0)
export CYCLONEDDS_URI=file://$HOME/cyclonedds_ws/cyclonedds.xml && python3 ~/zip_send.py
```

En el PC:

```bash
colcon build --packages-select ros2_segmentation_vlm && source install/setup.bash
ros2 launch ros2_segmentation_vlm semantic_map.launch.py cam_x:=0.30 cam_z:=0.08 cam_pitch:=0.0
ros2 run ros2_segmentation_vlm semantic_map_console      # consultas
ros2 run ros2_segmentation_vlm semantic_map_planner      # rutas a la consulta (solo planifica)
```

`cam_x`, `cam_z`, `cam_pitch`: posición de la cámara respecto a `base_link` (medirla; la inclinación importa más
que unos centímetros).

Con otra cámara o un simulador: `link:=false robot_odom:=false rgb_topic:=... depth_topic:=... info_topic:=...`
(RTAB-Map con odometría visual), o `rtabmap:=false` si ya hay TF `map -> cámara`.

## Por qué el enlace robot-PC

- El Wi-Fi del robot no aguanta RGB-D en crudo (~3 MB/s): la cola crecía hasta pararse. Comprimido: ~0.3 MB/s.
- `realsense-ros 4.51` en el Jetson no publica topics comprimidos y los plugins no se podían instalar sin internet.
- El Jetson arranca con el reloj en 1970 y la placa de movimiento del Go2 tiene otro reloj: `zip_recv` pasa todo
  (imágenes y odometría) al reloj del PC con un único desfase, así no hace falta sincronizar relojes.
- La odometría del Go2 está en `eth0` y el enlace al PC en `wlan0`; un solo proceso CycloneDDS con las dos
  interfaces anunciaba la dirección cableada al PC, por eso `odom_udp.py` (eth0) le pasa la odometría a
  `zip_send.py` (wlan0) por un socket local.

## Consola

```text
chair                 consulta: lista de detecciones ordenadas (#1 rojo, #2 naranja, #3 amarillo)
t 0.4                 filtro de los grupos (P mínima)
set det_min 8         otros parámetros de detección (det_block, det_rank_T)
mode cosine | prob    puntuación: coseno puro o probabilidad frente a las clases
classes floor, wall   clases de los bloques
legend                colores de las clases y número de bloques
conf 0.3              bloques con menos confianza en gris
save | clear | quit
```

## Planificador (solo planifica)

Rejilla de 10 cm a partir de los bloques: entre 12 y 55 cm sobre el suelo = obstáculo (inflado 35 cm + 30 cm de
coste extra), a la altura del suelo = transitable, sin ver = no se usa salvo que no haya otra ruta (lo avisa).
Objetivo: las detecciones del mapa, por orden (`next` / `prev` para cambiar); si están a ras de suelo, el objetivo está encima; si no, a 1 m
(`standoff`) mirándolos. Se replanifica cada 2 s. No envía nada al robot.

## Parámetros principales del nodo del mapa

| parámetro | por defecto | |
|---|---|---|
| `voxel` | 0.05 | tamaño del bloque (m) |
| `max_depth` | 3.0 | profundidad usada (m) |
| `classes` / `semantic_classes_path` | | clases de los bloques |
| `occupancy` | true | filtro de ocupación |
| `l_hit` / `l_miss` | 0.85 / −0.6 | evidencia por vista |
| `l_min` / `l_max` | −2 / 2 | acotado (menor `l_max` = olvida antes) |
| `l_show` / `l_drop` | 1.0 / −0.5 | mostrar por encima / borrar por debajo |
| `mode` | prob | `prob` o `cosine` |
| `threshold` | 0.5 | umbral de las coincidencias en rojo |

## Pendiente

- Afinar el criterio de detección en datos reales; SAM3 para verificar los candidatos (precisión).
- Ejecutar la ruta en el Go2 (puente `cmd_vel` -> modo sport, capa de seguridad).
- Re-fusionar con las poses corregidas de RTAB-Map tras un cierre de lazo (paredes fantasma *detrás* de las reales).
