# Problemas encontrados y cómo se resolvieron

Este documento junta los problemas técnicos y de datos que surgieron, qué decisión se tomó en cada caso y qué limitación queda. Sirve para responder preguntas sobre la metodología.

## 1. Datos

### 1.1 Ecobici no publica el inventario de las estaciones
**Problema.** Los datos abiertos solo traen viajes. No dicen cuántas bicis había en cada estación ni cuándo los vehículos de balanceo movieron bicis.
**Solución.** Se reconstruye el inventario siguiendo a cada bici por su ID. Si una bici se ancla en A y su siguiente viaje sale de B ≠ A, la operación la movió (~251 mil movimientos en septiembre y octubre, ~4,100 por día).
**Limitación.** Solo se conoce una *ventana* de tiempo para cada movimiento, no la hora exacta. Se supone que ocurre a la mitad de la ventana (como máximo 2 h después del anclaje o antes de la siguiente renta), y se adelanta si la estación se pasaría de su capacidad. El feed GBFS `station_status` daría el inventario real para validar.

### 1.2 La capacidad de las estaciones no viene en los viajes
**Problema.** El análisis exploratorio trataba la capacidad como desconocida.
**Solución.** Se toma del feed público GBFS de Ecobici (`station_information`), que da los puertos de las 677 estaciones.
**Limitación.** Es una foto del 27 de noviembre de 2026; la capacidad en septiembre y octubre pudo ser un poco distinta.

### 1.3 IDs dobles de estación
Doce estaciones aparecen como `271-272`. Cada una es **una** estación física con los puertos sumados (el GBFS lo confirma: 271 tiene 74). Se usa el primer número.

### 1.4 Días que no son normales
Se excluyen o se tratan aparte: el feriado del 16 de septiembre, el cierre de Buenavista del 14 al 16 de septiembre y los cierres rotativos de octubre (grupos de 10 a 34 estaciones apagadas 1–2 días). Las estaciones con 2 eventos o menos en un día se consideran cerradas ese día.

### 1.5 Pocos datos
Solo hay septiembre y octubre de 2026: se entrena con septiembre y se prueba con los 22 días hábiles útiles de octubre. Los experimentos con vehículos usan los primeros 10 de esos días.

## 2. Reconstrucción del inventario

### 2.1 Estación 271 por encima de su capacidad
**Problema.** La primera reconstrucción dejaba a 271 con más bicis que puertos en ~21 % de los bloques de 15 min (hasta 55 % entre 18 y 20 h). No hay corral en Buenavista (confirmado por el equipo), así que era un error.
**Causas encontradas y corregidas:**
1. Las bicis cuyo último viaje termina semanas antes del fin del periodo (taller, bodega) se quedaban "estacionadas" para siempre en esa estación. Ahora se retiran 2 h después de su último anclaje.
2. El inventario inicial del 1 de septiembre no respetaba la capacidad. Ahora está topado.
3. Las rentas del 31 de agosto (que vienen en el archivo de septiembre) se contaban al aplicar el tope de capacidad, pero no en el inventario final. Eso dejaba un exceso constante de +1 bici.

**Resultado.** Solo el 0.02 % de los bloques de todo el sistema queda por encima de la capacidad (2 % en 271, siempre por 1 bici).

### 2.2 Bicis "en el camión" a las 5:00
**Problema.** Los movimientos nocturnos se ubican a la mitad de su ventana, así que a las 5:00 muchas bicis aparecen como "en tránsito". El conteo de bicis ancladas al amanecer da 4,547, aunque hay unas 6,600 en la flota.
**Solución.** En el simulador con vehículos, esas bicis se cuentan en su estación de destino a las 5:00 (~6,250 bicis), porque el turno de noche ya las entregó. En la comparación de posicionamiento nocturno (paso 5) se dejó el conteo original. Esa comparación es justa porque todas las políticas usan el mismo número de bicis, pero el nivel absoluto de viajes perdidos está sobreestimado.

## 3. Demanda

### 3.1 Demanda censurada
**Problema.** Cuando una estación está vacía, las rentas que no ocurrieron no aparecen en los datos (y lo mismo pasa con las devoluciones cuando está llena). Promediar lo observado subestima la demanda justo donde más importa.
**Solución.** Las tasas se estiman dividiendo los eventos entre el tiempo en que la estación *podía* atender (tenía bicis o lugares). Es el estimador de máxima verosimilitud de un proceso de Poisson observado solo en ese tiempo.

### 3.2 La primera corrección infló la demanda de 271
**Problema.** Con la primera versión, las devoluciones estimadas en 271 a las 18 h salían de 380–420 por hora, contra 119 observadas. La reconstrucción marcaba la estación "llena" en tramos donde, en realidad, alguien sí devolvió una bici: el retiro de la operación había ocurrido antes de lo estimado.
**Solución.** Un tramo "vacío" que termina con una renta, o "lleno" que termina con una devolución, contradice los datos y no cuenta como tiempo censurado. Ahora 271 da ~140 por hora (contra 119 observadas), que es razonable.

### 3.3 Viajes perdidos de la operación actual
No se registran. Se estiman como tasa de rentas × minutos vacía + tasa de devoluciones × minutos llena, a partir de la reconstrucción. Depende de la calidad de esa reconstrucción (punto 1.1).

## 4. Modelo UDF (Raviv & Kolka, 2013)

### 4.1 La aproximación del artículo rompe la convexidad
**Problema.** El artículo aproxima la integral con la probabilidad a la mitad de cada paso. Con pasos de 5 min, eso hacía que la UDF dejara de ser convexa cerca de 0 bicis, y un test lo detectó.
**Solución.** La integral de cada paso se calcula de forma exacta, con la exponencial de una matriz aumentada (Van Loan, 1978). La UDF es exacta para tasas constantes por bloque y ya no depende del tamaño del paso.

### 4.2 Las "cotas" del artículo no siempre acotan
Un revisor automático encontró un caso (capacidad 5, tasas altas) en el que la cota superior del artículo queda por debajo del valor real: las probabilidades no son monótonas dentro de un paso grande. Se documentó y se agregó una opción para refinar el paso; un test reproduce el caso.

### 4.3 El óptimo pide más bicis de las que existen
**Problema.** Si cada estación amanece en su nivel óptimo, harían falta ~10,900 bicis ancladas, más que toda la flota.
**Solución.** Se reparte un número fijo de bicis. Como la UDF es convexa, basta con asignar las bicis una por una donde más viajes salvan, y eso da el reparto óptimo.

## 5. Datos de operación que no teníamos

| Dato | Valor usado | Fuente |
|---|---|---|
| Vehículos de balanceo | 49 | Información del equipo |
| Bicis por vehículo | 20 | Información del equipo |
| Trayecto en hora pico | 30–45 min | Reporte de un conductor |
| Carga y descarga | 30 s por bici | **Supuesto** |
| Velocidad | 8 km/h en pico, 16 km/h fuera de pico, + 10 min fijos por trayecto; distancia en línea recta × 1.3 | **Supuesto** calibrado al punto anterior |

Por eso se corren escenarios conservador y pesimista (menos vehículos, cargas más chicas, tráfico más lento) y un barrido del tiempo de trayecto.

## 6. Simplificaciones del simulador

- Un usuario que encuentra la estación vacía pierde el viaje; no camina a otra estación.
- Una devolución en estación llena se desvía a la estación más cercana con lugar y cuenta como devolución perdida.
- La demanda no observada solo se agrega para rentas. Su destino y duración se toman al azar de los viajes reales de esa estación ese día.
- La alarma del despacho UDF usa la misma cadena de Markov (probabilidad de vaciarse o llenarse en 2 h). El modelo predictivo del equipo puede conectarse en su lugar.
- La UDF valora cada movimiento hasta el fin del día de operación (1:00).
- Un solo depósito de reserva, junto a Buenavista.
- Los vehículos empiezan el día repartidos por la ciudad (centros de k-medias de las estaciones).

## 7. Errores encontrados por el revisor automático del PR

| Hallazgo | Estado |
|---|---|
| Las cotas del artículo pueden fallar con pasos grandes (4.2) | Corregido y documentado |
| Fechas como `numpy.datetime64` al elegir los días de prueba | Corregido (se convierten a `Timestamp`) y con test |
| Las bicis en servicio antes de la fecha de inicio desaparecían si el inicio se movía | Corregido: la reconstrucción arranca desde el inicio de los datos; con test |
