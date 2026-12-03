# Guion de la presentación FSRPPO — Grupo 7

Cada integrante lee su parte; se puede decir con sus palabras. Reemplacen «Integrante N» por sus nombres.
Duración total aproximada: 14 min (la demo en vivo de la diapositiva 9 es lo más variable).

## Integrante 1

### Diapositiva 1 — Portada (0:20)

Buenas, somos el grupo 7. Hoy presentamos el paper de Wang y Wang, de 2024, publicado en Engineering Applications of Artificial Intelligence. Propone FSRPPO: un agente de aprendizaje por refuerzo que, antes de decidir si compra o vende, limpia el ruido del precio. Los autores no publicaron código, así que para la demo usamos una implementación no oficial que corregimos nosotros.

### Diapositiva 2 — Contenido (0:10)

Vamos a ver primero el problema y qué se había hecho; después cómo funciona el método, que son dos pasos; luego los resultados del paper y qué pieza aporta más; y al final nuestra réplica, con una demo en vivo, y la conclusión.

### Diapositiva 3 — Motivación y objetivo (1:15)

El precio de una acción mezcla información útil con ruido: saltos y volatilidad. El paper agrupa las estrategias en tres familias, y cada una falla por algo. Las tradicionales, como MACD o RSI, dependen de la experiencia del inversionista y sus indicadores llegan tarde. Las de predicción de precio, como LSTM o GARCH, parten de que si predices bien el precio, ganas; pero acertar el precio no es lo mismo que ganar, porque no consideran los costos de transacción ni cuándo ni cuánto operar. Y las de aprendizaje por refuerzo aprenden del mercado, pero el ruido las confunde, operan demasiado y apuestan todo el capital cada vez. El objetivo del paper es resolver esas tres cosas: filtrar el ruido con una técnica que llaman FSR, usar una recompensa que cobra comisión para que el agente opere menos, y que elija cuánto transar, no solo si comprar o vender.

### Diapositiva 4 — Estado del arte (1:00)

El paper junta dos líneas. Por un lado, el trading con aprendizaje por refuerzo, con trabajos como GDQN, iRDPG y DRL-UTrans, que son sensibles al ruido y sobre-operan. Por otro, la descomposición de señales, que es separar la serie en componentes de distintas velocidades. EMD y LMD tienen error en los bordes de la serie; ESMD corrige los bordes pero mezcla modos, es decir, una misma componente contiene escalas distintas; y CEESMDAN, de 2022, agrega ruido blanco controlado y promedia muchas descomposiciones para resolver esa mezcla. La brecha es que nadie había combinado una buena limpieza de señal con un agente de RL que además controle los costos y el monto de cada operación.

## Integrante 2

### Diapositiva 5 — Paso 1: FSR (1:45)

Primer paso: FSR. Tomamos los últimos 50 precios y los descomponemos con CEESMDAN en IMFs, que son componentes que van de la más rápida a la más lenta. Después calculamos el exponente de Hurst de cada una, que mide cuánta memoria tiene. Si H es menor o igual a 0,5, la componente cambia sin patrón: son las olas, es ruido y se elimina. Si H es mayor a 0,5, hay persistencia: es la marea, una tendencia que dura, y se suma. Esa suma es lo que ve el agente. Arriba está la figura 10 del paper: la IMF1 y la IMF2 tienen una autocorrelación que salta al azar, memoria corta; de la IMF3 en adelante decae lento, memoria larga. Abajo, lo mismo con nuestro código sobre una ventana real de Apple del 24 de agosto de 2015: las IMF1 e IMF2, con H cerca de 0,36, se eliminan; la IMF3, con 0,60, y el residuo, con 0,92, se conservan.

### Diapositiva 6 — Paso 2: el agente PPO (1:45)

Segundo paso: el agente PPO, planteado como un proceso de decisión de Markov. La figura 2 del paper muestra el ciclo: el mercado entrega el estado, FSR lo limpia, el agente PPO decide una acción y recibe una recompensa. El estado son los 50 precios ya filtrados. La acción tiene dos partes: a1 decide la dirección, compra si es menor a un tercio, mantiene entre un tercio y dos tercios y vende si es mayor a dos tercios; y a2 fija el monto, entre 1.000 y 10.000. Por eso el agente no apuesta todo cada vez. La recompensa, que es la ecuación 11, suma la ganancia de lo que se transó más la ganancia de lo que se mantiene, y resta la comisión de 0,015 %. Como cambiar de posición cuesta, el agente aprende a operar menos. Sobre PPO: es un método de 2017 que actualiza la política, pero con un clip que impide que la nueva política se aleje demasiado de la anterior, lo que estabiliza el entrenamiento. Actor y crítico son redes separadas de 256 por 256 neuronas con Tanh.

## Integrante 3

### Diapositiva 7 — Resultados del paper (1:45)

Para validar, el paper usa seis acciones chinas, elegidas a propósito: dos que suben, dos laterales y dos que bajan, para probar que la estrategia funciona en distintos mercados. Entrenan hasta 2018 y prueban entre 2019 y 2022, con 10 repeticiones y una comisión de 0,015 %. Miden rentabilidad, riesgo y métricas ajustadas por riesgo, como el Sharpe. En los resultados, promediando las seis acciones, cálculo que hicimos nosotros con las tablas del paper: retorno acumulado de +250 %, contra +86 % de comprar y mantener y +114 % de SAC, el mejor método de RL de referencia; y un Sharpe de 0,91, casi el doble que SAC, que tiene 0,48. El caso más llamativo es la acción 600516, que cayó 64 % con comprar y mantener, mientras FSRPPO ganó 74 % con un drawdown de solo 13 %. Un matiz: las tablas son el promedio de las 10 corridas, y las curvas de las figuras muestran la corrida intermedia, la quinta de diez por retorno.

### Diapositiva 8 — Ablación: cada pieza aporta (1:30)

La ablación responde qué pieza explica el resultado: se cambia una sola y se deja todo lo demás igual. Lo más fuerte es el filtrado: sin FSR, o con EMD o ESMD, que mezclan escalas, el Sharpe promedio queda cerca de cero, contra 0,91 de FSRPPO. O sea, sin una buena limpieza el mismo PPO no aprende nada útil. Con la red neuronal: BiLSTM y CNN dan Sharpe negativo y la LSTM apenas 0,08; la red simple generaliza mejor. Y con la acción y la recompensa: operar todo o nada, o premiar con más o menos 10 sin mirar cuánto se gana, deja el Sharpe en −0,05 y 0,11. Las tres contribuciones del paper aportan, pero la clave es el filtrado. Eso está en la figura 7, donde las variantes pierden en el período de prueba.

## Integrante 4

### Diapositiva 9 — Nuestra réplica y demo (3:00 (demo en vivo))

Ahora, nuestra réplica. Usamos el repositorio no oficial y le corregimos cuatro cosas: ESMD siempre devolvía 20 IMFs porque tomaba la curva media en vez de la señal tamizada, y ahora salen entre 2 y 4; GAE se calculaba sobre transiciones desordenadas; la acción con que evaluábamos no era la política entrenada; y la validación elegía el modelo con los mismos datos que se usaban para entrenar. [DEMO, 1 min] Paso 1: corremos «demo_fsrppo.py fsr» con AAPL y abrimos fsr_ventana.png; se ve una ventana descompuesta, las IMFs rojas se botan y las verdes se suman. Paso 2: un entrenamiento corto, de 5 iteraciones, para ver al agente aprender; para el resultado usamos los modelos ya entrenados. Paso 3: «backtest», que muestra la tabla con las siete métricas y el gráfico contra comprar y mantener, MACD y PPO sin FSR. [RESULTADOS] Probamos 10 acciones: Apple, Microsoft, Exxon, GE, AT&T, Procter, Walmart, Johnson, Moutai y Ping An. Elegimos acciones grandes y conocidas de varios sectores y mercados, sin filtrar por desempeño, para no escoger solo ganadoras. El Sharpe promedio es 0,24 para FSRPPO, 0,22 para PPO sin FSR, 0,41 para comprar y mantener y 0,03 para MACD. FSRPPO le gana al PPO sin FSR en 6 de 10, pero la diferencia es pequeña y con 3 semillas no se distingue del azar; comprar y mantener gana en 7 de 10. No reproducimos el paper. Las diferencias: otro mercado y otras acciones, J igual a 5 y 40 iteraciones, en vez de las 200 épocas del paper, y 3 semillas en vez de 10. Esto no es una recomendación de inversión.

### Diapositiva 10 — Conclusión y reflexión (1:30)

En una frase: según el paper, limpiar la señal antes de decidir hace que un agente de RL estándar pase de no ganar nada a superar a todas las referencias, y la ablación indica que lo que más aporta es filtrar por memoria con Hurst. Nuestra reflexión, en tres puntos. Complejidad: CEESMDAN es caro, entre 1 y 2 segundos por ventana con J igual a 5 en nuestra prueba, y tiene muchos hiperparámetros. Aplicabilidad: el paper opera una sola acción, sin ventas en corto, en el mercado chino, y los datos están disponibles solo a pedido; los propios autores reconocen que falta incorporar ventas en corto, noticias y varias acciones, y que si muchos usaran el método podría afectar al mercado. En nuestra réplica con otras acciones no obtuvimos esas ganancias, así que conviene tomar los resultados con cautela. Y relevancia: la idea de filtrar el estado por memoria antes de que el agente decida es transferible a otros problemas. Muchas gracias, quedamos atentos a las preguntas.
