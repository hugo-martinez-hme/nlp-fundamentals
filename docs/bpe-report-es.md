# Memoria P1: Tokenizador BPE a nivel de bytes

## 1. Diseño del sistema

### 1.1 Modelo base (v1)
* **Tokens a nivel de byte:** Se parte de los 256 bytes elementales (`0..255`), lo que asegura cobertura completa para cualquier texto codificado en UTF-8 y elimina por diseño las palabras fuera de vocabulario (OOV).
* **Ausencia de pretokenización:** El documento se trata como una secuencia continua (siguiendo el esquema de SentencePiece). Los espacios en blanco y los signos de puntuación se integran de forma natural en las fusiones aprendidas.
* **Reversibilidad exacta:** En `decode`, los fragmentos de bytes correspondientes a los IDs se concatenan primero (`b"".join(...)`) antes de decodificar en UTF-8 con `errors="replace"`, evitando corrupciones cuando una fusión corta un carácter multibyte.

### 1.2 Optimizaciones de la versión incremental (v2)

* **Entrenamiento incremental (Parte 1):**
  * **Estructura del corpus:** El corpus se carga una única vez en tres arrays paralelos de enteros (`val`, `prev_ptrs`, `next_ptrs`) que simulan una lista doblemente enlazada contigua. Esto permite fusionar nodos en tiempo constante ($\mathcal{O}(1)$) sin desplazamientos en memoria.
  * **Índice invertido:** Un diccionario (`pair_positions`) asocia cada tupla de bytes con el conjunto de índices donde aparece.
  * **Montículo con actualización perezosa (*lazy*):** Para no recorrer todos los pares en cada vuelta, se utiliza un max-heap (`heapq` con frecuencias negativas). Cuando una fusión cambia los pares vecinos, no se busca en el montículo para recalcular (coste lineal $\mathcal{O}(K)$); simplemente se inserta el valor nuevo y las entradas obsoletas se descartan al salir si su frecuencia no coincide con la del índice invertido.
  * **Determinismo:** En el montículo se incluye la posición mínima (`min(positions)`) en la tupla, garantizando que ante frecuencias idénticas el desempate elija el par que apareció antes, replicando exactamente el orden de la versión v1.

* **Codificación guiada por prioridad (Parte 2):**
  * En la v1, `encode` itera sobre todas las fusiones aprendidas por el modelo ($M$), provocando un coste $\mathcal{O}(M \cdot \vert{}texto\vert{})$.
  * En la v2, asignamos a cada regla su índice de aprendizaje como rango de prioridad. Al codificar, se construye una lista enlazada solo con el texto de entrada y se introducen en un min-heap únicamente los pares que realmente existen en dicho texto. El coste pasa a depender del número de fusiones aplicables y no del tamaño global del vocabulario.

---

## 2. Resultados experimentales

### 2.1 Entrenamiento: v1 vs v2

#### Experimento A: Variando el vocabulario (Corpus fijo en 1.500 líneas)

| Vocab Size | Fusiones ($M$) | Tiempo v1 (s) | Tiempo v2 (s) | Aceleración |
|:---:|:---:|:---:|:---:|:---:|
| 300 | 44 | 6.14 s | 1.44 s | **4.25x** |
| 500 | 244 | 29.38 s | 2.45 s | **12.01x** |
| 1.000 | 744 | 87.67 s | 3.24 s | **27.05x** |

**Análisis:**  
En la versión base (v1), cada fusión obliga a recontar el corpus completo y reescribir las listas, escalando de forma cuadrática ($\mathcal{O}(M \cdot N)$). En la v2, el coste inicial de indexar el texto ($\mathcal{O}(N)$) se amortiza rápidamente: cada fusión solo actualiza punteros locales y realiza inserciones en el montículo ($\mathcal{O}(\log \vert{}\text{pares}\vert{})$). Mientras que en v1 pasar de 300 a 1.000 tokens multiplica el tiempo por más de 14 (de 6 a 87 segundos), en v2 apenas sube de 1,44 a 3,24 segundos, alcanzando una aceleración superior a **27x**.

#### Experimento B: Variando el corpus (Vocabulario fijo en 400 tokens / 144 fusiones)

| Líneas del corpus | Tiempo v1 (s) | Tiempo v2 (s) | Aceleración |
|:---:|:---:|:---:|:---:|
| 375 | 4.68 s | 0.47 s | **10.00x** |
| 750 | 9.05 s | 0.90 s | **10.00x** |
| 1.500 | 17.37 s | 2.03 s | **8.58x** |

**Análisis:**  
Al mantener fijas las fusiones ($M = 144$), el tiempo de ambas versiones crece de forma lineal respecto al tamaño del texto $N$. La v2 es sistemáticamente entre 8.5x y 10x más rápida debido a que trabaja directamente sobre índices en memoria en lugar de reconstruir listas completas de Python en cada iteración.

---

### 2.2 Codificación: encode v1 vs v2

Evaluación sobre un texto de prueba de 26.942 caracteres con modelos entrenados a 2.000 y 10.000 tokens:

| Tamaño modelo | Fusiones ($M$) | Encode v1 (ms) | Encode v2 (ms) | Ratio v1 / v2 |
|:---:|:---:|:---:|:---:|:---:|
| 2.000 | 1.744 | 1.490,57 ms (1,49 s) | 25,77 ms | **57.84x** |
| 10.000 | 9.744 | 5.460,87 ms (5,46 s) | 36,70 ms | **148.80x** |

#### ¿Cómo crece cada versión al crecer el modelo?
* **Comportamiento en v1:** El tiempo crece de forma directamente proporcional al tamaño del vocabulario ($\mathcal{O}(M \cdot \vert{}texto\vert{})$). Al pasar de 2.000 a 10.000 tokens, el tiempo de codificación pasa de 1,49 segundos a casi 5,5 segundos por documento, ya que se recorren miles de reglas de fusión que ni siquiera aparecen en la frase de entrada.
* **Comportamiento en v2:** El tiempo permanece prácticamente plano en el orden de los milisegundos (25,77 ms frente a 36,70 ms). A pesar de multiplicar casi por seis el número de reglas aprendidas por el modelo, la versión v2 apenas incrementa su tiempo en 11 ms porque solo encola y procesa las fusiones que efectivamente existen en la secuencia, desacoplando la inferencia del tamaño del vocabulario.