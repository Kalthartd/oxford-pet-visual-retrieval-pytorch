# Localización y Recuperación Visual de Razas (CBIR) en PyTorch

Sistema modular de visión por computador en **dos etapas**, entrenado **desde cero** en PyTorch, para localizar mascotas en imágenes no estructuradas y recuperar ejemplares visualmente similares mediante búsqueda por similitud coseno sobre 37 razas (*Oxford-IIIT Pet*).

> **Resultados clave en Test (733 consultas vs. 2.936 imágenes de galería):** **84.7% HitRate@10**, **46.7% HitRate@1** y **0.2035 mAP** (~5× superior a baselines clásicos de color/píxeles y ~7× sobre azar), validado con bootstrap pareado.

![Demostración extremo a extremo](resultados/figuras/fig7_demo_final.png)
*Flujo de inferencia: detección de región de interés (recuadro cian), clasificación por voto mayoritario Top-5 y recuperación en galería.*

---

## Arquitectura del Sistema

El pipeline desacopla la extracción de representaciones métricas de la localización espacial para evitar fuga de datos y mantener baja latencia en inferencia:

1. **Backbone & Embedding Métrico (`PetEncoderCNN`):** Red convolucional entrenada desde cero ($128\times128 \rightarrow 256\times8\times8$) con *Global Average Pooling* y proyección lineal a un espacio latente normalizado $L_2$ de **128 dimensiones**. Entrenado con clasificador coseno escalado ($s=16$) y *Label Smoothing* ($0.1$) para alinear la geometría del entrenamiento con la métrica de búsqueda.
2. **Cabezal Detector Acoplado (`PetDetectorOnEncoder`):** Sobre el mapa espacial congelado del encoder, aplica `AdaptiveAvgPool2d((4,4))` para preservar información posicional y regresa las coordenadas $(x_c, y_c, w, h)$ optimizando **Smooth L1 + $(1 - \text{IoU})$** y pérdida auxiliar de clase (alcanzando **0.58 IoU medio** y **69.9%** de cajas con $\text{IoU} \ge 0.50$).
3. **Recorte Focalizado + Fusión Multi-Vista:** En inferencia, la caja predicha se expande con un margen del **50%** sobre la imagen original y se fusiona con el descriptor global ($\alpha = 0.6$, calibrado en validación *leave-one-out*):
   $$z = \frac{(1 - \alpha)\,z_{\text{full}} + \alpha\,z_{\text{crop}}}{\left\Vert{}(1 - \alpha)\,z_{\text{full}} + \alpha\,z_{\text{crop}}\right\Vert{}_2}$$

![Curvas de entrenamiento](resultados/figuras/fig1_curvas_entrenamiento.png)

---

## Resultados y Estudio de Ablación (Test Set)

Evaluación estricta sobre el split oficial de prueba (**733 consultas** contra **2.936 descriptores** precomputados en `gallery_index.npz`):

| Configuración | mAP | IC 95% (Bootstrap) | Hit@1 | Hit@5 | Hit@10 | P@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ranking aleatorio | 0.0298 | [0.0294, 0.0302] | 3.3% | 12.0% | 23.2% | 0.0254 |
| Histograma HSV (512D) | 0.0370 | [0.0360, 0.0380] | 8.3% | 26.9% | 40.8% | 0.0628 |
| Píxeles crudos ($32\times32$) | 0.0403 | [0.0390, 0.0416] | 7.4% | 26.2% | 41.2% | 0.0628 |
| Encoder 128D (imagen completa) | 0.1526 | [0.1442, 0.1605] | 37.4% | 68.4% | 79.0% | 0.3160 |
| Recorte fijo central (margen 50%) | 0.1630 | [0.1543, 0.1714] | 38.7% | 69.4% | 82.4% | 0.3285 |
| Detector crop sin margen (0%) | 0.1503 | [0.1427, 0.1588] | 35.3% | 68.2% | 80.6% | 0.3105 |
| Detector crop (margen 50%) | 0.1904 | [0.1812, 0.1997] | 44.1% | 73.3% | 83.8% | 0.3637 |
| Detector crop + PCA 64D | 0.1908 | [0.1815, 0.2000] | 43.3% | 73.3% | 83.4% | 0.3613 |
| **Fusión Global + Crop ($\alpha = 0.6$)** | **0.2035** | **[0.1940, 0.2138]** | **46.7%** | **75.6%** | **84.7%** | **0.3888** |

### Hallazgos principales del análisis
* **El contexto importa en localización:** Un recorte ajustado sin margen (`0%`) degrada el rendimiento respecto a la imagen completa ($0.1503$ vs. $0.1526$) al eliminar orejas, cuello y textura de pelaje; expandir la caja en un **50%** aporta **+0.0378 mAP** estadísticamente significativo.
* **Compresión sin pérdida de precisión:** Reducir los embeddings de 128D a **64D mediante PCA** conserva el mAP ($0.1908$ vs. $0.1904$) reduciendo a la mitad el costo de memoria y búsqueda en galería.
* **Separación interespecie:** Aunque el modelo entrenado desde cero confunde razas de pelaje y color similar (ej. *Birman* vs. *Ragdoll*), solo el **20.5%** de los errores Top-1 cruzan la frontera perro-gato (frente a 45.1% esperado por azar).

![Consistencia por raza](resultados/figuras/fig2_ap_por_raza.png)

![Ejemplos exitosos Top-5](resultados/figuras/fig3_exitos_top5.png)

---

## Estructura del Repositorio

```text
├── model.py          # Arquitecturas PetEncoderCNN, PetClassifierCosine y PetDetectorOnEncoder
├── data.py           # Splits oficiales sin data leakage y data augmentation espacial
├── train.py          # Entrenamiento modular por etapas (--stage encoder/detector)
├── evaluate.py       # Evaluación en Val/Test, ablaciones y generación de índice de galería
├── infer.py          # Script CLI de inferencia sobre imágenes externas
├── metrics.py        # IoU, mAP, HitRate@K, P@K/R@K y bootstrap pareado (2.000 muestras)
├── checkpoints/      # Pesos entrenados (.pt), hiperparámetros (config.json) e índice (.npz)
├── resultados/       # Métricas por raza (.csv) y figuras de análisis
└── notebook/         # Notebook experimental con curvas y análisis de error
```

---

## Uso Rápido (CLI)

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Inferencia directa sobre una imagen externa (usa los checkpoints incluidos)
python infer.py --image data/oxford-iiit-pet/images/Abyssinian_1.jpg --topk 5

# 3. Reproducir entrenamiento y evaluación completa
python train.py --stage encoder --loss cosine --epochs 35
python train.py --stage detector --epochs 25
python evaluate.py --split val --select
python evaluate.py --split test
```

---

*Proyecto desarrollado en colaboración con Cristian Mardones (Universidad de los Andes, 2026).*