# Hito 3: Localización y Recuperación Visual de Razas (Oxford-IIIT Pet)

Sistema modular de dos etapas entrenado desde cero para localización cefálica y búsqueda por similitud (CBIR) sobre las 37 razas del dataset **Oxford-IIIT Pet**.

## Estructura del Proyecto

    ├── Correciones_hito_3V2.ipynb   # Notebook principal con entrenamiento, ablaciones y análisis de error
    ├── model.py                     # Arquitecturas PetEncoderCNN, PetClassifierCosine/Softmax y PetDetectorOnEncoder
    ├── data.py                      # Carga de splits oficiales sin fuga, semillas y PetUnifiedDataset
    ├── metrics.py                   # Extracción de embeddings, IoU, Retrieval (LOO/Test), Bootstrap pareado y P/R/F1
    ├── train.py                     # Entrenamiento reproducible por etapas (--stage encoder/detector, --loss)
    ├── evaluate.py                  # Evaluación completa, tabla de ablaciones, CSV por clase e índice de galería
    ├── infer.py                     # Inferencia independiente sobre una imagen externa
    ├── requirements.txt             # Dependencias con versiones fijadas
    ├── checkpoints/
    │   ├── best_encoder.pt          # Pesos del backbone entrenado (Cosine Classifier)
    │   ├── best_encoder_softmax.pt  # Pesos del backbone de ablación (Softmax Classifier)
    │   ├── best_detector.pt         # Pesos del detector acoplado
    │   ├── config.json              # Hiperparámetros elegidos en Validación (generado por celda 4 o evaluate.py --select)
    │   └── gallery_index.npz        # Descriptores L2 precomputados de las 2.936 imágenes de galería
    └── resultados/
        ├── tabla_comparativa_test.csv
        ├── metricas_37_razas_test.csv
        ├── iou_por_raza_val.csv
        └── figuras/

## Instalación

    pip install -r requirements.txt

## Entrenamiento

    python train.py --stage encoder --loss cosine --epochs 35
    python train.py --stage encoder --loss softmax --epochs 35
    python train.py --stage detector --epochs 25

## Evaluación (Val y Test)

    python evaluate.py --split val --select
    python evaluate.py --split test

## Inferencia

    python infer.py --image data/oxford-iiit-pet/images/Abyssinian_1.jpg --topk 5

## Notas
* El dataset se descarga automáticamente (~800 MB) en `./data/oxford-iiit-pet/` al ejecutar `train.py`, `evaluate.py` o la Celda 2 del notebook.
* Hardware y tiempos aproximados en Google Colab (GPU T4): encoder ~10 min, detector ~7 min.
* `checkpoints/config.json` lo genera automáticamente la celda de selección en Validación del notebook (o `python evaluate.py --split val --select`).
* Los comandos `!python` y `!zip` usados en la última celda del notebook corresponden a comandos de shell en entorno Google Colab.
