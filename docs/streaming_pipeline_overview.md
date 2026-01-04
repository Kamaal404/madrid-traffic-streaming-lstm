# Traffic LSTM – Spark Streaming Overview

## 1. Artefacts générés côté notebook (traffic_baseline_model.ipynb)
- Entraîne le Gradient Boosting + LSTM, puis sauvegarde le checkpoint `models/traffic_lstm_primary_sensor.pt` (poids, séquence, scaler).
- Exporte `data/processed/primary_sensor_2025-11_spark.csv` (ou parquet si PyArrow dispo) contenant **timestamp + lstm_feature_cols + vehicles**. C’est la table de référence pour Spark batch.
- Exporte `data/processed/streaming/primary_sensor_2025-11_last_week.csv` avec la dernière semaine de novembre, triée chronologiquement et munie d’un `stream_offset` pour simuler l’arrivée temps réel.

## 2. Script PySpark (spark_streaming_example.py)
1. Démarre une `SparkSession` locale (`spark-submit --master local[2] spark_streaming_example.py`).
2. Déclare `schema` afin que chaque micro-batch lise exactement les colonnes attendues par le LSTM (même ordre que `lstm_feature_cols`, plus `vehicles` et `stream_offset`).
3. Configure `readStream` sur le dossier `data/processed/streaming` avec `maxFilesPerTrigger = 1` pour rejouer le CSV “last week” fichier par fichier.
4. Charge le checkpoint PyTorch (TrafficLSTM) une seule fois par exécuteur, récupère `sequence_length`, `scaler_mean`, `scaler_scale`.
5. Dans `run_lstm_inference`, convertit chaque micro-batch en pandas, applique le scaler, reconstitue les séquences glissantes, exécute `model.forward`, puis ajoute `lstm_prediction`.
6. `foreachBatch(process_batch)` reçoit chaque micro-batch, applique `run_lstm_inference`, affiche la taille du lot et un aperçu des colonnes `timestamp / vehicles / lstm_prediction`. Ce hook peut être remplacé par un sink Delta, S3, JDBC, ou même `kafka` pour réémettre les scores.

## 3. Procédure d’exécution
1. Relancer les cellules d’entraînement/export du notebook si nécessaire pour rafraîchir les fichiers CSV/Parquet et le checkpoint.
2. Vérifier que `models/traffic_lstm_primary_sensor.pt` ainsi que `data/processed/streaming/primary_sensor_2025-11_last_week.csv` existent sur le disque.
3. Lancer la commande :
   ```bash
   cd d:\esitp\BDA
   spark-submit --master local[2] spark_streaming_example.py
   ```
4. Observer la console : chaque micro-batch affiche le nombre de lignes scorées et les premières prédictions.

## 4. Étapes suivantes
- Remplacer `print(...)` par une écriture vers Delta Lake / Parquet / Kafka (`writeStream.format("delta")` ou `foreachBatch` avec un producteur Kafka).
- Activer un `checkpointLocation` pour permettre la reprise de streaming.
- Brancher la même logique sur une source Kafka (`readStream.format("kafka")`) une fois que les messages sont publiés sur un topic, en réutilisant la même fonction d’inférence.
- Ajouter des métriques (MAE/RMSE) calculées batch par batch pour monitorer la dérive lors du streaming réel.
