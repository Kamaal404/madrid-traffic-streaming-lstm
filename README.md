# Traffic Baseline & Streaming LSTM

## 1. Jeu de données
- **Source** : Portail Datos Madrid (archives mensuelles 2025, cf. `MONTHLY_DISTRIBUTIONS_2025` dans `traffic_baseline_model.ipynb`).
- **Ingestion** : téléchargement ZIP → sélection de colonnes whitelist → normalisation (types, timestamps 15 min) → concaténation `df_raw`.
- **Enrichissements** : variables temporelles, jours fériés, météo ERA5 agrégée 15 min, statistiques glissantes et lags.
- **Exports** :
  - `data/processed/primary_sensor_2025-11_spark.parquet/csv` : features alignées avec `lstm_feature_cols`.
  - `data/processed/streaming/primary_sensor_2025-11_last_week.csv` : dernière semaine, triée et prête pour Spark/Kafka (`stream_offset` simulant l’arrivée).

## 2. Modélisation
- **Gradient Boosting** : benchmark tabulaire (`scikit-learn`) sur janvier–octobre vs novembre 2025.
- **LSTM PyTorch** :
  - Séquences glissantes basées sur `sequence_length` (≈6 h).
  - Checkpoint + scaler + méta dans `models/traffic_lstm_primary_sensor.pt`.
  - Prédictions de novembre dans `models/lstm_predictions_2025-11.parquet` (CSV fallback).

## 3. Notebook (`traffic_baseline_model.ipynb`)
1. Exécuter les cellules dans l’ordre (pip installs → ingestion → features → modèles).
2. Les cellules 27–30 produisent les artefacts Spark (parquet + streaming slice) à rejouer côté cluster.
3. Vérifier que `models/traffic_lstm_primary_sensor.pt` et `data/processed/streaming/...csv` sont présents avant de passer à PySpark.

## 4. Streaming PySpark (`spark_streaming_example.py`)
- Lit `data/processed/streaming` en Structured Streaming (`maxFilesPerTrigger=1`), applique le même schéma de features, regroupe les batches.
- Charge le checkpoint PyTorch, rescale les features, reconstruit les séquences et infère via `foreachBatch`.
- **Lancement** :
  ```bash
  cd d:\esitp\BDA
  spark-submit --master local[2] spark_streaming_example.py
  ```
- Console : chaque batch affiche `Batch X | rows scored` + preview `timestamp / vehicles / lstm_prediction`.
- Adaptez `process_batch` pour écrire vers Delta, Parquet ou Kafka selon vos besoins.

## 5. Partage des modèles
- `models/traffic_lstm_primary_sensor.pt` : poids LSTM + scaler.
- `models/lstm_predictions_2025-11.parquet` (+ CSV fallback) : prédictions vs observations pour novembre.
- Incluez ces fichiers lors du push (ou publiez-les via Git LFS / release si trop volumineux).

## 6. Commandes utiles
```bash
# Rejouer notebook (optionnel): jupyter notebook traffic_baseline_model.ipynb
# Streaming local: spark-submit --master local[2] spark_streaming_example.py
```

## 7. Structure
```
data/
  processed/
    primary_sensor_2025-11_spark.parquet|csv
    streaming/primary_sensor_2025-11_last_week.csv
models/
  traffic_lstm_primary_sensor.pt
  lstm_predictions_2025-11.parquet
spark_streaming_example.py
traffic_baseline_model.ipynb
```
