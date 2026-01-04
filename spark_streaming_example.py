from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import (
    StructType,
    StructField,
    TimestampType,
    DoubleType,
    IntegerType,
)
import numpy as np
import torch
from torch import nn
import torch.serialization

CHUNK_SIZE = 2048

feature_cols = [
    "hour",
    "dayofweek",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "lag_1h",
    "lag_2h",
    "roll_mean_3h",
    "roll_std_6h",
    "is_holiday",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "dow_1",
    "dow_2",
    "dow_3",
    "dow_4",
    "dow_5",
    "dow_6",
    # ...add the remaining lstm_feature_cols here...
]

schema = StructType(
    [StructField("timestamp", TimestampType(), False)]
    + [StructField(name, DoubleType(), True) for name in feature_cols]
    + [
        StructField("vehicles", DoubleType(), True),
        StructField("stream_offset", IntegerType(), True),
    ]
)

class TrafficLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :]).squeeze(-1)

_checkpoint_cache = None

def load_checkpoint_bundle(path: str):
    global _checkpoint_cache
    if _checkpoint_cache is None:
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        model = TrafficLSTM(input_size=len(feature_cols))
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        _checkpoint_cache = {
            "model": model,
            "seq_len": int(bundle["sequence_length"]),
            "mean": np.array(bundle["scaler_mean"], dtype=np.float32),
            "scale": np.array(bundle["scaler_scale"], dtype=np.float32),
        }
    return _checkpoint_cache

def run_lstm_inference(pdf):
    bundle = load_checkpoint_bundle("models/traffic_lstm_primary_sensor.pt")
    seq_len = bundle["seq_len"]
    feature_matrix = pdf[feature_cols].to_numpy(dtype=np.float32)
    feature_matrix = (feature_matrix - bundle["mean"]) / bundle["scale"]
    total = feature_matrix.shape[0]
    if total <= seq_len:
        pdf["lstm_prediction"] = np.nan
        return pdf
    preds = []
    for start in range(seq_len, total, CHUNK_SIZE):
        end = min(total, start + CHUNK_SIZE)
        batch = np.stack(
            [feature_matrix[idx - seq_len : idx] for idx in range(start, end)],
            axis=0,
            dtype=np.float32,
        )
        with torch.no_grad():
            preds.append(bundle["model"](torch.from_numpy(batch)).numpy())
    scored = pdf.iloc[seq_len:].copy()
    scored["lstm_prediction"] = np.concatenate(preds).astype(np.float32)
    return scored

def process_batch(batch_df, batch_id):
    if batch_df.rdd.isEmpty():
        return
    pdf = batch_df.orderBy("timestamp").toPandas()
    scored = run_lstm_inference(pdf)
    print(f"Batch {batch_id} | rows scored: {len(scored)}")
    print(scored[["timestamp", "vehicles", "lstm_prediction"]].head())

spark = (
    SparkSession.builder.appName("traffic-lstm-streaming")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

raw_stream = (
    spark.readStream.format("csv")
    .schema(schema)
    .option("header", "true")
    .option("maxFilesPerTrigger", 1)
    .load("data/processed/streaming")
)

typed_stream = raw_stream.select(
    col("timestamp").cast(TimestampType()).alias("timestamp"),
    *[
        col(name).cast(DoubleType()).alias(name)
        for name in feature_cols
    ],
    col("vehicles").cast(DoubleType()).alias("vehicles"),
    col("stream_offset").cast(IntegerType()).alias("stream_offset"),
)

ordered_df = typed_stream.select(
    *(
        [col("timestamp")]
        + [col(c) for c in feature_cols]
        + [col("vehicles"), col("stream_offset")]
    )
)

query = ordered_df.writeStream.foreachBatch(process_batch).start()
query.awaitTermination()
