# MLOps Batch Signal Pipeline

A minimal, reproducible MLOps-style batch job that computes a rolling-mean-based binary trading signal from OHLCV data.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # 10,000-row OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout**; detailed logs go to `run.log`.

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container:
- Runs the full pipeline using the bundled `data.csv` and `config.yaml`
- Prints the final `metrics.json` to stdout
- Exits with code `0` on success, non-zero on failure

### Persist output files (optional)

```bash
docker run --rm -v $(pwd)/output:/app mlops-task
# metrics.json and run.log will be in ./output/
```

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                         |
|-----------|---------|-------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility |
| `window`  | int     | Rolling mean window size (rows)     |
| `version` | string  | Pipeline version tag                |

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 17,
  "seed": 42,
  "status": "success"
}
```

> **Note on `rows_processed`:** With `window=5`, the first 4 rows lack a complete rolling window and are excluded from signal computation. Valid rows = total rows − (window − 1) = 10000 − 4 = 9996.

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']",
  "latency_ms": 3
}
```

---

## Signal Logic

1. **Rolling mean** — computed on the `close` column using the configured `window`. Rows without a full window (first `window-1` rows) are excluded from signal computation (NaN burn-in, not filled).
2. **Signal** — `1` if `close > rolling_mean`, else `0`.
3. **signal_rate** — mean of all valid signal values.

---

## Error Handling

The pipeline handles these gracefully (writes error `metrics.json`, exits non-zero):

- Missing input file
- Missing config file
- Invalid YAML structure
- Missing required config keys (`seed`, `window`, `version`)
- Empty CSV file
- Invalid CSV format
- Missing `close` column
