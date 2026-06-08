"""
MLOps Batch Job: Rolling Mean Signal Generator
Usage: python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps batch signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler (stderr so stdout stays clean for JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file must be a YAML mapping (key: value pairs)")

    missing = REQUIRED_CONFIG_KEYS - config.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    # Type checks
    if not isinstance(config["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(config['seed']).__name__}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {config['window']}")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError(f"Config 'version' must be a non-empty string, got: {config['version']!r}")

    logger.info(
        "Config loaded — version=%s  seed=%d  window=%d",
        config["version"], config["seed"], config["window"]
    )
    return config


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("Input CSV is empty")
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}")

    if df.empty:
        raise ValueError("Input CSV contains no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {df.columns.tolist()}"
        )

    # Drop rows where 'close' is NaN and warn
    n_before = len(df)
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.warning("Dropped %d rows with missing 'close' values", n_dropped)

    if df.empty:
        raise ValueError("No valid rows remain after dropping NaN 'close' values")

    logger.info("Dataset loaded — %d rows, %d columns", len(df), len(df.columns))
    logger.debug("Columns: %s", df.columns.tolist())
    return df


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------

def compute_signals(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Computing rolling mean with window=%d", window)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    # First (window-1) rows have NaN rolling_mean — exclude from signal computation.
    # Signal column defaults to NaN for those rows; we only compute where rolling_mean is valid.
    logger.info(
        "Rolling mean computed — %d valid rows (first %d rows excluded as burn-in)",
        df["rolling_mean"].notna().sum(),
        window - 1
    )

    logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
    df["signal"] = np.where(
        df["rolling_mean"].notna(),
        (df["close"] > df["rolling_mean"]).astype(int),
        np.nan
    )

    valid_signals = df["signal"].dropna()
    logger.info(
        "Signal generation complete — signal_rate=%.6f  (%d ones / %d valid rows)",
        valid_signals.mean(),
        int(valid_signals.sum()),
        len(valid_signals)
    )
    return df


# ---------------------------------------------------------------------------
# Metrics writing
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Set up logging first (needed even for early errors)
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info("  input  : %s", args.input)
    logger.info("  config : %s", args.config)
    logger.info("  output : %s", args.output)
    logger.info("  log    : %s", args.log_file)

    version = "unknown"   # fallback for error metrics before config loads
    start_time = time.perf_counter()

    try:
        # 1. Load + validate config
        config = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        # 2. Set seed for reproducibility
        np.random.seed(seed)
        logger.info("NumPy random seed set to %d", seed)

        # 3. Load + validate dataset
        df = load_dataset(args.input, logger)

        # 4. Rolling mean + signal
        logger.info("--- Processing pipeline start ---")
        df = compute_signals(df, window, logger)
        logger.info("--- Processing pipeline end ---")

        # 5. Compute final metrics
        valid_signals  = df["signal"].dropna()
        rows_processed = int(df["rolling_mean"].notna().sum())
        signal_rate    = float(round(valid_signals.mean(), 6))
        elapsed_ms     = int((time.perf_counter() - start_time) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     elapsed_ms,
            "seed":           seed,
            "status":         "success",
        }

        logger.info(
            "Metrics summary — rows_processed=%d  signal_rate=%.6f  latency_ms=%d",
            rows_processed, signal_rate, elapsed_ms
        )

        write_metrics(args.output, metrics, logger)

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        logger.error("Job FAILED: %s", exc, exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
            "latency_ms":    elapsed_ms,
        }
        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)

        logger.info("Job ended with status: error")
        logger.info("=" * 60)
        sys.exit(1)

    else:
        logger.info("Job ended with status: success")
        logger.info("=" * 60)
        # Print final metrics JSON to stdout (Docker requirement)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)


if __name__ == "__main__":
    main()
