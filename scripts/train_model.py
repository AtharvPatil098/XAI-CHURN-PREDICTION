"""
scripts/train_model.py
-----------------------
CLI script to train the churn prediction model.
Run from the project root:

    python scripts/train_model.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv

Downloads the dataset automatically if not found (requires kaggle CLI).
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.ml.training.trainer import train_pipeline
from backend.core.logging import setup_logging
from loguru import logger


def main():
    parser = argparse.ArgumentParser(description="Train the Churn Prediction Model")
    parser.add_argument(
        "--data",
        type=str,
        default="data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        help="Path to the Telco CSV dataset",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory to save trained model artifacts",
    )
    args = parser.parse_args()

    setup_logging()

    if not os.path.exists(args.data):
        logger.error(f"Dataset not found at: {args.data}")
        logger.info(
            "Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
        )
        logger.info("Place the CSV at: data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        sys.exit(1)

    logger.info(f"Training with data: {args.data}")
    logger.info(f"Saving models to: {args.model_dir}")

    result = train_pipeline(data_path=args.data, model_dir=args.model_dir)

    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info(f"Best Model: {result['best_model']}")
    logger.info("Metrics:")
    for k, v in result["best_metrics"].items():
        logger.info(f"  {k}: {v:.4f}")
    logger.info("=" * 60)
    logger.info("Run the API: uvicorn main:app --reload")


if __name__ == "__main__":
    main()
