"""
ml/inference/model_loader.py
-----------------------------
Handles loading the trained model and preprocessing pipeline from disk.
Uses a singleton pattern so models are loaded once at startup.
"""

import joblib
import os
from typing import Optional, Any
from loguru import logger

from backend.core.config import get_settings
from backend.ml.training.preprocessor import get_feature_names, load_pipeline
from backend.ml.inference.explainer import ChurnExplainer

settings = get_settings()


class ModelLoader:
    """
    Singleton class that holds the loaded model + pipeline in memory.
    Loaded once at application startup, reused for every prediction.
    """

    _instance: Optional["ModelLoader"] = None

    def __new__(cls) -> "ModelLoader":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.model: Optional[Any] = None
        self.preprocessor = None
        self.explainer: Optional[ChurnExplainer] = None
        self.feature_names: list = []
        self.model_name: str = "Unknown"
        self._initialized = True

    def load(self) -> bool:
        """
        Load model and pipeline from disk.

        Returns:
            True if successful, False if files not found
        """
        model_path = settings.MODEL_PATH
        pipeline_path = settings.PIPELINE_PATH

        if not os.path.exists(model_path):
            logger.warning(f"Model not found at {model_path}. Train first.")
            return False

        if not os.path.exists(pipeline_path):
            logger.warning(f"Pipeline not found at {pipeline_path}. Train first.")
            return False

        try:
            self.model = joblib.load(model_path)
            self.preprocessor = load_pipeline(pipeline_path)
            self.model_name = type(self.model).__name__
            self.feature_names = get_feature_names(self.preprocessor)

            # Initialize SHAP explainer
            self.explainer = ChurnExplainer(self.model, self.feature_names)

            logger.info(f"Model loaded: {self.model_name}")
            logger.info(f"Feature count: {len(self.feature_names)}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        """Check if the model is ready for inference."""
        return self.model is not None and self.preprocessor is not None


# Global singleton instance
model_loader = ModelLoader()
