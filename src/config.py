"""Shared configuration, schema definitions, and physical validation bounds for Project JalRakshak."""

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "water_potability.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_DATA_PATH = PROCESSED_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DIR / "test.csv"
CLEANED_DATA_PATH = PROCESSED_DIR / "water_potability_cleaned_reference.csv"
SCHEMA_SUMMARY_PATH = PROCESSED_DIR / "schema_summary.json"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MEMBER1_MODEL_PATH = ARTIFACTS_DIR / "member1_regressor.joblib"
MEMBER2_CLF_PATH = ARTIFACTS_DIR / "member2_classifier.joblib"
MEMBER2_ANOMALY_PATH = ARTIFACTS_DIR / "member2_anomaly.joblib"
MEMBER3_CLUSTER_PATH = ARTIFACTS_DIR / "member3_clusterer.joblib"
CLUSTER_PROFILES_PATH = ARTIFACTS_DIR / "cluster_profiles.json"
MLOPS_REGISTRY_PATH = ARTIFACTS_DIR / "mlops_registry.json"
MONITORING_LOG_PATH = ARTIFACTS_DIR / "monitoring_log.jsonl"

MODEL_VERSION = "1.1.0-bciml503"
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_CLASS = "Potability"
DEFAULT_REG_TARGET = "ph"

FEATURE_NAMES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

# Physical bounds enforce realistic sensor validation; assumed units reflect the public Kaggle schema
# because water_potability.csv does not embed measurement unit headers.
FEATURE_SPECS = {
    "ph": {
        "label": "pH",
        "unit": "pH units (assumed)",
        "physical_min": 0.0,
        "physical_max": 14.0,
        "default": 7.04,
    },
    "Hardness": {
        "label": "Hardness",
        "unit": "mg/L as CaCO3 (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 196.97,
    },
    "Solids": {
        "label": "Total Dissolved Solids",
        "unit": "ppm / mg/L (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 20927.83,
    },
    "Chloramines": {
        "label": "Chloramines",
        "unit": "ppm / mg/L (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 7.13,
    },
    "Sulfate": {
        "label": "Sulfate",
        "unit": "mg/L (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 333.07,
    },
    "Conductivity": {
        "label": "Conductivity",
        "unit": "uS/cm (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 421.89,
    },
    "Organic_carbon": {
        "label": "Organic Carbon",
        "unit": "ppm / mg/L (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 14.22,
    },
    "Trihalomethanes": {
        "label": "Trihalomethanes",
        "unit": "ug/L (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 66.62,
    },
    "Turbidity": {
        "label": "Turbidity",
        "unit": "NTU (assumed)",
        "physical_min": 0.0,
        "physical_max": None,
        "default": 3.96,
    },
}

DATA_TYPES_CATALOG = {
    "ph": "Quantitative Continuous (Interval scale, 0-14 acidity/alkalinity)",
    "Hardness": "Quantitative Continuous (Ratio scale)",
    "Solids": "Quantitative Continuous (Ratio scale)",
    "Chloramines": "Quantitative Continuous (Ratio scale)",
    "Sulfate": "Quantitative Continuous (Ratio scale)",
    "Conductivity": "Quantitative Continuous (Ratio scale)",
    "Organic_carbon": "Quantitative Continuous (Ratio scale)",
    "Trihalomethanes": "Quantitative Continuous (Ratio scale)",
    "Turbidity": "Quantitative Continuous (Ratio scale)",
    "Potability": "Qualitative Binary Nominal (0 = Not Potable, 1 = Potable)",
}

DISCLAIMER_TEXT = (
    "JalRakshak AI is a machine learning-based water-quality screening prototype. "
    "Its predictions are not official drinking-water certification. "
    "Laboratory testing and applicable regulatory standards are required to establish water safety."
)
