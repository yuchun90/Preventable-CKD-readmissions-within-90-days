"""
Central configuration: data paths, output paths, feature column definitions.

These settings used to be duplicated (with hard-coded Windows absolute paths) in
LGR_bootstrapping.py and RF_KNN_XGBoost_bootstrapping.py. They are now read from
environment variables or the defaults below, so the code runs on any machine / CI.
"""

import os
from pathlib import Path

# Project root (override with the CKD_PROJECT_ROOT environment variable).
PROJECT_ROOT = Path(os.environ.get("CKD_PROJECT_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
TUNING_DIR = PROJECT_ROOT / "config" / "best_params"
# Intermediate tuning results (one row per seed and model). The path has no date in it
# on purpose: resumable tuning relies on finding the previous file.
TUNING_RESULTS_DIR = RESULTS_DIR / "tuning"

# Prefer a fixed file name (e.g. final_data.csv) and track versions with git/DVC
# instead of encoding the date in the file name. Override with CKD_DATA_FILENAME.
DATA_FILE = DATA_DIR / os.environ.get("CKD_DATA_FILENAME", "final_data.csv")

# Outcome columns evaluated by run_bootstrap (one full bootstrap run per column):
#   Outcome      : readmission within 90 days (the primary outcome)
#   Outcome_SID  : outcome defined as an inpatient hospitalization
#   Outcome_ED   : outcome defined as an emergency department (ED) visit
#   Outcome_6m, Outcome_1y  : the same outcome observed over 6 months / 1 year
#                             instead of 90 days
# Add a column name to this list to predict an additional target.
OUTCOME_COLS = ["Outcome", "Outcome_SID", "Outcome_ED", "Outcome_6m", "Outcome_1y"]

# Kept for backward compatibility (first element of OUTCOME_COLS), so code that
# still imports TARGET_COL does not break.
TARGET_COL = OUTCOME_COLS[0]

# Hyperparameters are tuned ONCE, on this column, and the resulting best parameters
# are shared by every outcome in OUTCOME_COLS. Override with CKD_TUNING_OUTCOME.
TUNING_OUTCOME = os.environ.get("CKD_TUNING_OUTCOME", "Outcome")

FEATURE_COLS = [
    "AGE", "FEMALE",
    "CKD_stage",
    "diabetes_TypeI", "diabetes_TypeII", "diabetes_BothIII", "diabetes_Other",
    "isHTN_Heart", "isHTN_Kidney", "isHTN_Cardio", "isHTN_Urg",
    "isLiverDz", "isMentalIssue",
    "Utils_SID", "Utils_SEDD", "Utils_SASD",
    "is_myocardial_infarction", "is_congestive_heart_failure",
    "is_peripheral_vascular_disease", "is_cerebrovascular_disease",
    "is_dementia", "is_chronic_pulmonary_disease", "is_rheumatic_disease",
    "is_peptic_ulcer_disease", "is_mild_liver_disease", "is_severe_liver_disease",
    "is_hemiplegia_paraplegia", "non_metastatic_cancer",
    "is_metastatic_solid_tumor", "is_aids_hiv", "is_renal_disease",
    "diabetes_no_complication", "diabetes_with_complication",
    "RACE_2", "RACE_3", "RACE_4", "RACE_5", "RACE_6",
    "Medicaid", "Private_insurance", "Other", "Miscellaneous",
    "ZIPINC_QRTL_1", "ZIPINC_QRTL_2", "ZIPINC_QRTL_3",
]

ALL_RACE_COLS = ["RACE_2", "RACE_3", "RACE_4", "RACE_5", "RACE_6"]

# Race groups use the LGR-style definition:
#   'RACE_1'                              -> White (reference group: RACE_2..6 all 0)
#   'RACE_2'                              -> African American
#   ['RACE_3','RACE_4','RACE_5','RACE_6'] -> Other
#   None                                  -> ALL
RACE_GROUPS = [
    ("RACE_1", "White"),
    ("RACE_2", "African American"),
    (["RACE_3", "RACE_4", "RACE_5", "RACE_6"], "Other"),
    (None, "ALL"),
]

N_SPLITS = 100
TEST_SIZE = 0.2
RANDOM_SEED_BASE = 0  # split i uses random_state=i

MODEL_TYPES = ["LogisticRegression", "KNN", "RF", "XGBoost"]
