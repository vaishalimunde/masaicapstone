
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

CATEGORICAL_FEATURES = [
    "line",
    "contract"
]

CANDIDATE_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

TARGET = "churned"


# Load the dataset generated in Part B
def load_features():

    df = pd.read_csv(
        OUTPUT_DIR / "subscriber_features.csv"
    )

    # Preserve the original file order.
    # Do not sort or shuffle the dataset.

    count_columns = [
        "tickets_90d",
        "high_priority_tickets"
    ]

    df[count_columns] = (
        df[count_columns].fillna(0)
    )

    print("\nDATASET INFORMATION")
    print("=" * 50)

    print("Total subscribers:", len(df))
    print("Total churners:", df[TARGET].sum())
    print(
        "Churn rate:",
        round(df[TARGET].mean(), 4)
    )

    assert len(df) == 2388
    assert df[TARGET].sum() == 331

    return df


# Prepare clean machine learning features
def prepare_features(df):

    X = pd.get_dummies(
        df[CANDIDATE_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True
    ).astype(float)

    y = df[TARGET].astype(int)

    print("\nFEATURE INFORMATION")
    print("=" * 50)

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nEncoded feature columns:")

    for column in X.columns:
        print(column)

    print("\nMissing values:")
    print(X.isna().sum())

    assert X.shape == (2388, 12)

    return X, y


# Create the fixed train-test split
def split_data(X, y):

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    return X_train, X_test, y_train, y_test


# Reusable pipeline for later tasks
def build_pipeline(model):

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )


# Task 1: Lazy baseline
def split_and_baseline(
    X_train,
    X_test,
    y_train,
    y_test
):

    # Predict that every customer will stay
    lazy_predictions = np.zeros(
        len(y_test),
        dtype=int
    )

    lazy_accuracy = accuracy_score(
        y_test,
        lazy_predictions
    )

    lazy_recall = recall_score(
        y_test,
        lazy_predictions,
        zero_division=0
    )

    results = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(lazy_accuracy),
        "lazy_recall": float(lazy_recall)
    }

    with open(
        OUTPUT_DIR / "split_and_baseline.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nTRAIN-TEST SPLIT AND BASELINE")
    print("=" * 50)

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


# Task 2: Prepare potential leakage features
def prepare_leakage_features(df):

    leaks = pd.DataFrame(index=df.index)

    leaks["retention_offer_declined"] = (
        df["retention_offer_declined"].astype(float)
    )

    # Convert cancellation reason into a binary indicator.
    # 1 = cancellation reason exists
    # 0 = cancellation reason is empty

    leaks["cancellation_reason"] = (
        df["cancellation_reason"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )

    return leaks

# Task 2A: Single-feature leakage scan
def leakage_scan(df, y):

    scan_features = df[NUMERIC_FEATURES].copy()

    # Median imputation for the diagnostic scan only
    scan_features["avg_resolution_hours"] = (
        scan_features["avg_resolution_hours"]
        .fillna(
            scan_features["avg_resolution_hours"].median()
        )
    )

    leaks = prepare_leakage_features(df)

    scan_features = pd.concat(
        [scan_features, leaks],
        axis=1
    )

    results = []

    for feature in scan_features.columns:

        raw_auc = roc_auc_score(
            y,
            scan_features[feature]
        )

        # Direction-free ROC-AUC
        adjusted_auc = max(
            raw_auc,
            1 - raw_auc
        )

        results.append({
            "feature": feature,
            "single_feature_auc": adjusted_auc,
            "flagged": adjusted_auc >= 0.90
        })

    report = pd.DataFrame(results)

    report = report.sort_values(
        "single_feature_auc",
        ascending=False
    ).reset_index(drop=True)

    assert len(report) == 11

    report.to_csv(
        OUTPUT_DIR / "leakage_scan.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nSINGLE-FEATURE LEAKAGE SCAN")
    print("=" * 65)
    print(report.to_string(index=False))

    return report

# Task 2B: Compare clean and leaked models
def leakage_model_comparison(
    df,
    X_train,
    X_test,
    y_train,
    y_test
):

    leaks = prepare_leakage_features(df)

    # Use exactly the same training and testing subscribers
    X_train_leaks = pd.concat(
        [
            X_train,
            leaks.loc[X_train.index]
        ],
        axis=1
    )

    X_test_leaks = pd.concat(
        [
            X_test,
            leaks.loc[X_test.index]
        ],
        axis=1
    )

    variants = {
        "clean": (
            X_train,
            X_test
        ),
        "with_leaks": (
            X_train_leaks,
            X_test_leaks
        )
    }

    results = []

    for variant, datasets in variants.items():

        train_data, test_data = datasets

        pipeline = build_pipeline(
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )

        # Fit only on training rows
        pipeline.fit(
            train_data,
            y_train
        )

        probabilities = pipeline.predict_proba(
            test_data
        )[:, 1]

        test_auc = roc_auc_score(
            y_test,
            probabilities
        )

        # Extract standardised logistic regression coefficients
        coefficients = (
            pipeline.named_steps["logisticregression"]
            .coef_[0]
        )

        abs_coefficients = np.abs(
            coefficients
        )

        largest_index = np.argmax(
            abs_coefficients
        )

        largest_coefficient = (
            abs_coefficients[largest_index]
        )

        other_coefficients = np.delete(
            abs_coefficients,
            largest_index
        )

        median_other_coefficients = np.median(
            other_coefficients
        )

        results.append({
            "variant": variant,
            "test_auc": test_auc,
            "largest_abs_coefficient":
                largest_coefficient,
            "median_abs_other_coefficients":
                median_other_coefficients
        })

        print(f"\nModel: {variant}")
        print("Number of features:", train_data.shape[1])
        print("Test ROC-AUC:", round(test_auc, 4))

        print(
            "Strongest feature:",
            train_data.columns[largest_index]
        )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "leakage_model_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nLEAKAGE MODEL COMPARISON")
    print("=" * 65)
    print(report.to_string(index=False))

    return report


# Task 3A: Define all 16 machine learning models
def get_models():

    models = {

        # Logistic Regression
        "lr": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        # K-Nearest Neighbors
        "knn_k3": KNeighborsClassifier(
            n_neighbors=3,
            p=2
        ),

        "knn_k5": KNeighborsClassifier(
            n_neighbors=5,
            p=2
        ),

        "knn_k7": KNeighborsClassifier(
            n_neighbors=7,
            p=2
        ),

        "knn_k9": KNeighborsClassifier(
            n_neighbors=9,
            p=2
        ),

        "knn_k11": KNeighborsClassifier(
            n_neighbors=11,
            p=2
        ),

        "knn_k7_manhattan": KNeighborsClassifier(
            n_neighbors=7,
            p=1
        ),

        # Decision Trees
        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=RANDOM_STATE
        ),

        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_STATE
        ),

        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=RANDOM_STATE
        ),

        # Random Forests
        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=RANDOM_STATE
        ),

        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=RANDOM_STATE
        ),

        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=RANDOM_STATE
        ),

        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        # Gradient Boosting
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            max_depth=3,
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    assert len(models) == 16

    return models

# Task 3B: Compare all models using cross-validation
def compare_models(X_train, y_train):

    models = get_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = [
        "f1",
        "roc_auc",
        "accuracy"
    ]

    results = []

    print("\nMODEL COMPARISON")
    print("=" * 65)

    for i, (name, model) in enumerate(
        models.items(), start=1
    ):

        print(
            f"\n[{i}/16] Training {name}...",
            flush=True
        )

        # Reuse the pipeline from Task 1
        pipeline = build_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            error_score="raise"
        )

        # Calculate mean and sample standard deviation
        f1_mean = np.mean(
            scores["test_f1"]
        )

        f1_std = np.std(
            scores["test_f1"],
            ddof=1
        )

        auc_mean = np.mean(
            scores["test_roc_auc"]
        )

        auc_std = np.std(
            scores["test_roc_auc"],
            ddof=1
        )

        accuracy_mean = np.mean(
            scores["test_accuracy"]
        )

        train_accuracy = np.mean(
            scores["train_accuracy"]
        )

        fit_seconds = np.mean(
            scores["fit_time"]
        )

        results.append({
            "model": name,
            "cv_f1_mean": f1_mean,
            "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": accuracy_mean,
            "train_accuracy_mean": train_accuracy,
            "fit_seconds_mean": fit_seconds
        })

        print(f"CV F1: {f1_mean:.4f}")
        print(f"CV AUC: {auc_mean:.4f}")
        print(f"CV accuracy: {accuracy_mean:.4f}")
        print(f"Train accuracy: {train_accuracy:.4f}")
        print(f"Mean fit time: {fit_seconds:.4f}s")

    report = pd.DataFrame(results)

    assert len(report) == 16

    report.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        report.round(4).to_string(index=False)
    )

    best_model = report.loc[
        report["cv_auc_mean"].idxmax()
    ]

    print("\nBEST MODEL BY ROC-AUC")
    print("Model:", best_model["model"])
    print("Mean AUC:", round(best_model["cv_auc_mean"], 4))
    print("Mean F1:", round(best_model["cv_f1_mean"], 4))

    return report


# Task 4: Handle class imbalance
def compare_imbalance(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\nCLASS IMBALANCE COMPARISON")
    print("=" * 65)

    # ----------------------------------------
    # 1. Fit preprocessing on training data
    # ----------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_train_imputed = imputer.fit_transform(
        X_train
    )

    X_test_imputed = imputer.transform(
        X_test
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_imputed
    )

    X_test_scaled = scaler.transform(
        X_test_imputed
    )

    # ----------------------------------------
    # 2. Apply SMOTE to training data only
    # ----------------------------------------

    smote = SMOTE(
        random_state=RANDOM_STATE
    )

    X_train_smote, y_train_smote = (
        smote.fit_resample(
            X_train_scaled,
            y_train
        )
    )

    print("\nBefore SMOTE:")
    print("Training rows:", len(y_train))
    print("Retained:", int((y_train == 0).sum()))
    print("Churned:", int((y_train == 1).sum()))

    print("\nAfter SMOTE:")
    print("Training rows:", len(y_train_smote))

    print(
        "Retained:",
        int((y_train_smote == 0).sum())
    )

    print(
        "Churned:",
        int((y_train_smote == 1).sum())
    )

    print("\nTest rows:", len(y_test))

    assert len(y_train_smote) == 3290
    assert int(y_train_smote.sum()) == 1645
    assert len(y_test) == 478

    # ----------------------------------------
    # 3. Define three training strategies
    # ----------------------------------------

    strategies = {

        "none": (
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),
            X_train_scaled,
            y_train
        ),

        "class_weight_balanced": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ),
            X_train_scaled,
            y_train
        ),

        "smote": (
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),
            X_train_smote,
            y_train_smote
        )
    }

    # ----------------------------------------
    # 4. Train and evaluate each strategy
    # ----------------------------------------

    results = []

    for strategy, settings in strategies.items():

        model, train_data, train_target = settings

        model.fit(
            train_data,
            train_target
        )

        probabilities = model.predict_proba(
            X_test_scaled
        )[:, 1]

        predictions = (
            probabilities >= 0.50
        ).astype(int)

        results.append({

            "strategy": strategy,

            "accuracy": accuracy_score(
                y_test,
                predictions
            ),

            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_test,
                probabilities
            )
        })

    # ----------------------------------------
    # 5. Save imbalance comparison
    # ----------------------------------------

    report = pd.DataFrame(results)

    assert len(report) == 3

    report.to_csv(
        OUTPUT_DIR / "imbalance_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    # ----------------------------------------
    # 6. Update existing baseline JSON
    # ----------------------------------------

    baseline_path = (
        OUTPUT_DIR / "split_and_baseline.json"
    )

    with open(
        baseline_path,
        "r",
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    baseline["smote_train_rows"] = int(
        len(y_train_smote)
    )

    baseline["smote_train_churners"] = int(
        y_train_smote.sum()
    )

    with open(
        baseline_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            baseline,
            file,
            indent=4
        )

    # ----------------------------------------
    # 7. Display results
    # ----------------------------------------

    print("\nIMBALANCE COMPARISON RESULTS")
    print("=" * 65)

    print(
        report.round(4).to_string(index=False)
    )

    print("\nUpdated split_and_baseline.json")

    return report


# Task 5: Cost-based threshold selection
def evaluate_thresholds(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\nCOST-BASED THRESHOLD SELECTION")
    print("=" * 65)

    # ----------------------------------------
    # 1. Define business economics
    # ----------------------------------------

    CONTACT_COST = 500
    RETENTION_RATE = 0.35
    CUSTOMER_VALUE = 4800

    # ----------------------------------------
    # 2. Train plain logistic regression
    # ----------------------------------------

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    pipeline.fit(
        X_train,
        y_train
    )

    # Predict churn probabilities
    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    assert len(probabilities) == 478

    # ----------------------------------------
    # 3. Define all 13 thresholds
    # ----------------------------------------

    thresholds = [
        i / 100
        for i in range(10, 71, 5)
    ]

    results = []

    # ----------------------------------------
    # 4. Evaluate each threshold
    # ----------------------------------------

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Calculate financial benefit
        gross_benefit = (
            tp
            * RETENTION_RATE
            * CUSTOMER_VALUE
        )

        contact_expenses = (
            (tp + fp) * CONTACT_COST
        )

        net_value = (
            gross_benefit
            - contact_expenses
        )

        results.append({

            "threshold": threshold,

            "tp": int(tp),

            "fp": int(fp),

            "fn": int(fn),

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "net_value_inr": round(
                float(net_value), 2
            )
        })

    # ----------------------------------------
    # 5. Save threshold comparison table
    # ----------------------------------------

    report = pd.DataFrame(results)

    assert len(report) == 13

    report.to_csv(
        OUTPUT_DIR / "threshold_table.csv",
        index=False,
        float_format="%.6f"
    )

    print("\nTHRESHOLD COMPARISON TABLE")
    print("=" * 65)

    print(
        report.round(4).to_string(
            index=False
        )
    )

    # ----------------------------------------
    # 6. Find maximum net value
    # ----------------------------------------

    best_net = report.sort_values(
        ["net_value_inr", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    # ----------------------------------------
    # 7. Find maximum F1-score
    # ----------------------------------------

    # On a tie, choose the lower threshold
    best_f1 = report.sort_values(
        ["f1", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    # ----------------------------------------
    # 8. Save chosen threshold JSON
    # ----------------------------------------

    chosen = {

        "threshold": float(
            best_net["threshold"]
        ),

        "net_value_inr": float(
            best_net["net_value_inr"]
        ),

        "f1_optimal_threshold": float(
            best_f1["threshold"]
        ),

        "net_value_at_f1_optimal_inr": float(
            best_f1["net_value_inr"]
        )
    }

    with open(
        OUTPUT_DIR / "chosen_threshold.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chosen,
            file,
            indent=4
        )

    # ----------------------------------------
    # 9. Compare financial outcomes
    # ----------------------------------------

    value_difference = (
        chosen["net_value_inr"]
        - chosen["net_value_at_f1_optimal_inr"]
    )

    print("\nCHOSEN THRESHOLD")
    print("=" * 65)

    for key, value in chosen.items():
        print(f"{key}: {value}")

    print(
        "\nNet value advantage over F1-optimal:",
        value_difference,
        "INR"
    )

    return report, chosen

# Task 5B: Contact cost sensitivity analysis
def analyze_contact_cost(report):

    print("\nDOUBLED CONTACT COST ANALYSIS")
    print("=" * 65)

    sensitivity = report.copy()

    NEW_CONTACT_COST = 1000

    sensitivity["net_value_at_1000_inr"] = (
        sensitivity["tp"] * 0.35 * 4800
        -
        (
            sensitivity["tp"]
            + sensitivity["fp"]
        ) * NEW_CONTACT_COST
    ).round(2)

    best_new = sensitivity.sort_values(
        ["net_value_at_1000_inr", "threshold"],
        ascending=[False, True]
    ).iloc[0]

    print(
        sensitivity[
            [
                "threshold",
                "tp",
                "fp",
                "fn",
                "net_value_inr",
                "net_value_at_1000_inr"
            ]
        ].to_string(index=False)
    )

    print("\nBEST THRESHOLD AT INR 1000")

    print(
        "Threshold:",
        float(best_new["threshold"])
    )

    print(
        "Net value:",
        float(best_new["net_value_at_1000_inr"])
    )

    print(
        "Total customers contacted:",
        int(best_new["tp"] + best_new["fp"])
    )

    print(
        "Actual churners identified:",
        int(best_new["tp"])
    )

    print(
        "Actual churners missed:",
        int(best_new["fn"])
    )

    return sensitivity 

    df = load_features()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_data(X, y)
    )

    # Task 1: Split and baseline
    split_and_baseline(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 2A: Leakage scan
    leakage_scan(df, y)

    # Task 2B: Leakage model comparison
    leakage_model_comparison(
        df,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 3: Compare 16 models
    compare_models(
        X_train,
        y_train
    )

    # Task 4: Handle class imbalance
    compare_imbalance(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nPart D Task 1 completed successfully")
    print("Part D Task 2 completed successfully")
    print("Part D Task 3 completed successfully")
    print("Part D Task 4 completed successfully")


# Task 6A: Logistic regression coefficients
def save_lr_coefficients(X_train, y_train):

    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print("=" * 65)

    # Build plain logistic regression pipeline
    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    # Fit using training rows only
    pipeline.fit(X_train, y_train)

    # Extract the final model from the pipeline
    model = pipeline.steps[-1][1]

    # Extract coefficients
    coefficients = model.coef_[0]

    # Match coefficients to feature names
    report = pd.DataFrame({

        "feature": X_train.columns,

        "coefficient": coefficients
    })

    # Verify all 12 features are present
    assert len(report) == 12

    # Save coefficients
    report.to_csv(
        OUTPUT_DIR / "lr_coefficients.csv",
        index=False,
        float_format="%.6f"
    )

    print(
        report.round(4).to_string(
            index=False
        )
    )

    print("\nSaved lr_coefficients.csv")

    return report

# Task 6B: Out-of-fold churn scoring
def generate_churn_scores(df, X, y):

    print("\nOUT-OF-FOLD CHURN SCORING")
    print("=" * 65)

    # ----------------------------------------
    # 1. Read selected threshold from Task 5
    # ----------------------------------------

    with open(
        OUTPUT_DIR / "chosen_threshold.json",
        "r",
        encoding="utf-8"
    ) as file:

        chosen = json.load(file)

    threshold = float(chosen["threshold"])

    print("High-risk threshold:", threshold)

    print(
        "Medium-risk threshold:",
        threshold / 2
    )

    # ----------------------------------------
    # 2. Build plain logistic regression
    # ----------------------------------------

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    # ----------------------------------------
    # 3. Define stratified 5-fold CV
    # ----------------------------------------

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # ----------------------------------------
    # 4. Generate out-of-fold probabilities
    # ----------------------------------------

    probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    # Verify probability count and range
    assert len(probabilities) == 2388

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # ----------------------------------------
    # 5. Calculate overall OOF ROC-AUC
    # ----------------------------------------

    oof_auc = roc_auc_score(
        y,
        probabilities
    )

    print(
        "\nOOF ROC-AUC:",
        round(oof_auc, 4)
    )

    # ----------------------------------------
    # 6. Assign risk bands
    # ----------------------------------------

    risk_bands = np.select(

        [
            probabilities >= threshold,

            probabilities >= threshold / 2
        ],

        [
            "High",
            "Medium"
        ],

        default="Low"
    )

    # ----------------------------------------
    # 7. Create subscriber score table
    # ----------------------------------------

    scores = pd.DataFrame({

        "subscriber_id":
            df["subscriber_id"].to_numpy(),

        "churn_probability":
            probabilities.round(4),

        "risk_band":
            risk_bands
    })

    assert len(scores) == 2388

    assert scores["subscriber_id"].is_unique

    # Save only required columns
    scores.to_csv(
        OUTPUT_DIR / "churn_scores.csv",
        index=False,
        float_format="%.4f"
    )

    # ----------------------------------------
    # 8. Attach actual churn labels temporarily
    # ----------------------------------------

    evaluation = scores.copy()

    evaluation["churned"] = np.asarray(y)

    # ----------------------------------------
    # 9. Calculate risk-band counts and rates
    # ----------------------------------------

    rows_per_band = {}

    churn_rate_per_band = {}

    for band in ["High", "Medium", "Low"]:

        group = evaluation[
            evaluation["risk_band"] == band
        ]

        rows_per_band[band] = int(
            len(group)
        )

        churn_rate_per_band[band] = (
            round(float(group["churned"].mean()), 4)
            if len(group) > 0
            else None
        )

    # ----------------------------------------
    # 10. Build summary JSON
    # ----------------------------------------

    summary = {

        "oof_roc_auc": round(
            float(oof_auc), 4
        ),

        "threshold": threshold,

        "rows_per_band": rows_per_band,

        "churn_rate_per_band":
            churn_rate_per_band
    }

    assert sum(
        rows_per_band.values()
    ) == 2388

    with open(
        OUTPUT_DIR / "churn_scores_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ----------------------------------------
    # 11. Display results
    # ----------------------------------------

    print("\nFIRST 10 SUBSCRIBER SCORES")

    print(
        scores.head(10).to_string(
            index=False
        )
    )

    print("\nCHURN SCORES SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nSaved churn_scores.csv")

    print("Saved churn_scores_summary.json")

    return scores, summary


def main():

    df = load_features()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = (
        split_data(X, y)
    )

    # Task 1: Split and baseline
    split_and_baseline(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 2A: Leakage scan
    leakage_scan(df, y)

    # Task 2B: Leakage model comparison
    leakage_model_comparison(
        df,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 3: Compare 16 models
    compare_models(
        X_train,
        y_train
    )

    # Task 4: Class imbalance
    compare_imbalance(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Task 5A: Cost-based threshold
    threshold_report, chosen = (
        evaluate_thresholds(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    # Task 5B: Contact cost sensitivity
    analyze_contact_cost(
        threshold_report
    )

    # Task 6A: Model coefficients
    save_lr_coefficients(
        X_train,
        y_train
    )

    # Task 6B: OOF churn scoring
    generate_churn_scores(
        df,
        X,
        y
    )

    print("\n" + "=" * 65)

    print("Part D Task 1 completed successfully")
    print("Part D Task 2 completed successfully")
    print("Part D Task 3 completed successfully")
    print("Part D Task 4 completed successfully")
    print("Part D Task 5 completed successfully")
    print("Part D Task 6 completed successfully")

    print("\nPART D COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":
    main()




