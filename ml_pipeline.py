"""
Wine Quality ML Pipeline
Implements:
1. Random Forest, Gradient Boosting, Neural Network (MLP)
2. Careful Scoring (Macro F1, Weighted F1, MAE, Precision, Recall, Confusion Matrix)
3. Sample Balancing (Comparison of Raw Imbalanced vs Balanced Sample)
4. Explainable AI (XAI) using External Permutation Importance + Tree Feature Importance
5. Wine Aging Potential & Market Price Tier Estimator (11 Chemical Properties + Age + Base Price)
6. Preprocessing & Validation according to LLD specifications
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_absolute_error, confusion_matrix
)
from sklearn.inspection import permutation_importance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "wine_data.csv")

os.makedirs(MODELS_DIR, exist_ok=True)

# 11 Chemical Features + Wine Age definition with Units, Ranges, and Defaults
FEATURE_METADATA = {
    "fixed acidity": {
        "unit": "g(tartaric acid)/dm³",
        "min": 4.0, "max": 16.0, "default": 8.3, "step": 0.1,
        "description": "Primary natural acids providing wine freshness, structure and aging longevity."
    },
    "volatile acidity": {
        "unit": "g(acetic acid)/dm³",
        "min": 0.1, "max": 1.6, "default": 0.52, "step": 0.01,
        "description": "Gaseous vinegar acid; high values cause sour, unpleasant smell and spoilage."
    },
    "citric acid": {
        "unit": "g/dm³",
        "min": 0.0, "max": 1.0, "default": 0.27, "step": 0.01,
        "description": "Found in small quantities; adds 'crispness', floral brightness, and citrus notes."
    },
    "residual sugar": {
        "unit": "g/dm³",
        "min": 0.5, "max": 16.0, "default": 2.5, "step": 0.1,
        "description": "Natural grape sugar remaining after fermentation finishes; provides body & sweetness."
    },
    "chlorides": {
        "unit": "g(sodium chloride)/dm³",
        "min": 0.01, "max": 0.65, "default": 0.08, "step": 0.001,
        "description": "Amount of mineral salt; excessive chlorides lead to harsh salinity."
    },
    "free sulfur dioxide": {
        "unit": "mg/dm³",
        "min": 1.0, "max": 75.0, "default": 14.0, "step": 1.0,
        "description": "Active unbound SO2 protecting wine from microbial growth and rapid oxidation."
    },
    "total sulfur dioxide": {
        "unit": "mg/dm³",
        "min": 6.0, "max": 300.0, "default": 46.0, "step": 1.0,
        "description": "Total SO2 present; too high can mask aromas and cause pungent chemical notes."
    },
    "density": {
        "unit": "g/cm³",
        "min": 0.990, "max": 1.004, "default": 0.9967, "step": 0.0001,
        "description": "Density relative to water; influenced by alcohol content and residual sugar."
    },
    "pH": {
        "unit": "pH scale (0-14)",
        "min": 2.7, "max": 4.1, "default": 3.31, "step": 0.01,
        "description": "Acidity balance; optimal red wine pH is 3.3-3.6 for microbial stability & aging."
    },
    "sulphates": {
        "unit": "g(potassium sulphate)/dm³",
        "min": 0.3, "max": 2.0, "default": 0.65, "step": 0.01,
        "description": "Mineral salts acting as antimicrobial agent and antioxidant; preserves freshness."
    },
    "alcohol": {
        "unit": "% by volume",
        "min": 8.0, "max": 15.0, "default": 10.4, "step": 0.1,
        "description": "Percentage alcohol content; directly correlates with perceived body, warmth & quality."
    },
    "age": {
        "unit": "years",
        "min": 0, "max": 30, "default": 3, "step": 1,
        "description": "Bottle/cellar age of the wine in years since vintage; enhances complexity and price."
    }
}

# Full list (11 chemical properties + age) for UI, validation, and pricing
FEATURES_LIST = list(FEATURE_METADATA.keys())

# Strictly the 11 chemical features used to train & query the UCI ML models
CHEMICAL_FEATURES = [f for f in FEATURES_LIST if f != "age"]


class DataLoader:
    """Loads and performs initial sanity checks on the dataset."""
    @staticmethod
    def load_data(filepath=DATA_PATH):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found at: {filepath}")
        df = pd.read_csv(filepath)
        if 'Id' in df.columns:
            df = df.drop(columns=['Id'])
        if df.isnull().values.any():
            df = df.fillna(df.median(numeric_only=True))
        return df


class SampleBalancer:
    """Balances imbalanced wine classes using systematic oversampling."""
    @staticmethod
    def balance_samples(X, y, random_state=42):
        rng = np.random.RandomState(random_state)
        classes, counts = np.unique(y, return_counts=True)
        max_count = int(np.percentile(counts, 75))
        target_count = max(max_count, 200)

        X_resampled_list = []
        y_resampled_list = []

        for cls in classes:
            idx = np.where(y == cls)[0]
            current_count = len(idx)
            if current_count < target_count:
                chosen_idx = rng.choice(idx, size=target_count, replace=True)
                X_cls = X[chosen_idx].copy()
                noise = rng.normal(0, 0.01 * np.std(X[idx], axis=0, ddof=1) + 1e-6, size=X_cls.shape)
                X_cls += noise
                y_cls = np.full(target_count, cls)
            else:
                X_cls = X[idx]
                y_cls = y[idx]

            X_resampled_list.append(X_cls)
            y_resampled_list.append(y_cls)

        X_resampled = np.vstack(X_resampled_list)
        y_resampled = np.concatenate(y_resampled_list)

        perm = rng.permutation(len(y_resampled))
        return X_resampled[perm], y_resampled[perm]


class WineSommelierEstimator:
    """Estimates Aging Potential (cellar lifespan) and Market Price from Base Price, 11 Chemical Properties & Age."""

    BASE_PRICE = 15.00  # Base bottle price ($)

    @classmethod
    def calculate_aging_and_price(cls, features_dict, predicted_quality):
        # Extract all 11 chemical properties + age with defaults
        fixed_acidity = float(features_dict.get("fixed acidity", FEATURE_METADATA["fixed acidity"]["default"]))
        vol_acidity = float(features_dict.get("volatile acidity", FEATURE_METADATA["volatile acidity"]["default"]))
        citric_acid = float(features_dict.get("citric acid", FEATURE_METADATA["citric acid"]["default"]))
        residual_sugar = float(features_dict.get("residual sugar", FEATURE_METADATA["residual sugar"]["default"]))
        chlorides = float(features_dict.get("chlorides", FEATURE_METADATA["chlorides"]["default"]))
        free_so2 = float(features_dict.get("free sulfur dioxide", FEATURE_METADATA["free sulfur dioxide"]["default"]))
        total_so2 = float(features_dict.get("total sulfur dioxide", FEATURE_METADATA["total sulfur dioxide"]["default"]))
        density = float(features_dict.get("density", FEATURE_METADATA["density"]["default"]))
        ph = float(features_dict.get("pH", FEATURE_METADATA["pH"]["default"]))
        sulphates = float(features_dict.get("sulphates", FEATURE_METADATA["sulphates"]["default"]))
        alcohol = float(features_dict.get("alcohol", FEATURE_METADATA["alcohol"]["default"]))
        age = float(features_dict.get("age", FEATURE_METADATA["age"]["default"]))
        quality = float(predicted_quality)

        # 1. Aging Score calculation (0 to 100)
        aging_score = 40.0
        aging_score += (quality - 5.0) * 15.0
        aging_score += (alcohol - 10.0) * 5.0
        if 3.2 <= ph <= 3.5:
            aging_score += 8.0
        elif ph > 3.6:
            aging_score -= 10.0
        aging_score += (fixed_acidity - 7.0) * 2.0
        if vol_acidity > 0.65:
            aging_score -= (vol_acidity - 0.65) * 35.0
        aging_score += (sulphates - 0.5) * 10.0
        aging_score = max(5.0, min(95.0, aging_score))

        if aging_score < 35:
            aging_tier = "Drink Young (Fresh)"
            aging_window = "1 - 2 Years"
            aging_desc = "Light structure meant to be consumed fresh. Minimal cellar longevity; acidity and fruit are at their peak now."
        elif aging_score < 60:
            aging_tier = "Moderate Cellaring"
            aging_window = "3 - 5 Years"
            aging_desc = "Good structural balance with stable acidity and alcohol. Will develop pleasing secondary aromas over 3 to 5 years."
        elif aging_score < 80:
            aging_tier = "Cellar Worthy (Reserve)"
            aging_window = "6 - 9 Years"
            aging_desc = "High aging potential with robust backbone, optimal pH and protective sulphates. Tannins and esters will soften beautifully."
        else:
            aging_tier = "Grand Vintage (Long Cellar)"
            aging_window = "10 - 15+ Years"
            aging_desc = "Exceptional balance, strong structural alcohol, high protective sulphates, and superb acid spine suited for extended library aging."

        # 2. Price Calculation based on Base Price + 11 Chemical Properties + Age
        chem_adjustment = 0.0
        chem_adjustment += (fixed_acidity - 8.3) * 0.60                      # 1. Fixed acidity structure
        chem_adjustment -= (vol_acidity - 0.52) * 14.00                      # 2. Volatile acidity spoilage penalty
        chem_adjustment += (citric_acid - 0.27) * 5.00                       # 3. Citric acid brightness
        chem_adjustment += (residual_sugar - 2.5) * 0.35                     # 4. Residual sugar body
        chem_adjustment -= (chlorides - 0.08) * 30.00                        # 5. Chlorides salinity penalty
        chem_adjustment += (free_so2 - 14.0) * 0.08                          # 6. Free SO2 freshness protection
        chem_adjustment -= max(0.0, (total_so2 - 100.0)) * 0.04              # 7. Excessive total SO2 penalty
        chem_adjustment -= (density - 0.9967) * 400.00                       # 8. Lower density (richer extract/alcohol) bonus
        chem_adjustment += 2.50 if 3.2 <= ph <= 3.5 else -1.50               # 9. Optimal pH balance
        chem_adjustment += (sulphates - 0.65) * 12.00                        # 10. Sulphates preservation bonus
        chem_adjustment += (alcohol - 10.4) * 3.20                           # 11. Alcohol body & warmth bonus

        # Quality tier adjustment
        quality_adjustment = (quality - 5.0) * 7.50

        # Age appreciation adjustment (higher structural aging score compounds bottle age value)
        structure_multiplier = 0.75 + (aging_score / 100.0) * 0.75
        effective_years = min(age, 15.0) + max(0.0, age - 15.0) * 0.5
        age_adjustment = effective_years * 3.25 * structure_multiplier

        estimated_price = round(max(8.0, cls.BASE_PRICE + chem_adjustment + quality_adjustment + age_adjustment), 2)
        price_min = round(estimated_price * 0.90, 2)
        price_max = round(estimated_price * 1.12, 2)
        price_badge = f"${estimated_price:.2f} (${price_min:.0f}–${price_max:.0f})"

        if estimated_price < 18.0:
            price_tier = "Value / Table Wine"
            price_desc = f"Base price ${cls.BASE_PRICE:.2f} adjusted by 11 chemical readings & {int(age)} yr(s) age. Accessible everyday bottling."
        elif estimated_price < 32.0:
            price_tier = "Commercial Standard"
            price_desc = f"Base price ${cls.BASE_PRICE:.2f} adjusted by 11 chemical readings & {int(age)} yr(s) age. Clean, dependable retail profile."
        elif estimated_price < 55.0:
            price_tier = "Premium Selection"
            price_desc = f"Base price ${cls.BASE_PRICE:.2f} adjusted by 11 chemical readings & {int(age)} yr(s) age. Distinguished varietal character."
        elif estimated_price < 95.0:
            price_tier = "Artisanal Reserve"
            price_desc = f"Base price ${cls.BASE_PRICE:.2f} adjusted by 11 chemical readings & {int(age)} yr(s) age. Boutique lot with strong cellar pedigree."
        else:
            price_tier = "Grand Cru / Icon Collection"
            price_desc = f"Base price ${cls.BASE_PRICE:.2f} adjusted by 11 chemical readings & {int(age)} yr(s) age. Collector-grade vintage valuation."

        return {
            "base_price": cls.BASE_PRICE,
            "estimated_price": estimated_price,
            "age_years": int(age),
            "aging_score": round(aging_score, 1),
            "aging_tier": aging_tier,
            "aging_window": aging_window,
            "aging_description": aging_desc,
            "price_tier": price_tier,
            "price_badge": price_badge,
            "price_min": price_min,
            "price_max": price_max,
            "price_description": price_desc
        }


class ModelPipeline:
    """Main ML pipeline class managing training, evaluation, XAI and persistence."""

    def __init__(self):
        self.df = None
        self.scaler = None
        self.models = {}
        self.metrics = {}
        self.balancing_info = {}
        self.feature_importances = {}
        self.classes_ = []

    def train_and_evaluate(self):
        print("Starting Wine Quality Analyzer ML Pipeline training...")
        self.df = DataLoader.load_data()
        X = self.df[CHEMICAL_FEATURES].values
        y = self.df["quality"].values
        self.classes_ = sorted(list(np.unique(y)))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        X_train_balanced, y_train_balanced = SampleBalancer.balance_samples(
            X_train_scaled, y_train, random_state=42
        )

        orig_cls, orig_counts = np.unique(y_train, return_counts=True)
        bal_cls, bal_counts = np.unique(y_train_balanced, return_counts=True)
        self.balancing_info = {
            "original_distribution": {int(k): int(v) for k, v in zip(orig_cls, orig_counts)},
            "balanced_distribution": {int(k): int(v) for k, v in zip(bal_cls, bal_counts)},
            "total_raw": int(len(y_train)),
            "total_balanced": int(len(y_train_balanced)),
            "insight": "Wine dataset is heavily biased towards scores 5 and 6 (~82%). Minority classes 3, 4, 7 and 8 suffer extreme false negatives without sample balancing."
        }

        model_defs = {
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=12, random_state=42, min_samples_split=3
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.08, max_depth=5, random_state=42
            ),
            "Neural Network": MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                max_iter=400, random_state=42, early_stopping=True
            )
        }

        self.metrics = {"raw_models": {}, "balanced_models": {}}

        for name, model in model_defs.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            self.metrics["raw_models"][name] = self._compute_scores(y_test, y_pred)

        trained_balanced_models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=12, random_state=42, min_samples_split=3
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.08, max_depth=5, random_state=42
            ),
            "Neural Network": MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                max_iter=400, random_state=42, early_stopping=True
            )
        }

        for name, model in trained_balanced_models.items():
            model.fit(X_train_balanced, y_train_balanced)
            y_pred = model.predict(X_test_scaled)
            scores = self._compute_scores(y_test, y_pred)
            self.metrics["balanced_models"][name] = scores
            self.models[name] = model

        rf_model = self.models["Random Forest"]
        gb_model = self.models["Gradient Boosting"]

        rf_gini = rf_model.feature_importances_
        gb_gain = gb_model.feature_importances_

        perm_res = permutation_importance(
            rf_model, X_test_scaled, y_test, n_repeats=10, random_state=42, scoring="f1_weighted"
        )
        perm_imp = perm_res.importances_mean

        feature_analysis = []
        for i, feat in enumerate(CHEMICAL_FEATURES):
            meta = FEATURE_METADATA[feat]
            feature_analysis.append({
                "feature": feat,
                "unit": meta["unit"],
                "rf_importance": round(float(rf_gini[i]), 4),
                "gb_importance": round(float(gb_gain[i]), 4),
                "permutation_importance": round(float(perm_imp[i]), 4),
                "description": meta["description"],
                "default": meta["default"],
                "range": [meta["min"], meta["max"]]
            })

        feature_analysis.sort(key=lambda x: x["permutation_importance"], reverse=True)
        self.feature_importances = feature_analysis

        joblib.dump(self.scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
        for name, model in self.models.items():
            safe_name = name.lower().replace(" ", "_")
            joblib.dump(model, os.path.join(MODELS_DIR, f"{safe_name}.joblib"))

        summary_payload = {
            "classes": [int(c) for c in self.classes_],
            "metrics": self.metrics,
            "balancing_info": self.balancing_info,
            "feature_importances": self.feature_importances,
            "feature_metadata": FEATURE_METADATA
        }
        with open(os.path.join(MODELS_DIR, "pipeline_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

        return summary_payload

    def _compute_scores(self, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
        mae = mean_absolute_error(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=self.classes_)

        return {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "macro_precision": round(float(precision_macro), 4),
            "macro_recall": round(float(recall_macro), 4),
            "mae": round(float(mae), 4),
            "confusion_matrix": cm.tolist(),
            "labels": [int(x) for x in self.classes_],
            "careful_explanation": (
                f"Accuracy ({round(acc*100, 1)}%) is deceptive because 82% of all samples are quality 5 or 6. "
                f"The Macro F1 score ({round(macro_f1, 4)}) and MAE ({round(mae, 3)}) reveal how accurately "
                f"the model handles fine distinctions and extreme minority vintages (scores 3, 4, 7, 8)."
            )
        }

    def predict(self, feature_values_dict, model_name="Random Forest"):
        """Performs real-time prediction (11 chemical features), Sommelier aging analysis, and price valuation (11 chemical features + age)."""
        if not self.models:
            self._load_saved_models()

        if model_name not in self.models:
            model_name = "Random Forest"

        model = self.models[model_name]

        # Sanitize and clamp all 12 inputs (11 chemical + age)
        sanitized_inputs = {}
        for feat in FEATURES_LIST:
            raw_val = feature_values_dict.get(feat)
            val = float(raw_val) if raw_val is not None and raw_val != "" else float(FEATURE_METADATA[feat]["default"])
            min_v = FEATURE_METADATA[feat]["min"]
            max_v = FEATURE_METADATA[feat]["max"]
            sanitized_inputs[feat] = max(min_v, min(max_v, val))

        # Pass only the 11 chemical features to the ML model
        features_vec = [sanitized_inputs[feat] for feat in CHEMICAL_FEATURES]
        X_input = np.array([features_vec])
        X_scaled = self.scaler.transform(X_input)

        predicted_class = int(model.predict(X_scaled)[0])

        probabilities = {}
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)[0]
            for cls_label, p in zip(model.classes_, probs):
                probabilities[int(cls_label)] = round(float(p), 4)

        # Compute Sommelier aging & price using 11 chemical features + age + base price
        sommelier_eval = WineSommelierEstimator.calculate_aging_and_price(
            sanitized_inputs, predicted_class
        )

        if predicted_class <= 4:
            quality_badge = "Low / Deficient"
            badge_color = "red"
        elif predicted_class <= 6:
            quality_badge = "Good Commercial"
            badge_color = "blue"
        elif predicted_class == 7:
            quality_badge = "Premium Quality"
            badge_color = "green"
        else:
            quality_badge = "Exceptional Vintage"
            badge_color = "amber"

        return {
            "model_used": model_name,
            "predicted_quality": predicted_class,
            "quality_badge": quality_badge,
            "badge_color": badge_color,
            "probabilities": probabilities,
            "aging_and_price": sommelier_eval,
            "inputs": sanitized_inputs
        }

    def _load_saved_models(self):
        scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
        if not os.path.exists(scaler_path):
            self.train_and_evaluate()
            return

        self.scaler = joblib.load(scaler_path)
        for name in ["Random Forest", "Gradient Boosting", "Neural Network"]:
            safe_name = name.lower().replace(" ", "_")
            p = os.path.join(MODELS_DIR, f"{safe_name}.joblib")
            if os.path.exists(p):
                self.models[name] = joblib.load(p)

        summary_p = os.path.join(MODELS_DIR, "pipeline_summary.json")
        if os.path.exists(summary_p):
            with open(summary_p, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.metrics = data.get("metrics", {})
                self.balancing_info = data.get("balancing_info", {})
                self.feature_importances = data.get("feature_importances", {})
                self.classes_ = data.get("classes", [3, 4, 5, 6, 7, 8])


if __name__ == "__main__":
    pipeline = ModelPipeline()
    pipeline.train_and_evaluate()
