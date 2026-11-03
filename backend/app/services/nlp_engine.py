import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    optim = None
    TORCH_AVAILABLE = False

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "nlp_model.pt")
VEC_PATH = os.path.join(MODELS_DIR, "nlp_vectorizer.joblib")


if TORCH_AVAILABLE:
    class HRReviewNet(nn.Module):
        """
        Lightweight, fast CPU PyTorch Dense Neural Network with multi-task heads:
        1. Sentiment Score Head (-1.0 to +1.0 via Tanh)
        2. Burnout Risk Head (0.0 to 1.0 via Sigmoid)
        """
        def __init__(self, in_features: int = 192):
            super(HRReviewNet, self).__init__()
            self.fc1 = nn.Linear(in_features, 64)
            self.bn1 = nn.BatchNorm1d(64)
            self.relu = nn.ReLU()
            self.dropout1 = nn.Dropout(0.15)

            self.fc2 = nn.Linear(64, 32)
            self.bn2 = nn.BatchNorm1d(32)
            self.dropout2 = nn.Dropout(0.1)

            # Multi-task heads
            self.sentiment_head = nn.Sequential(
                nn.Linear(32, 1),
                nn.Tanh()
            )
            self.burnout_head = nn.Sequential(
                nn.Linear(32, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            x = self.dropout1(self.relu(self.bn1(self.fc1(x))))
            x = self.dropout2(self.relu(self.bn2(self.fc2(x))))
            sentiment = self.sentiment_head(x)
            burnout = self.burnout_head(x)
            return sentiment, burnout
else:
    class HRReviewNet:
        def __init__(self, in_features: int = 192):
            pass


class NLPEngineService:
    _cached_model = None
    _cached_vec = None

    @classmethod
    def load_model(cls):
        if not TORCH_AVAILABLE:
            return None, None

        if cls._cached_model is not None and cls._cached_vec is not None:
            return cls._cached_model, cls._cached_vec

        if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
            try:
                vec = joblib.load(VEC_PATH)
                num_features = len(vec.get_feature_names_out())
                model = HRReviewNet(in_features=num_features)
                model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
                model.eval()
                cls._cached_model = model
                cls._cached_vec = vec
                return model, vec
            except Exception as e:
                print(f"[NLPEngineService] Warning: Failed to load trained NLP weights: {e}")

        return None, None

    @classmethod
    def train_nlp_model(cls, df: pd.DataFrame = None, epochs: int = 60, lr: float = 0.005):
        """
        Trains the PyTorch HRReviewNet on employee review text and saves artifacts.
        Runs in ~1-2 seconds on CPU.
        """
        if not TORCH_AVAILABLE:
            return {"status": "warning", "message": "PyTorch is not installed in the active environment. Running in zero-dependency lexical analysis mode."}
        if df is None or "EmployeeFeedback" not in df.columns:
            raw_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv")
            )
            if not os.path.exists(raw_path):
                raw_path = "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv"
            if os.path.exists(raw_path):
                df = pd.read_csv(raw_path)
            else:
                return {"status": "error", "message": "Dataset not found for NLP training."}

        texts = df["EmployeeFeedback"].fillna("Standard professional engagement and balanced work schedule.").astype(str).tolist()
        
        env_sat = pd.to_numeric(df.get("EnvironmentSatisfaction", 3), errors="coerce").fillna(3.0).values
        job_sat = pd.to_numeric(df.get("JobSatisfaction", 3), errors="coerce").fillna(3.0).values
        rel_sat = pd.to_numeric(df.get("RelationshipSatisfaction", 3), errors="coerce").fillna(3.0).values
        is_att = df.get("Attrition", "No").astype(str).str.lower().isin(["yes", "1", "true"]).astype(float).values
        is_ot = df.get("OverTime", "No").astype(str).str.lower().isin(["yes", "1", "true"]).astype(float).values
        dist = pd.to_numeric(df.get("DistanceFromHome", 5), errors="coerce").fillna(5.0).values

        # Calibrated sentiment targets (-1.0 to 1.0)
        avg_sat = (env_sat + job_sat + rel_sat) / 3.0
        # Sat scaled from [1, 4] to [-0.6, +0.8]
        sat_component = (avg_sat - 2.5) * 0.55
        
        # Semantic text analysis for ground truth calibration
        s_series = pd.Series(texts).astype(str).str.lower()
        has_grievance = s_series.str.contains(
            r"seeking|excessive|stress|burnout|lack of|late-night|friction|underpaid|stagnant|overworked|leaving|quit",
            regex=True
        ).values
        has_praise = s_series.str.contains(
            r"rewarding|manageable|thriving|supportive team|great culture|fair compensation",
            regex=True
        ).values
        
        text_penalty = np.where(has_grievance, 0.70, 0.0) - np.where(has_praise & ~has_grievance, 0.35, 0.0)
        sentiment_targets = sat_component - (is_att * 0.40) - (is_ot * 0.20) - text_penalty
        sentiment_targets = np.clip(sentiment_targets, -0.95, 0.95).astype(np.float32)

        # Calibrated burnout risk probability (0.0 to 1.0)
        burnout_raw = (is_att * 0.30) + (is_ot * 0.25) + np.where(has_grievance, 0.50, 0.0) + ((4.0 - avg_sat) / 3.0 * 0.25)
        burnout_targets = np.clip(burnout_raw, 0.05, 0.95).astype(np.float32)

        # Fit TF-IDF Vectorizer
        vectorizer = TfidfVectorizer(max_features=192, ngram_range=(1, 2), stop_words="english", min_df=2)
        X_vec = vectorizer.fit_transform(texts).toarray().astype(np.float32)

        # PyTorch Tensors
        X_tensor = torch.tensor(X_vec, dtype=torch.float32)
        y_sent_tensor = torch.tensor(sentiment_targets, dtype=torch.float32).unsqueeze(1)
        y_burn_tensor = torch.tensor(burnout_targets, dtype=torch.float32).unsqueeze(1)

        # Initialize HRReviewNet
        model = HRReviewNet(in_features=X_vec.shape[1])
        model.train()

        criterion_mse = nn.MSELoss()
        criterion_bce = nn.BCELoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        # Fast training loop on CPU
        for epoch in range(epochs):
            optimizer.zero_grad()
            pred_sent, pred_burn = model(X_tensor)
            loss_sent = criterion_mse(pred_sent, y_sent_tensor)
            loss_burn = criterion_bce(pred_burn, y_burn_tensor)
            total_loss = (loss_sent * 1.2) + (loss_burn * 1.0)
            total_loss.backward()
            optimizer.step()

        model.eval()

        # Save artifacts
        torch.save(model.state_dict(), MODEL_PATH)
        joblib.dump(vectorizer, VEC_PATH)

        cls._cached_model = model
        cls._cached_vec = vectorizer

        return {
            "status": "success",
            "message": f"Trained PyTorch HRReviewNet across {len(texts)} employee reviews in {epochs} epochs.",
            "final_loss": round(float(total_loss.item()), 4),
            "features_extracted": int(X_vec.shape[1])
        }

    @classmethod
    def predict_sentiment(cls, texts):
        """
        Runs neural inference on text input (single string or iterable of strings).
        Returns dict or DataFrame with:
        - nlp_sentiment_score (float, -1.0 to 1.0)
        - nlp_burnout_flag (float, 0.0 to 1.0)
        - nlp_sentiment_label ('Positive Culture', 'Neutral / Balanced', 'Grievance / Burnout')
        """
        is_single = isinstance(texts, str)
        if is_single:
            text_list = [texts]
        elif isinstance(texts, (pd.Series, np.ndarray)):
            text_list = texts.fillna("Standard work schedule and manageable responsibilities.").astype(str).tolist()
        elif isinstance(texts, list):
            text_list = [str(t) if pd.notna(t) and t else "Standard work schedule and manageable responsibilities." for t in texts]
        else:
            text_list = [str(texts)]

        # Critical grievance and flight intent keywords that override polite compliments
        severe_neg_phrases = [
            "seeking new opportunities", "seeking opportunities elsewhere", "seeking other opportunities",
            "seeking new role", "excessive workload", "workplace stress", "lack of advancement",
            "lack of clear advancement", "late-night", "late night", "burnout", "unreasonable deadlines",
            "toxic", "underpaid", "low pay", "quitting", "leaving", "friction", "stagnation",
            "overworked", "micromanaged", "demanding deadlines", "seeking new"
        ]
        neg_keywords = ["overtime", "burnout", "exhausted", "demanding", "stress", "unreasonable", "tight", "attrition", "leave", "strained", "frustrated", "unfair", "stagnant"]
        pos_keywords = ["balance", "rewarding", "supportive", "manageable", "positive", "collaborative", "healthy", "growth", "fair", "engaged", "transparent", "thriving"]

        model, vec = cls.load_model()

        if model is not None and vec is not None:
            try:
                X_vec = vec.transform(text_list).toarray().astype(np.float32)
                X_tensor = torch.tensor(X_vec, dtype=torch.float32)
                with torch.no_grad():
                    sent_preds, burn_preds = model(X_tensor)
                    sent_scores = sent_preds.squeeze(-1).numpy()
                    burn_scores = burn_preds.squeeze(-1).numpy()

                results = []
                for idx, (s, b) in enumerate(zip(sent_scores, burn_scores)):
                    raw_text_lower = text_list[idx].lower()
                    has_severe = any(phrase in raw_text_lower for phrase in severe_neg_phrases)

                    s_val = round(float(np.clip(s, -1.0, 1.0)), 4)
                    b_val = round(float(np.clip(b, 0.0, 1.0)), 4)

                    if has_severe:
                        # Override: severe grievance/burnout signal present in text
                        s_val = min(s_val, -0.45)
                        b_val = max(b_val, 0.75)
                        label = "Grievance / Burnout"
                    elif s_val >= 0.15 and b_val < 0.40:
                        label = "Positive Culture"
                    elif s_val <= -0.10 or b_val >= 0.45:
                        label = "Grievance / Burnout"
                    else:
                        label = "Neutral / Balanced"

                    results.append({
                        "nlp_sentiment_score": s_val,
                        "nlp_burnout_flag": b_val,
                        "nlp_sentiment_label": label
                    })

                if is_single:
                    return results[0]
                return pd.DataFrame(results)
            except Exception as e:
                print(f"[NLPEngineService] Inference exception, using fallback: {e}")

        # Lexical Fallback Analyzer (Zero-fail safe)
        results = []
        for t in text_list:
            lower = str(t).lower()
            has_severe = any(phrase in lower for phrase in severe_neg_phrases)
            neg_count = sum(1 for w in neg_keywords if w in lower)
            pos_count = sum(1 for w in pos_keywords if w in lower)

            if has_severe:
                s_val = max(-0.90, -0.55 - 0.1 * neg_count)
                b_val = min(0.95, 0.75 + 0.05 * neg_count)
                label = "Grievance / Burnout"
            elif pos_count > neg_count:
                s_val = min(0.85, 0.30 + 0.15 * (pos_count - neg_count))
                b_val = max(0.05, 0.20 - 0.05 * pos_count)
                label = "Positive Culture"
            elif neg_count > pos_count:
                s_val = max(-0.90, -0.35 - 0.15 * (neg_count - pos_count))
                b_val = min(0.95, 0.55 + 0.10 * neg_count)
                label = "Grievance / Burnout"
            else:
                s_val = 0.05
                b_val = 0.20
                label = "Neutral / Balanced"

            results.append({
                "nlp_sentiment_score": round(float(s_val), 4),
                "nlp_burnout_flag": round(float(b_val), 4),
                "nlp_sentiment_label": label
            })

        if is_single:
            return results[0]
        return pd.DataFrame(results)
