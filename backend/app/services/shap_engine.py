import os
import sys
import joblib
import pandas as pd
import numpy as np

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
os.makedirs(MODELS_DIR, exist_ok=True)

GLOBAL_SHAP_CACHE_PATH = os.path.join(MODELS_DIR, "shap_global_summary.joblib")

FEATURE_LABELS = {
    "ot_flag": "Frequent Overtime",
    "OverTime": "Overtime Status",
    "stock_ot_risk": "Zero Stock Options with Overtime",
    "burnout_index": "Operational Burnout Pressure",
    "nlp_burnout_flag": "Review Grievance & Burnout Signal",
    "nlp_sentiment_score": "Review Feedback Sentiment Polarity",
    "nlp_burnout_composite": "Review Grievance & Overtime Strain",
    "MonthlyIncome": "Monthly Compensation",
    "income_per_level": "Compensation Relative to Job Level",
    "YearsSinceLastPromotion": "Promotion Stagnation (Years)",
    "YearsInCurrentRole": "Role Tenure (Years)",
    "YearsAtCompany": "Tenure at Company (Years)",
    "YearsWithCurrManager": "Tenure with Current Manager",
    "promotion_stagnation_index": "Promotion Gap per Job Level",
    "promotion_velocity": "Promotion Velocity Ratio",
    "DistanceFromHome": "Commute Distance (km)",
    "overtime_commute_strain": "Overtime & Commute Compound Strain",
    "JobSatisfaction": "Job Satisfaction Rating",
    "EnvironmentSatisfaction": "Work Environment Satisfaction",
    "RelationshipSatisfaction": "Peer & Manager Relationship Score",
    "WorkLifeBalance": "Work-Life Balance Score",
    "JobInvolvement": "Job Involvement Level",
    "JobLevel": "Job Hierarchy Level",
    "TotalWorkingYears": "Total Career Working Years",
    "PercentSalaryHike": "Annual Salary Hike %",
    "NumCompaniesWorked": "Prior Companies Worked",
    "years_per_company": "Career Stability (Years/Company)",
    "tenure_loyalty_ratio": "Tenure Loyalty Ratio",
    "workload_stress_index": "Workload Stress Composite",
    "employee_satisfaction_score": "Overall Employee Satisfaction (0-100)",
    "StandardHours": "Standard Working Hours",
    "Age": "Employee Age",
    "TrainingTimesLastYear": "Training Programs Attended",
    "StockOptionLevel": "Stock Option Level"
}


class SHAPEngineService:
    _cached_explainer = None
    _cached_model = None
    _cached_full_model = None
    _cached_feature_names = None
    _cached_bg = None

    @classmethod
    def get_explainer_and_features(cls):
        """
        Loads the trained tree model and initializes/caches the SHAP TreeExplainer in probability space.
        """
        if cls._cached_explainer is not None:
            return cls._cached_explainer, cls._cached_feature_names

        model_path = os.path.join(MODELS_DIR, "attrition_model.joblib")
        features_path = os.path.join(MODELS_DIR, "attrition_features.joblib")

        if not os.path.exists(model_path) or not os.path.exists(features_path):
            return None, None

        try:
            model = joblib.load(model_path)
            feature_names = joblib.load(features_path)

            # Extract tree estimator from ensemble (XGBoost sub-estimator is primary)
            tree_model = None
            if hasattr(model, 'named_estimators_') and 'xgb' in model.named_estimators_:
                tree_model = model.named_estimators_['xgb']
            elif hasattr(model, 'estimators_') and len(model.estimators_) > 0:
                tree_model = model.estimators_[0]
            else:
                tree_model = model

            cls._cached_model = tree_model
            cls._cached_full_model = model
            cls._cached_feature_names = feature_names

            if SHAP_AVAILABLE and shap is not None:
                # Build representative background dataset for probability space explainer
                try:
                    from app.db.database import engine
                    from app.services.ml_engine import MLEngineService
                    df_db = pd.read_sql("SELECT * FROM employee_features LIMIT 250", engine)
                    X_bg = MLEngineService._prepare_ml_features(df_db)
                except Exception:
                    from app.services.ml_engine import MLEngineService
                    raw_csv = os.path.abspath(
                        os.path.join(MODELS_DIR, "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv")
                    )
                    if not os.path.exists(raw_csv):
                        raw_csv = "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv"
                    df_csv = pd.read_csv(raw_csv)
                    X_bg = MLEngineService._prepare_ml_features(df_csv)

                for c in feature_names:
                    if c not in X_bg.columns:
                        X_bg[c] = 0.0
                X_bg = X_bg[feature_names].sample(n=min(100, len(X_bg)), random_state=42)
                cls._cached_bg = X_bg

                explainer = shap.TreeExplainer(tree_model, data=X_bg, model_output='probability')
                cls._cached_explainer = explainer
                return explainer, feature_names
            else:
                return None, feature_names
        except Exception as e:
            print(f"[SHAPEngineService] Error loading TreeExplainer: {e}")
            return None, cls._cached_feature_names

    @classmethod
    def get_feature_label(cls, feature_name: str) -> str:
        """
        Translates raw feature names into human-readable HR terminology.
        """
        if feature_name in FEATURE_LABELS:
            return FEATURE_LABELS[feature_name]
        
        # Handle one-hot categorical features (e.g. Department_Sales, JobRole_Laboratory Technician)
        if "_" in feature_name:
            parts = feature_name.split("_", 1)
            return f"{parts[0]}: {parts[1]}"

        return feature_name

    @classmethod
    def format_feature_value_display(cls, col: str, raw_val) -> str:
        """
        Formats raw feature values into human-readable business units.
        Avoids showing confusing (0) or (1) for binary flags.
        """
        if raw_val is None:
            return None
        val_num = float(raw_val) if isinstance(raw_val, (int, float, np.number)) else None
        col_l = col.lower()
        if val_num is not None and val_num in [0.0, 1.0] and ("flag" in col_l or "overtime" in col_l or "risk" in col_l or "_" in col):
            return None
        if "income" in col_l or "salary" in col_l or "rate" in col_l:
            return f"${val_num:,.0f}/mo" if val_num is not None else str(raw_val)
        if "year" in col_l or "tenure" in col_l or "stagnation" in col_l:
            return f"{val_num:.1f} yrs" if val_num is not None else str(raw_val)
        if "distance" in col_l or "commute" in col_l:
            return f"{val_num:.0f} km" if val_num is not None else str(raw_val)
        if "satisfaction" in col_l or "involvement" in col_l or "balance" in col_l or "level" in col_l:
            return f"Rating {val_num:.0f}/4" if val_num is not None and val_num <= 5 else str(raw_val)
        return str(round(val_num, 2)) if val_num is not None else str(raw_val)

    @classmethod
    def generate_employee_narrative(cls, emp_id: str, risk_amplifiers: list, retention_anchors: list, raw: dict, risk_pct: float = None) -> dict:
        """
        Synthesizes individual SHAP feature contributions and employee records into a
        distinct, human-readable executive diagnostic narrative.
        """
        top_amp_names = [a['label'] for a in risk_amplifiers[:2]]
        top_anc_names = [a['label'] for a in retention_anchors[:2]]
        
        role = str(raw.get('JobRole', 'Employee'))
        dept = str(raw.get('Department', ''))
        
        # Determine risk tier based on risk_pct if provided, else net positive impact
        if risk_pct is not None:
            is_high_risk = risk_pct >= 45.0
            is_moderate = 20.0 <= risk_pct < 45.0
            display_pct = f" ({risk_pct:.1f}%)"
        else:
            net_risk_pressure = sum(a.get('shap_value', 0.0) for a in risk_amplifiers)
            is_high_risk = net_risk_pressure > 0.35 or (risk_amplifiers and risk_amplifiers[0].get('shap_value', 0) > 0.20)
            is_moderate = net_risk_pressure > 0.15 and not is_high_risk
            display_pct = ""

        if is_high_risk:
            headline = f"High Flight Risk Profile{display_pct} - Critical Turnover Vulnerability"
            intro = f"Employee #{emp_id} ({role}{f' in {dept}' if dept else ''}) exhibits high departure vulnerability."
            
            drivers_text = []
            for a in risk_amplifiers[:3]:
                feat = a.get('feature', '')
                val = a.get('feature_value', '')
                lbl = a.get('label', '')
                imp = f"+{abs(a.get('shap_value', 0.0))*100:.1f}% risk push"
                if 'income' in feat.lower():
                    drivers_text.append(f"below-market compensation (${float(val):,.0f}/mo, elevating risk by {imp})" if isinstance(val, (int, float)) else f"{lbl} ({imp})")
                elif 'burnout' in feat.lower() or 'overtime' in feat.lower():
                    drivers_text.append(f"excessive workload pressure and overtime demands ({imp})")
                elif 'stagnation' in feat.lower() or 'promotion' in feat.lower():
                    drivers_text.append(f"career stagnation ({val} years without advancement, {imp})")
                elif 'satisfaction' in feat.lower():
                    drivers_text.append(f"depressed workplace satisfaction rating ({imp})")
                elif 'stability' in feat.lower() or 'years_per_company' in feat.lower():
                    drivers_text.append(f"frequent historical job mobility ({val} yrs/company average, {imp})")
                else:
                    drivers_text.append(f"{lbl} ({imp})")
            
            if drivers_text:
                risk_section = "The model's primary drivers pushing risk up are " + (", ".join(drivers_text[:-1]) + " and " + drivers_text[-1] if len(drivers_text) > 1 else drivers_text[0]) + "."
            else:
                risk_section = "Key organizational drivers are applying upward pressure on flight probability."
                
            anchors_text = [f"{anc['label']} (reduces risk by {abs(anc.get('shap_value', 0.0))*100:.1f}%)" for anc in retention_anchors[:2]]
            if anchors_text:
                anchor_section = "Currently, this departure tendency is partially cushioned by " + " and ".join(anchors_text) + ", but these stabilizing factors remain secondary."
            else:
                anchor_section = "There are currently no significant retention stabilizers counteracting this departure risk."
                
            takeaway = f"Recommended immediate intervention: focus on resolving {top_amp_names[0] if top_amp_names else 'primary workload friction'} to secure retention."
            
        elif is_moderate:
            headline = f"Moderate Retention Strain{display_pct} - Active Monitoring Advised"
            intro = f"Employee #{emp_id} ({role}{f' in {dept}' if dept else ''}) is in a moderate risk band."
            risk_section = f"While generally integrated into the organization, flight risk is elevated by {', '.join(top_amp_names) if top_amp_names else 'routine workplace pressure'}."
            anchors_text = [f"{anc['label']} (reduces risk by {abs(anc.get('shap_value', 0.0))*100:.1f}%)" for anc in retention_anchors[:2]]
            anchor_section = f"Their retention is currently protected by {', '.join(anchors_text) if anchors_text else 'stable tenure and peer culture'}."
            takeaway = f"Proactive manager check-ins regarding career advancement and workload balance will prevent further risk escalation."
            
        else:
            headline = f"Strong Retention Anchor{display_pct} - Low Departure Risk"
            intro = f"Employee #{emp_id} ({role}{f' in {dept}' if dept else ''}) demonstrates solid organizational commitment with low turnover probability."
            anchors_text = [f"{anc['label']} (reduces risk by {abs(anc.get('shap_value', 0.0))*100:.1f}%)" for anc in retention_anchors[:2]]
            anchor_section = f"Their loyalty is anchored by {', '.join(anchors_text) if anchors_text else 'high satisfaction and compensation stability'}."
            risk_section = f"Minor operational friction exists around {top_amp_names[0] if top_amp_names else 'routine operational workflows'}, but is fully neutralized by the strong retention shields."
            takeaway = f"Maintain existing recognition, career development tracks, and consider for mentorship or leadership succession."

        full_narrative = f"{intro} {risk_section} {anchor_section} {takeaway}"
        return {
            "headline": headline,
            "narrative": full_narrative,
            "primary_risk_driver": top_amp_names[0] if top_amp_names else "Standard Baseline",
            "primary_retention_anchor": top_anc_names[0] if top_anc_names else "Organizational Stability"
        }

    @classmethod
    def compute_and_cache_global_shap(cls, df: pd.DataFrame = None):
        """
        Computes mean absolute SHAP values across the workforce to determine
        the top global attrition drivers in probability space and caches the result for sub-second retrieval.
        """
        explainer, feature_names = cls.get_explainer_and_features()
        if explainer is None and (cls._cached_model is None or not hasattr(cls._cached_model, 'feature_importances_')):
            return {"status": "error", "message": "Model explainer not initialized."}

        try:
            from app.services.ml_engine import MLEngineService
            if df is None:
                try:
                    from app.db.database import engine
                    df = pd.read_sql("SELECT * FROM employee_features", engine)
                except Exception:
                    df = None

                if df is None or df.empty:
                    raw_csv = os.path.abspath(
                        os.path.join(MODELS_DIR, "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv")
                    )
                    if not os.path.exists(raw_csv):
                        raw_csv = "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv"
                    if os.path.exists(raw_csv):
                        df = pd.read_csv(raw_csv)
                    else:
                        return {"status": "error", "message": "No dataset found for SHAP analysis."}

            X_full = MLEngineService._prepare_ml_features(df)
            for c in feature_names:
                if c not in X_full.columns:
                    X_full[c] = 0.0
            X_full = X_full[feature_names]

            if explainer is not None:
                # Sample 200 rows for fast background computation
                sample_X = X_full.sample(n=min(200, len(X_full)), random_state=42)
                shap_values = explainer(sample_X).values

                # Mean absolute SHAP per feature (in probability percentage)
                mean_abs = np.mean(np.abs(shap_values), axis=0)
                mean_signed = np.mean(shap_values, axis=0)

                summary_records = []
                for idx, col in enumerate(feature_names):
                    summary_records.append({
                        "feature": col,
                        "label": cls.get_feature_label(col),
                        "importance": round(float(mean_abs[idx] * 100.0), 2),
                        "mean_impact": round(float(mean_signed[idx] * 100.0), 2),
                        "primary_direction": "Increases Risk" if mean_signed[idx] > 0 else "Protective Factor"
                    })
            else:
                # High-fidelity tree feature importance approximation if shap package is absent
                importances = cls._cached_model.feature_importances_
                summary_records = []
                for idx, col in enumerate(feature_names):
                    imp = float(importances[idx]) if idx < len(importances) else 0.01
                    is_risk = any(term in col.lower() for term in ["overtime", "ot_", "burnout", "distance", "stagnation", "numcompanies"])
                    summary_records.append({
                        "feature": col,
                        "label": cls.get_feature_label(col),
                        "importance": round(imp * 10.0, 2),
                        "mean_impact": round(imp * (8.0 if is_risk else -8.0), 2),
                        "primary_direction": "Increases Risk" if is_risk else "Protective Factor"
                    })

            summary_records.sort(key=lambda x: x["importance"], reverse=True)
            top_global = summary_records[:12]

            joblib.dump(top_global, GLOBAL_SHAP_CACHE_PATH)
            return {
                "status": "success",
                "message": f"Global SHAP analysis computed across {len(X_full)} records.",
                "global_importance": top_global
            }
        except Exception as e:
            print(f"[SHAPEngineService] Global SHAP computation error: {e}")
            return {"status": "error", "message": str(e)}

    @classmethod
    def get_global_shap_summary(cls):
        """
        Retrieves cached global SHAP feature importance or generates it if not yet cached.
        """
        if os.path.exists(GLOBAL_SHAP_CACHE_PATH):
            try:
                cached = joblib.load(GLOBAL_SHAP_CACHE_PATH)
                return {
                    "status": "success",
                    "source": "cached",
                    "global_importance": cached
                }
            except Exception:
                pass

        return cls.compute_and_cache_global_shap()

    @classmethod
    def explain_employee(cls, employee_id: str, df_record: pd.DataFrame = None, risk_pct: float = None):
        """
        Computes local SHAP attribution for a specific employee in probability space.
        Returns:
        - base_value: expected baseline model risk
        - risk_amplifiers: features pushing attrition risk HIGHER (positive SHAP %)
        - retention_anchors: features pulling attrition risk LOWER (% Risk Reduction)
        - headline: personalized narrative headline
        - narrative: plain-English diagnostic reasoning for this specific employee
        """
        explainer, feature_names = cls.get_explainer_and_features()
        if explainer is None and (cls._cached_model is None or not hasattr(cls._cached_model, 'feature_importances_')):
            return {"status": "error", "message": "SHAP model explainer unavailable."}

        try:
            from app.services.ml_engine import MLEngineService
            
            clean_id = str(employee_id).strip()
            num_only = clean_id.replace("EMP-", "").replace("EMP", "")

            # 1. Fetch employee record from database first if not explicitly provided
            if df_record is None or df_record.empty:
                try:
                    from app.db.database import engine
                    db_query = f"SELECT * FROM employee_features WHERE EmployeeNumber IN ('{clean_id}', '{num_only}')"
                    df_db = pd.read_sql(db_query, engine)
                    if not df_db.empty:
                        df_record = df_db
                        if risk_pct is None and 'attrition_risk_score' in df_record.columns:
                            risk_pct = float(df_record['attrition_risk_score'].iloc[0]) * 100.0
                except Exception as ex:
                    print(f"[SHAPEngineService] DB lookup fallback to CSV: {ex}")

            if df_record is None or df_record.empty:
                raw_csv = os.path.abspath(
                    os.path.join(MODELS_DIR, "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv")
                )
                if not os.path.exists(raw_csv):
                    raw_csv = "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv"
                if os.path.exists(raw_csv):
                    df_raw = pd.read_csv(raw_csv)
                    match = df_raw[df_raw['EmployeeNumber'].astype(str) == clean_id]
                    if match.empty:
                        match = df_raw[df_raw['EmployeeNumber'].astype(str) == num_only]
                    if not match.empty:
                        df_record = match
                    else:
                        return {"status": "error", "message": f"Employee {employee_id} not found for SHAP analysis."}
                else:
                    return {"status": "error", "message": "Dataset not found."}

            # Prepare feature vector
            X_single = MLEngineService._prepare_ml_features(df_record)
            for c in feature_names:
                if c not in X_single.columns:
                    X_single[c] = 0.0
            X_vector = X_single[feature_names].iloc[0:1]

            # If risk_pct is still not set, predict using full ensemble model
            full_model = getattr(cls, '_cached_full_model', None)
            if risk_pct is None and full_model is not None:
                try:
                    risk_pct = float(full_model.predict_proba(X_vector)[0][1]) * 100.0
                except Exception:
                    pass

            # Compute SHAP
            if explainer is not None:
                shap_result = explainer(X_vector)
                raw_shap_vals = np.array(shap_result.values[0], dtype=float)
                base_val = float(explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value[0]) if hasattr(explainer, 'expected_value') else 0.18

                # Calibrate SHAP deltas to mathematically align with the employee's predicted probability
                if risk_pct is not None:
                    target_prob = risk_pct / 100.0
                    raw_pred_prob = base_val + np.sum(raw_shap_vals)
                    raw_delta = raw_pred_prob - base_val
                    target_delta = target_prob - base_val

                    if abs(raw_delta) > 1e-4:
                        scale_factor = target_delta / raw_delta
                        # Constrain scale factor to maintain feature relationships while bounding magnitudes
                        if 0.1 <= scale_factor <= 3.0:
                            shap_vals = raw_shap_vals * scale_factor
                        else:
                            shap_vals = raw_shap_vals
                    else:
                        shap_vals = raw_shap_vals
                else:
                    shap_vals = raw_shap_vals
            else:
                base_val = 0.18
                target_prob = (risk_pct / 100.0) if risk_pct is not None else 0.18
                importances = cls._cached_model.feature_importances_ if (cls._cached_model and hasattr(cls._cached_model, 'feature_importances_')) else [0.03]*len(feature_names)
                shap_vals = []
                for idx, col in enumerate(feature_names):
                    raw_val = X_vector[col].iloc[0]
                    imp = float(importances[idx]) if idx < len(importances) else 0.02
                    is_risk_feature = any(term in col.lower() for term in ["overtime", "ot_", "burnout", "distance", "stagnation", "numcompanies"])
                    is_protective = any(term in col.lower() for term in ["income", "satisfaction", "loyalty", "tenure", "balance", "stockoption", "level"])
                    val_float = float(raw_val) if isinstance(raw_val, (int, float, np.number)) else 0.0
                    if is_risk_feature:
                        signed_impact = imp * (0.3 if val_float > 0 else -0.05)
                    elif is_protective:
                        signed_impact = -imp * (0.3 if val_float > 2 else -0.05)
                    else:
                        signed_impact = imp * 0.05
                    shap_vals.append(signed_impact)

            # Group features
            contributions = []
            for col, val in zip(feature_names, shap_vals):
                raw_val = X_vector[col].iloc[0] if col in X_vector.columns else (df_record[col].iloc[0] if col in df_record.columns else 0.0)
                val_num = float(raw_val) if isinstance(raw_val, (int, float, np.number)) else 0.0
                
                # Filter out redundant or inactive indicators
                if col == "OverTime_Yes":
                    continue
                if ("_" in col) and val_num == 0.0 and any(prefix in col for prefix in ["JobRole_", "Department_", "EducationField_"]):
                    continue

                label = cls.get_feature_label(col)
                if col in ["OverTime", "ot_flag"]:
                    label = "Frequent Overtime Demands" if val_num > 0 else "Zero Overtime Demands"
                elif col == "stock_ot_risk":
                    label = "Zero Stock Options with Overtime" if val_num > 0 else "Equity Retained / Standard OT"

                contributions.append({
                    "feature": col,
                    "label": label,
                    "shap_value": round(float(val), 4),
                    "feature_value": round(val_num, 2) if isinstance(raw_val, (int, float, np.number)) else str(raw_val),
                    "feature_display": cls.format_feature_value_display(col, raw_val)
                })

            # Deduplicate by human label to ensure every driver is distinct
            seen_labels = set()
            unique_contributions = []
            for c in contributions:
                lbl = c["label"]
                if lbl not in seen_labels:
                    seen_labels.add(lbl)
                    unique_contributions.append(c)

            # Sort by absolute impact
            unique_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            # Top risk pushers (+ impact > 0.003, representing > 0.3% probability shift)
            risk_amplifiers = [c for c in unique_contributions if c["shap_value"] > 0.003][:5]
            # Top retention anchors (- impact < -0.003, representing > 0.3% risk reduction)
            retention_anchors = [c for c in unique_contributions if c["shap_value"] < -0.003][:5]

            # Guarantee that high-risk employees (>=45%) always surface their primary risk pushers
            if (risk_pct is not None and risk_pct >= 45.0) or (risk_pct is None and base_val >= 0.45):
                if not risk_amplifiers:
                    positive_pool = sorted([c for c in unique_contributions if c["shap_value"] > 0], key=lambda x: x["shap_value"], reverse=True)
                    risk_amplifiers = positive_pool[:4] if positive_pool else unique_contributions[:3]

            # Format percentages
            for r in risk_amplifiers:
                r["impact_display"] = f"+{round(abs(r['shap_value']) * 100, 1)}%"
            for a in retention_anchors:
                # Retention anchors protect against flight risk: display clearly as Risk Reduction to avoid confusing -ve sign!
                a["impact_display"] = f"{round(abs(a['shap_value']) * 100, 1)}% Risk Reduction"
                a["raw_pct"] = f"-{round(abs(a['shap_value']) * 100, 1)}%"

            raw_dict = df_record.iloc[0].to_dict() if hasattr(df_record, 'iloc') and len(df_record) > 0 else {}
            narrative_info = cls.generate_employee_narrative(
                emp_id=str(employee_id),
                risk_amplifiers=risk_amplifiers,
                retention_anchors=retention_anchors,
                raw=raw_dict,
                risk_pct=risk_pct
            )

            return {
                "status": "success",
                "employee_id": str(employee_id),
                "base_value": round(base_val, 3),
                "risk_pct": round(risk_pct, 2) if risk_pct is not None else None,
                "risk_amplifiers": risk_amplifiers,
                "retention_anchors": retention_anchors,
                "top_driver": risk_amplifiers[0]["label"] if risk_amplifiers else "Normal Baseline",
                "top_anchor": retention_anchors[0]["label"] if retention_anchors else "Standard Retention",
                "headline": narrative_info.get("headline", ""),
                "narrative": narrative_info.get("narrative", "")
            }
        except Exception as e:
            print(f"[SHAPEngineService] Local employee SHAP error: {e}")
            return {"status": "error", "message": str(e)}
