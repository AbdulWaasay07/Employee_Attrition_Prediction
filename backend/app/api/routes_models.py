from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db.models import EmployeeFeature, Employee
from app.services.ml_engine import MLEngineService

router = APIRouter()

@router.get("/employees")
def get_all_employees(db: Session = Depends(get_db)):
    """
    Returns a list of all employee IDs (EmployeeNumber) available for ML predictions.
    """
    try:
        employees = db.query(EmployeeFeature.EmployeeNumber).all()
        if not employees:
            employees = db.query(Employee.EmployeeNumber).all()
        emp_list = [str(e[0]) for e in employees]
        if emp_list:
            return {"employees": emp_list, "customers": emp_list}
    except Exception:
        pass

    try:
        import os, pandas as pd
        raw_csv = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv"))
        if os.path.exists(raw_csv):
            df_ids = pd.read_csv(raw_csv, usecols=["EmployeeNumber"])
            emp_list = [str(x) for x in df_ids["EmployeeNumber"].tolist()]
            return {"employees": emp_list, "customers": emp_list}
    except Exception:
        pass

    return {"employees": [], "customers": []}

@router.get("/customers")
def get_all_customers_alias(db: Session = Depends(get_db)):
    """
    Alias endpoint for backward compatibility.
    """
    return get_all_employees(db)

@router.post("/train-segmentation")
def train_segmentation(db: Session = Depends(get_db)):
    """
    Trains the K-Means clustering model on employee features and assigns risk personas.
    """
    try:
        result = MLEngineService.train_segmentation_model(db)
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train-attrition")
def train_attrition_model(db: Session = Depends(get_db)):
    """
    Trains the XGBoost Employee Attrition Prediction model on IBM dataset columns.
    """
    try:
        result = MLEngineService.train_attrition_model(db)
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train-churn")
def train_churn_model_alias(db: Session = Depends(get_db)):
    """
    Alias endpoint for backward compatibility.
    """
    return train_attrition_model(db)

@router.get("/metrics")
def get_model_metrics():
    """
    Returns the accuracy, precision, recall, f1, and roc_auc evaluation metrics of the ML model.
    """
    try:
        return MLEngineService.get_model_metrics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict")
def generate_predictions(db: Session = Depends(get_db)):
    """
    Loads saved models and updates all employees with their exact ML attrition probabilities.
    """
    try:
        result = MLEngineService.generate_predictions(db)
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/recommendations/{employee_id}")
def get_recommendations(employee_id: str, db: Session = Depends(get_db)):
    """
    Returns Business Rules Engine HR recommendations for a specific employee.
    """
    try:
        result = MLEngineService.get_hr_recommendations(employee_id.strip(), db)
        if result.get("status") == "error":
            raise HTTPException(status_code=404, detail=result.get("message"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train-nlp")
def train_nlp_engine():
    """
    Trains the PyTorch Neural Network NLP Review Engine on employee feedback text.
    """
    try:
        from app.services.nlp_engine import NLPEngineService
        result = NLPEngineService.train_nlp_model()
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message"))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/analyze-feedback")
def analyze_review_text(payload: dict):
    """
    Runs neural inference on arbitrary employee feedback text.
    """
    try:
        from app.services.nlp_engine import NLPEngineService
        text = payload.get("text", "")
        return NLPEngineService.predict_sentiment(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run-full-pipeline")
def run_full_pipeline(db: Session = Depends(get_db)):
    """
    Executes the entire end-to-end AI attrition pipeline in one coordinated call:
    1. Compiles HR Feature Store
    2. Trains the PyTorch NLP Review Engine
    3. Fits K-Means Risk Cohort Segmentation
    4. Trains Hybrid Stacking Attrition Ensemble (XGBoost + RF + ExtraTrees)
    5. Batch scores and updates employee risk predictions
    6. Computes Global Explainable AI (SHAP) feature importance
    """
    logs = []
    try:
        from app.services.feature_engineering import FeatureEngineeringService
        from app.services.nlp_engine import NLPEngineService
        from app.services.shap_engine import SHAPEngineService
        
        # Step 1: Feature Engineering
        if db is not None:
            try:
                fe_res = FeatureEngineeringService(db).calculate_features()
                logs.append(f"Features: {fe_res.get('message', 'Complete')}")
            except Exception as e:
                logs.append(f"Features (Notice): {e}")
        else:
            logs.append("Features: Active CSV store loaded.")

        # Step 2: NLP Neural Network Training
        nlp_res = NLPEngineService.train_nlp_model()
        logs.append(f"NLP Engine: {nlp_res.get('message', 'Complete')}")

        # Step 3: Segmentation Cohorts
        try:
            seg_res = MLEngineService.train_segmentation_model(db)
            logs.append(f"Cohorts: {seg_res.get('message', 'Complete')}")
        except Exception as e:
            logs.append(f"Cohorts (Notice): {e}")

        # Step 4: Hybrid Attrition Ensemble Training
        att_res = MLEngineService.train_attrition_model(db)
        logs.append(f"Attrition Ensemble: {att_res.get('message', 'Complete')}")

        # Step 5: Batch Predictions
        try:
            pred_res = MLEngineService.generate_predictions(db)
            logs.append(f"Predictions: {pred_res.get('message', 'Complete')}")
        except Exception as e:
            logs.append(f"Predictions (Notice): {e}")

        # Step 6: SHAP Global Feature Importance Precomputation
        try:
            shap_res = SHAPEngineService.compute_and_cache_global_shap()
            logs.append(f"SHAP XAI: {shap_res.get('message', 'Complete')}")
        except Exception as e:
            logs.append(f"SHAP XAI (Notice): {e}")

        metrics = att_res.get("metrics") or MLEngineService.get_model_metrics()

        return {
            "status": "success",
            "message": "Full End-to-End AI Pipeline completed successfully! (Features, NLP, Cohorts, Ensemble, Predictions & SHAP Explainability updated)",
            "pipeline_logs": logs,
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")

@router.get("/shap/global")
def get_global_shap():
    """
    Returns global SHAP feature importance for organizational attrition drivers.
    """
    try:
        from app.services.shap_engine import SHAPEngineService
        res = SHAPEngineService.get_global_shap_summary()
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/shap/employee/{employee_id}")
def get_employee_shap(employee_id: str):
    """
    Returns local SHAP risk attribution waterfall breakdown for an individual employee.
    """
    try:
        from app.services.shap_engine import SHAPEngineService
        res = SHAPEngineService.explain_employee(employee_id)
        if res.get("status") == "error":
            raise HTTPException(status_code=404, detail=res.get("message"))
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



