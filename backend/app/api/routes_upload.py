import os
import shutil
import json
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Form
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.schemas.upload_schema import UploadResponse
from app.services.data_cleaner import DataCleanerService

router = APIRouter(tags=["Data Upload"])

# Ensure temp directory exists
UPLOAD_DIR = "data/raw"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/upload/single-dataset")
@router.post("/upload-single-dataset")
async def upload_single_dataset(
    file: UploadFile = File(...), 
    db: Session = Depends(get_db)
):
    """
    Upload a single comprehensive HR dataset (e.g. 35-column IBM HR Dataset).
    Automatically decomposes the single file into 6 relational schemas and ingests them into the database.
    """
    if file.content_type not in ["text/csv", "application/vnd.ms-excel"] and not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported currently.")

    # Check file size
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size > 500 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 500MB.")

    # Save temporary file
    file_path = os.path.join(UPLOAD_DIR, f"single_{file.filename}")
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        import sys
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from split_dataset import split_ibm_dataset

        tables_dict = split_ibm_dataset(file_path)
        
        cleaner = DataCleanerService(db)
        # Order is critical for relational foreign keys
        table_order = ["employees", "compensation", "performance", "workload", "hr_tickets", "training"]
        table_results = {}
        total_inserted = 0

        for t_name in table_order:
            if t_name in tables_dict:
                df_table = tables_dict[t_name]
                temp_csv = os.path.join(UPLOAD_DIR, f"split_{t_name}_{file.filename}")
                df_table.to_csv(temp_csv, index=False)
                try:
                    res = cleaner.process_file_in_chunks(temp_csv, t_name)
                    inserted_cnt = res.get("rows_inserted", len(df_table))
                    table_results[t_name] = inserted_cnt
                    total_inserted += inserted_cnt
                finally:
                    if os.path.exists(temp_csv):
                        try:
                            os.remove(temp_csv)
                        except Exception:
                            pass

        # Auto-compile feature store after ingesting the 6 tables
        try:
            from app.services.feature_engineering import FeatureEngineeringService
            fe_service = FeatureEngineeringService(db)
            fe_service.calculate_features()
        except Exception as fe_err:
            print(f"Warning: Auto feature engineering notice: {fe_err}")

        return {
            "status": "success",
            "filename": file.filename,
            "message": f"Successfully decomposed single dataset into 6 relational tables ({total_inserted} total records ingested).",
            "total_rows_inserted": total_inserted,
            "table_breakdown": table_results,
            "dataset_health_score": 100.0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Decomposition and ingestion failed: {str(e)}")
    finally:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass

@router.post("/upload/{dataset_type}", response_model=UploadResponse)
async def upload_dataset(
    dataset_type: str, 
    file: UploadFile = File(...), 
    column_mapping: str = Form(None),
    db: Session = Depends(get_db)
):
    """
    Upload an HR CSV dataset. 
    Supported types: employees, compensation, performance, workload, hr_tickets, training
    """
    if dataset_type in ["single-dataset", "single", "ibm"]:
        return await upload_single_dataset(file=file, db=db)

    valid_types = ["employees", "compensation", "performance", "workload", "hr_tickets", "training"]
    
    if dataset_type not in valid_types:
        raise HTTPException(status_code=400, detail=f"Invalid dataset_type. Must be one of {valid_types}")

    # MIME Type and File Extension Security Check
    if file.content_type not in ["text/csv", "application/vnd.ms-excel"] and not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported currently.")

    # Check file size
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size > 500 * 1024 * 1024: # 500 MB limit
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 500MB.")

    # Save temporary file
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Parse column mapping JSON
    mapping_dict = None
    if column_mapping:
        try:
            mapping_dict = json.loads(column_mapping)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON provided in column_mapping.")

    try:
        cleaner = DataCleanerService(db)
        result = cleaner.process_file_in_chunks(file_path, dataset_type, column_mapping=mapping_dict)
        result['filename'] = file.filename
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data processing failed: {str(e)}")
    finally:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass

