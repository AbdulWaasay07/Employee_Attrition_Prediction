import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from app.db import models
from typing import Dict, Any
import uuid

class DataCleanerService:
    def __init__(self, db: Session):
        self.db = db
        
    def _get_expected_columns(self, dataset_type: str) -> list:
        if dataset_type == "employees":
            return ["EmployeeNumber", "Age", "Gender", "MaritalStatus", "Department", "JobRole", "Over18", "EmployeeCount", "Attrition"]
        elif dataset_type == "compensation":
            return ["comp_id", "EmployeeNumber", "MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel"]
        elif dataset_type == "performance":
            return ["review_id", "EmployeeNumber", "JobLevel", "JobInvolvement", "PerformanceRating", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "NumCompaniesWorked"]
        elif dataset_type == "workload":
            return ["workload_id", "EmployeeNumber", "BusinessTravel", "DistanceFromHome", "StandardHours", "OverTime", "WorkLifeBalance"]
        elif dataset_type == "hr_tickets":
            return ["ticket_id", "EmployeeNumber", "EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "EmployeeFeedback"]
        elif dataset_type == "training":
            return ["event_id", "EmployeeNumber", "TrainingTimesLastYear", "Education", "EducationField"]
        return []

    def process_file_in_chunks(self, file_path: str, dataset_type: str, column_mapping: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Reads a CSV file in chunks to prevent memory exhaustion,
        applies dynamic column mapping, cleaning logic, smart upserting, and inserts into the database.
        """
        chunk_size = 10000
        total_rows = 0
        inserted = 0
        rejected = 0
        errors = []
        imputed_cells = 0

        # Mapping dataset_type to SQLAlchemy models
        model_mapping = {
            "employees": models.Employee,
            "compensation": models.Compensation,
            "performance": models.PerformanceReview,
            "workload": models.WorkloadAttendance,
            "hr_tickets": models.HRTicket,
            "training": models.TrainingEngagement
        }

        if dataset_type not in model_mapping:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")
            
        target_model = model_mapping[dataset_type]
        valid_model_columns = {c.name for c in target_model.__table__.columns}
        valid_model_columns_lower = {c.name.lower(): c.name for c in target_model.__table__.columns}

        # Read CSV in chunks
        try:
            with pd.read_csv(file_path, chunksize=chunk_size) as reader:
                for chunk_index, chunk in enumerate(reader):
                    total_rows += len(chunk)
                    
                    # 1. Standardize column names mapping
                    col_map = {}
                    for col in chunk.columns:
                        clean_col = str(col).strip()
                        lower_col = clean_col.lower()
                        # Map employee_id to EmployeeNumber
                        if lower_col in ["employee_id", "employeeid", "emp_id", "id"]:
                            col_map[col] = "EmployeeNumber"
                        elif lower_col in valid_model_columns_lower:
                            col_map[col] = valid_model_columns_lower[lower_col]
                        else:
                            col_map[col] = clean_col
                    chunk = chunk.rename(columns=col_map)
                    
                    # 1.5 Explicit Custom Column Mapping if provided
                    if column_mapping:
                        clean_mapping = {}
                        for k, v in column_mapping.items():
                            tgt = str(v).strip()
                            if tgt.lower() in valid_model_columns_lower:
                                clean_mapping[str(k).strip()] = valid_model_columns_lower[tgt.lower()]
                            else:
                                clean_mapping[str(k).strip()] = tgt
                        chunk = chunk.rename(columns=clean_mapping)
                        
                    # 2. Domain-specific cleaning for IBM schemas
                    if dataset_type == "employees":
                        chunk = self._clean_employees(chunk)
                    elif dataset_type == "compensation":
                        chunk = self._clean_compensation(chunk)
                    elif dataset_type == "performance":
                        chunk = self._clean_performance(chunk)
                    elif dataset_type == "workload":
                        chunk = self._clean_workload(chunk)
                    elif dataset_type == "hr_tickets":
                        chunk = self._clean_hr_tickets(chunk)
                    elif dataset_type == "training":
                        chunk = self._clean_training(chunk)
                    
                    # 3. Advanced Generic Cleaning
                    chunk = self._generic_cleaning(chunk)
                    
                    imputed_cells += int(chunk.isnull().sum().sum())
                    
                    # 4. Convert DataFrame to List of Dicts for SQLAlchemy, filtering to target model columns only
                    raw_records = chunk.to_dict(orient="records")
                    records = []
                    for record in raw_records:
                        clean_record = {}
                        for key, value in record.items():
                            if key in valid_model_columns:
                                if pd.isna(value):
                                    clean_record[key] = None
                                elif isinstance(value, pd.Timestamp):
                                    clean_record[key] = value.to_pydatetime()
                                else:
                                    clean_record[key] = value
                        records.append(clean_record)
                    
                    # 5. Smart Deduplication & Bulk Insert
                    pk_cols = [pk.name for pk in target_model.__mapper__.primary_key]
                    if len(pk_cols) == 1:
                        pk_col = pk_cols[0]
                        incoming_pks = [r[pk_col] for r in records if pk_col in r and r[pk_col] is not None]
                        if incoming_pks:
                            try:
                                pk_attr = getattr(target_model, pk_col)
                                self.db.query(target_model).filter(pk_attr.in_(incoming_pks)).delete(synchronize_session=False)
                                self.db.commit()
                            except Exception:
                                self.db.rollback()

                    try:
                        self.db.bulk_insert_mappings(target_model, records)
                        self.db.commit()
                        inserted += len(records)
                    except Exception as e:
                        self.db.rollback()
                        row_inserted = 0
                        row_rejected = 0
                        for idx, rec in enumerate(records):
                            try:
                                obj = target_model(**rec)
                                self.db.merge(obj)
                                self.db.commit()
                                row_inserted += 1
                            except Exception as row_err:
                                self.db.rollback()
                                row_rejected += 1
                                errors.append({"row_number": chunk_index * chunk_size + idx, "issue": f"Row insert failed: {str(row_err)}"})
                        inserted += row_inserted
                        rejected += row_rejected
                        
        except pd.errors.EmptyDataError:
            pass

        # Calculate Health Score
        if total_rows > 0:
            total_cells = total_rows * len(chunk.columns)
            imputed_pct = (imputed_cells / total_cells) * 100
            score = (inserted / total_rows) * 100 - (imputed_pct * 0.5)
        else:
            score = 0.0

        return {
            "dataset_type": dataset_type,
            "total_rows_processed": total_rows,
            "rows_inserted": inserted,
            "rows_rejected": rejected,
            "dataset_health_score": round(max(0, min(100, score)), 2),
            "errors": errors[:100]
        }

    def _generic_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates()
        
        # Categorical Encoding (strip whitespace)
        for col in df.select_dtypes(include=['object']).columns:
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()
            
        # Numerical Imputation (Median)
        for col in df.select_dtypes(include=['number']).columns:
            if 'number' in col.lower() or 'id' in col.lower():
                continue
            median_val = df[col].median()
            if pd.isna(median_val): 
                median_val = 0
            df[col] = df[col].fillna(median_val)
                
        return df

    def _clean_employees(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'EmployeeNumber' not in df.columns or df['EmployeeNumber'].isnull().all():
            df['EmployeeNumber'] = [f"EMP{i+1:05d}" for i in range(len(df))]
        else:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        if 'Age' in df.columns:
            df['Age'] = pd.to_numeric(df['Age'], errors='coerce').fillna(35).astype(int)

        if 'Department' in df.columns:
            df['Department'] = df['Department'].astype(str).str.strip().replace({'Nan': 'Research & Development', '': 'Research & Development'})

        if 'JobRole' in df.columns:
            df['JobRole'] = df['JobRole'].astype(str).str.strip().replace({'Nan': 'Research Scientist', '': 'Research Scientist'})

        if 'Attrition' in df.columns:
            df['Attrition'] = df['Attrition'].astype(str).str.strip().str.title().replace({'0': 'No', '1': 'Yes', 'False': 'No', 'True': 'Yes'})

        if 'Gender' in df.columns:
            df['Gender'] = df['Gender'].astype(str).str.strip().str.title()

        if 'MaritalStatus' in df.columns:
            df['MaritalStatus'] = df['MaritalStatus'].astype(str).str.strip().str.title()

        return df

    def _clean_compensation(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'comp_id' not in df.columns or df['comp_id'].isnull().all():
            df['comp_id'] = [str(uuid.uuid4()) for _ in range(len(df))]
        else:
            mask = df['comp_id'].isnull() | (df['comp_id'] == '')
            if mask.any():
                df.loc[mask, 'comp_id'] = [str(uuid.uuid4()) for _ in range(mask.sum())]

        if 'EmployeeNumber' in df.columns:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        for col in ['MonthlyIncome', 'DailyRate', 'HourlyRate', 'MonthlyRate', 'PercentSalaryHike']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)

        if 'StockOptionLevel' in df.columns:
            df['StockOptionLevel'] = pd.to_numeric(df['StockOptionLevel'], errors='coerce').fillna(0).astype(int)

        return df

    def _clean_performance(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'review_id' not in df.columns or df['review_id'].isnull().all():
            df['review_id'] = [str(uuid.uuid4()) for _ in range(len(df))]
        else:
            mask = df['review_id'].isnull() | (df['review_id'] == '')
            if mask.any():
                df.loc[mask, 'review_id'] = [str(uuid.uuid4()) for _ in range(mask.sum())]

        if 'EmployeeNumber' in df.columns:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        for col in ['JobLevel', 'JobInvolvement', 'PerformanceRating', 'TotalWorkingYears', 
                    'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 
                    'YearsWithCurrManager', 'NumCompaniesWorked']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(1).astype(int)

        return df

    def _clean_workload(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'workload_id' not in df.columns or df['workload_id'].isnull().all():
            df['workload_id'] = [str(uuid.uuid4()) for _ in range(len(df))]
        else:
            mask = df['workload_id'].isnull() | (df['workload_id'] == '')
            if mask.any():
                df.loc[mask, 'workload_id'] = [str(uuid.uuid4()) for _ in range(mask.sum())]

        if 'EmployeeNumber' in df.columns:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        if 'DistanceFromHome' in df.columns:
            df['DistanceFromHome'] = pd.to_numeric(df['DistanceFromHome'], errors='coerce').fillna(5).astype(int)

        if 'StandardHours' in df.columns:
            df['StandardHours'] = pd.to_numeric(df['StandardHours'], errors='coerce').fillna(80).astype(int)

        if 'WorkLifeBalance' in df.columns:
            df['WorkLifeBalance'] = pd.to_numeric(df['WorkLifeBalance'], errors='coerce').fillna(3).astype(int)

        if 'OverTime' in df.columns:
            df['OverTime'] = df['OverTime'].astype(str).str.strip().str.title().replace({'1': 'Yes', '0': 'No', 'True': 'Yes', 'False': 'No'})

        return df

    def _clean_hr_tickets(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'ticket_id' not in df.columns or df['ticket_id'].isnull().all():
            df['ticket_id'] = [str(uuid.uuid4()) for _ in range(len(df))]
        else:
            mask = df['ticket_id'].isnull() | (df['ticket_id'] == '')
            if mask.any():
                df.loc[mask, 'ticket_id'] = [str(uuid.uuid4()) for _ in range(mask.sum())]

        if 'EmployeeNumber' in df.columns:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        for col in ['EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(3).clip(1, 4).astype(int)

        if 'EmployeeFeedback' in df.columns:
            df['EmployeeFeedback'] = df['EmployeeFeedback'].fillna("").astype(str)

        return df

    def _clean_training(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'event_id' not in df.columns or df['event_id'].isnull().all():
            df['event_id'] = [str(uuid.uuid4()) for _ in range(len(df))]
        else:
            mask = df['event_id'].isnull() | (df['event_id'] == '')
            if mask.any():
                df.loc[mask, 'event_id'] = [str(uuid.uuid4()) for _ in range(mask.sum())]

        if 'EmployeeNumber' in df.columns:
            df['EmployeeNumber'] = df['EmployeeNumber'].astype(str).str.strip()

        if 'TrainingTimesLastYear' in df.columns:
            df['TrainingTimesLastYear'] = pd.to_numeric(df['TrainingTimesLastYear'], errors='coerce').fillna(2).astype(int)

        if 'Education' in df.columns:
            df['Education'] = pd.to_numeric(df['Education'], errors='coerce').fillna(3).astype(int)

        if 'EducationField' in df.columns:
            df['EducationField'] = df['EducationField'].astype(str).str.strip()

        return df
