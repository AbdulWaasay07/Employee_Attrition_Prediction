import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from app.db import models
from app.services.nlp_engine import NLPEngineService

class FeatureEngineeringService:
    def __init__(self, db: Session):
        self.db = db

    def _get_table_as_df(self, model) -> pd.DataFrame:
        query = self.db.query(model)
        df = pd.read_sql(query.statement, self.db.bind)
        return df

    def calculate_features(self):
        # 1. Fetch raw data from the 6 normalized database tables
        employees = self._get_table_as_df(models.Employee)
        if employees.empty:
            return {"status": "success", "message": "No employees found in database."}
            
        compensation = self._get_table_as_df(models.Compensation)
        performance = self._get_table_as_df(models.PerformanceReview)
        workload = self._get_table_as_df(models.WorkloadAttendance)
        hr_tickets = self._get_table_as_df(models.HRTicket)
        training = self._get_table_as_df(models.TrainingEngagement)

        # Standardize EmployeeNumber across all tables for clean joining
        employees['emp_key'] = employees['EmployeeNumber'].astype(str).str.lower().str.strip()
        
        merged_df = employees[['EmployeeNumber', 'emp_key', 'Age', 'Gender', 'MaritalStatus', 'Department', 'JobRole', 'Over18', 'EmployeeCount', 'Attrition']].copy()

        # Merge Table 2: Compensation
        if not compensation.empty and 'EmployeeNumber' in compensation.columns:
            compensation['emp_key'] = compensation['EmployeeNumber'].astype(str).str.lower().str.strip()
            comp_latest = compensation.groupby('emp_key').last().reset_index()
            cols = [c for c in ['emp_key', 'MonthlyIncome', 'DailyRate', 'HourlyRate', 'MonthlyRate', 'PercentSalaryHike', 'StockOptionLevel'] if c in comp_latest.columns]
            merged_df = merged_df.merge(comp_latest[cols], on='emp_key', how='left')

        # Merge Table 3: Workload
        if not workload.empty and 'EmployeeNumber' in workload.columns:
            workload['emp_key'] = workload['EmployeeNumber'].astype(str).str.lower().str.strip()
            wl_latest = workload.groupby('emp_key').last().reset_index()
            cols = [c for c in ['emp_key', 'BusinessTravel', 'DistanceFromHome', 'StandardHours', 'OverTime', 'WorkLifeBalance'] if c in wl_latest.columns]
            merged_df = merged_df.merge(wl_latest[cols], on='emp_key', how='left')

        # Merge Table 4: Performance
        if not performance.empty and 'EmployeeNumber' in performance.columns:
            performance['emp_key'] = performance['EmployeeNumber'].astype(str).str.lower().str.strip()
            perf_latest = performance.groupby('emp_key').last().reset_index()
            cols = [c for c in ['emp_key', 'JobLevel', 'JobInvolvement', 'PerformanceRating', 'TotalWorkingYears', 
                                'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager', 'NumCompaniesWorked'] if c in perf_latest.columns]
            merged_df = merged_df.merge(perf_latest[cols], on='emp_key', how='left')

        # Merge Table 5: HR Tickets
        if not hr_tickets.empty and 'EmployeeNumber' in hr_tickets.columns:
            hr_tickets['emp_key'] = hr_tickets['EmployeeNumber'].astype(str).str.lower().str.strip()
            hr_latest = hr_tickets.groupby('emp_key').last().reset_index()
            cols = [c for c in ['emp_key', 'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction', 'EmployeeFeedback'] if c in hr_latest.columns]
            merged_df = merged_df.merge(hr_latest[cols], on='emp_key', how='left')

        # Fallback for EmployeeFeedback from raw dataset if not in hr_tickets table
        if 'EmployeeFeedback' not in merged_df.columns or merged_df['EmployeeFeedback'].isnull().all():
            try:
                import os
                raw_csv = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "single_WA_Fn-UseC_-HR-Employee-Attrition.csv"))
                if not os.path.exists(raw_csv):
                    raw_csv = "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv"
                if os.path.exists(raw_csv):
                    df_raw = pd.read_csv(raw_csv)
                    if 'EmployeeFeedback' in df_raw.columns:
                        df_raw['emp_key'] = df_raw['EmployeeNumber'].astype(str).str.lower().str.strip()
                        raw_sub = df_raw[['emp_key', 'EmployeeFeedback']].drop_duplicates(subset=['emp_key'])
                        if 'EmployeeFeedback' in merged_df.columns:
                            merged_df = merged_df.drop(columns=['EmployeeFeedback'])
                        merged_df = merged_df.merge(raw_sub, on='emp_key', how='left')
            except Exception as ex:
                print(f"[FeatureEngineering] Fallback loading EmployeeFeedback: {ex}")

        # Merge Table 6: Training
        if not training.empty and 'EmployeeNumber' in training.columns:
            training['emp_key'] = training['EmployeeNumber'].astype(str).str.lower().str.strip()
            trn_latest = training.groupby('emp_key').last().reset_index()
            cols = [c for c in ['emp_key', 'TrainingTimesLastYear', 'Education', 'EducationField'] if c in trn_latest.columns]
            merged_df = merged_df.merge(trn_latest[cols], on='emp_key', how='left')

        # Set fallbacks for missing columns
        defaults = {
            'Age': 35, 'Gender': 'Male', 'MaritalStatus': 'Single', 'Department': 'Research & Development',
            'JobRole': 'Research Scientist', 'Over18': 'Y', 'EmployeeCount': 1, 'Attrition': 'No',
            'MonthlyIncome': 5000.0, 'DailyRate': 800.0, 'HourlyRate': 65.0, 'MonthlyRate': 14000.0,
            'PercentSalaryHike': 15.0, 'StockOptionLevel': 0, 'BusinessTravel': 'Travel_Rarely',
            'DistanceFromHome': 5, 'StandardHours': 80, 'OverTime': 'No', 'WorkLifeBalance': 3,
            'JobLevel': 1, 'JobInvolvement': 3, 'PerformanceRating': 3, 'TotalWorkingYears': 5,
            'YearsAtCompany': 3, 'YearsInCurrentRole': 2, 'YearsSinceLastPromotion': 0,
            'YearsWithCurrManager': 2, 'NumCompaniesWorked': 1, 'EnvironmentSatisfaction': 3,
            'JobSatisfaction': 3, 'RelationshipSatisfaction': 3, 'TrainingTimesLastYear': 2,
            'Education': 3, 'EducationField': 'Life Sciences'
        }
        for col, val in defaults.items():
            if col not in merged_df.columns:
                merged_df[col] = val
            else:
                merged_df[col] = merged_df[col].fillna(val)

        # Ground Truth Attrition Target
        merged_df['is_attrition'] = merged_df['Attrition'].astype(str).str.lower().str.strip().isin(['yes', '1', 'true']).astype(int)

        # Derived HR Domain Metrics
        is_ot = merged_df['OverTime'].astype(str).str.lower().isin(['yes', '1', 'true']).astype(float)
        merged_df['workload_stress_index'] = (merged_df['StandardHours'].astype(float) / 2.0) + (is_ot * 15.0) + (merged_df['DistanceFromHome'].astype(float) * 0.4)
        
        # Promotion velocity
        years_since_promo = np.maximum(merged_df['YearsSinceLastPromotion'].astype(float), 0.5)
        merged_df['promotion_velocity'] = merged_df['YearsInCurrentRole'].astype(float) / years_since_promo
        
        # Satisfaction Score (0 - 100)
        sat_sum = (
            merged_df['EnvironmentSatisfaction'].astype(float) +
            merged_df['JobSatisfaction'].astype(float) +
            merged_df['RelationshipSatisfaction'].astype(float)
        )
        merged_df['employee_satisfaction_score'] = np.clip((sat_sum / 12.0) * 100.0, 0.0, 100.0)

        # Replacement Cost (6 months salary)
        merged_df['estimated_replacement_cost'] = merged_df['MonthlyIncome'].astype(float) * 6.0

        # Initial baseline heuristic risk score
        risk_raw = (
            (is_ot * 0.30) + 
            (np.clip(merged_df['DistanceFromHome'].astype(float) / 30.0, 0.0, 0.20)) +
            ((1.0 - (merged_df['employee_satisfaction_score'] / 100.0)) * 0.35) +
            (np.clip(merged_df['YearsSinceLastPromotion'].astype(float) / 10.0, 0.0, 0.15))
        )
        merged_df['attrition_risk_score'] = np.clip(risk_raw, 0.0, 1.0)

        # Employee Cohort Segment
        def determine_segment(row):
            risk = row['attrition_risk_score']
            perf = row['PerformanceRating']
            # 1. High risk or actual ground-truth attrition → Burnout / Flight Risk
            if row['is_attrition'] == 1 or risk >= 0.45:
                return 'Burnout / Flight Risk'
            # 2. Strong performers with low risk → High Performers
            if perf >= 4 and risk < 0.45:
                return 'High Performers (Low Risk)'
            # 3. Low risk standard tenure/engagement → Underutilized / Stagnant
            return 'Underutilized / Stagnant'

        merged_df['employee_segment'] = merged_df.apply(determine_segment, axis=1)

        # 4. Extract Text & Predict Neural NLP Sentiment Signals
        if 'EmployeeFeedback' not in merged_df.columns:
            merged_df['EmployeeFeedback'] = "Standard operating hours and manageable workload expectations."
        else:
            merged_df['EmployeeFeedback'] = merged_df['EmployeeFeedback'].fillna("Standard operating hours and manageable workload expectations.").astype(str)

        try:
            nlp_preds = NLPEngineService.predict_sentiment(merged_df['EmployeeFeedback'])
            merged_df['nlp_sentiment_score'] = nlp_preds['nlp_sentiment_score'].values
            merged_df['nlp_burnout_flag'] = nlp_preds['nlp_burnout_flag'].values
            merged_df['nlp_sentiment_label'] = nlp_preds['nlp_sentiment_label'].values
        except Exception as e:
            print(f"[FeatureEngineering] NLP prediction fallback: {e}")
            merged_df['nlp_sentiment_score'] = 0.05
            merged_df['nlp_burnout_flag'] = 0.20
            merged_df['nlp_sentiment_label'] = "Neutral / Balanced"

        # Columns to keep for EmployeeFeature table
        feature_columns = [
            'EmployeeNumber', 'Age', 'Gender', 'MaritalStatus', 'Department', 'JobRole',
            'MonthlyIncome', 'DailyRate', 'HourlyRate', 'MonthlyRate', 'PercentSalaryHike', 'StockOptionLevel',
            'BusinessTravel', 'DistanceFromHome', 'StandardHours', 'OverTime', 'WorkLifeBalance',
            'JobLevel', 'JobInvolvement', 'PerformanceRating', 'TotalWorkingYears',
            'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager', 'NumCompaniesWorked',
            'EnvironmentSatisfaction', 'JobSatisfaction', 'RelationshipSatisfaction',
            'TrainingTimesLastYear', 'Education', 'EducationField', 'Attrition', 'is_attrition',
            'workload_stress_index', 'promotion_velocity', 'employee_satisfaction_score',
            'estimated_replacement_cost', 'attrition_risk_score', 'employee_segment',
            'EmployeeFeedback', 'nlp_sentiment_score', 'nlp_burnout_flag', 'nlp_sentiment_label'
        ]

        final_df = merged_df[feature_columns].copy()

        # Clean NaN/Inf values
        for col in final_df.select_dtypes(include=[np.number]).columns:
            final_df[col] = final_df[col].replace([np.inf, -np.inf], 0).fillna(0)

        records = final_df.to_dict(orient='records')

        try:
            self.db.query(models.EmployeeFeature).delete()
            self.db.commit()
            
            self.db.bulk_insert_mappings(models.EmployeeFeature, records)
            self.db.commit()
            return {"status": "success", "features_generated": len(records), "message": f"Successfully compiled HR Feature Store for {len(records)} employees."}
        except Exception as e:
            self.db.rollback()
            return {"status": "error", "message": str(e)}
