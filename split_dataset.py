# -*- coding: utf-8 -*-
"""
split_dataset.py
Decomposes a single comprehensive HR dataset (such as the 35-column IBM HR Analytics dataset)
directly into the 6 normalized relational datasets with exact IBM attribute columns:

1. mock_employees.csv
   Columns: EmployeeNumber, Age, Gender, MaritalStatus, Department, JobRole, Over18, EmployeeCount, Attrition

2. mock_compensation.csv
   Columns: comp_id, EmployeeNumber, MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, StockOptionLevel

3. mock_workload.csv
   Columns: workload_id, EmployeeNumber, BusinessTravel, DistanceFromHome, StandardHours, OverTime, WorkLifeBalance

4. mock_performance.csv
   Columns: review_id, EmployeeNumber, JobLevel, JobInvolvement, PerformanceRating, TotalWorkingYears,
            YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked

5. mock_hr_tickets.csv
   Columns: ticket_id, EmployeeNumber, EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction

6. mock_training.csv
   Columns: event_id, EmployeeNumber, TrainingTimesLastYear, Education, EducationField
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

IBM_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate", "Department",
    "DistanceFromHome", "Education", "EducationField", "EmployeeCount",
    "EmployeeNumber", "EnvironmentSatisfaction", "Gender", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
    "MaritalStatus", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked",
    "Over18", "OverTime", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StandardHours", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager", "EmployeeFeedback"
]

def split_ibm_dataset(df_or_path, output_dir=None):
    """
    Takes an IBM HR DataFrame or CSV file path and normalizes it into 6 relational DataFrames
    preserving all 35 IBM columns across the 6 schemas.
    
    Returns:
        dict of {table_name: pd.DataFrame}
    """
    if isinstance(df_or_path, str):
        if not os.path.exists(df_or_path):
            raise FileNotFoundError(f"Input file not found: {df_or_path}")
        df = pd.read_csv(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
    else:
        raise ValueError("df_or_path must be a file path string or pandas DataFrame")

    # Standardize column names (strip whitespace and handle casing)
    col_lookup = {col.lower().strip(): col for col in df.columns}
    
    def get_col(col_name, default_val=None):
        lower = col_name.lower().strip()
        if lower in col_lookup:
            return df[col_lookup[lower]]
        return pd.Series([default_val] * len(df))

    # Standardize EmployeeNumber
    if "employeenumber" in col_lookup:
        emp_ids = [str(x).strip() if pd.notna(x) else f"EMP{i+1:05d}" for i, x in enumerate(df[col_lookup["employeenumber"]])]
    elif "employee_id" in col_lookup:
        emp_ids = [str(x).strip() for x in df[col_lookup["employee_id"]]]
    else:
        emp_ids = [f"EMP{i+1:05d}" for i in range(len(df))]

    n_rows = len(df)

    # -------------------------------------------------------------
    # 1. Employees Table
    # Columns: EmployeeNumber, Age, Gender, MaritalStatus, Department, JobRole, Over18, EmployeeCount, Attrition
    # -------------------------------------------------------------
    df_employees = pd.DataFrame({
        "EmployeeNumber": emp_ids,
        "Age": get_col("Age", 30).fillna(30).astype(int),
        "Gender": get_col("Gender", "Male").fillna("Male").astype(str),
        "MaritalStatus": get_col("MaritalStatus", "Single").fillna("Single").astype(str),
        "Department": get_col("Department", "Research & Development").fillna("Research & Development").astype(str),
        "JobRole": get_col("JobRole", "Research Scientist").fillna("Research Scientist").astype(str),
        "Over18": get_col("Over18", "Y").fillna("Y").astype(str),
        "EmployeeCount": get_col("EmployeeCount", 1).fillna(1).astype(int),
        "Attrition": get_col("Attrition", "No").fillna("No").astype(str)
    })

    # -------------------------------------------------------------
    # 2. Compensation Table
    # Columns: comp_id, EmployeeNumber, MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, StockOptionLevel
    # -------------------------------------------------------------
    df_compensation = pd.DataFrame({
        "comp_id": [f"CMP{i+1:06d}" for i in range(n_rows)],
        "EmployeeNumber": emp_ids,
        "MonthlyIncome": get_col("MonthlyIncome", 5000.0).fillna(5000.0).astype(float),
        "DailyRate": get_col("DailyRate", 800.0).fillna(800.0).astype(float),
        "HourlyRate": get_col("HourlyRate", 65.0).fillna(65.0).astype(float),
        "MonthlyRate": get_col("MonthlyRate", 14000.0).fillna(14000.0).astype(float),
        "PercentSalaryHike": get_col("PercentSalaryHike", 15.0).fillna(15.0).astype(float),
        "StockOptionLevel": get_col("StockOptionLevel", 0).fillna(0).astype(int)
    })

    # -------------------------------------------------------------
    # 3. Workload Table
    # Columns: workload_id, EmployeeNumber, BusinessTravel, DistanceFromHome, StandardHours, OverTime, WorkLifeBalance
    # -------------------------------------------------------------
    df_workload = pd.DataFrame({
        "workload_id": [f"WRK{i+1:06d}" for i in range(n_rows)],
        "EmployeeNumber": emp_ids,
        "BusinessTravel": get_col("BusinessTravel", "Travel_Rarely").fillna("Travel_Rarely").astype(str),
        "DistanceFromHome": get_col("DistanceFromHome", 5).fillna(5).astype(int),
        "StandardHours": get_col("StandardHours", 80).fillna(80).astype(int),
        "OverTime": get_col("OverTime", "No").fillna("No").astype(str),
        "WorkLifeBalance": get_col("WorkLifeBalance", 3).fillna(3).astype(int)
    })

    # -------------------------------------------------------------
    # 4. Performance Table
    # Columns: review_id, EmployeeNumber, JobLevel, JobInvolvement, PerformanceRating, TotalWorkingYears,
    #          YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, NumCompaniesWorked
    # -------------------------------------------------------------
    df_performance = pd.DataFrame({
        "review_id": [f"REV{i+1:06d}" for i in range(n_rows)],
        "EmployeeNumber": emp_ids,
        "JobLevel": get_col("JobLevel", 1).fillna(1).astype(int),
        "JobInvolvement": get_col("JobInvolvement", 3).fillna(3).astype(int),
        "PerformanceRating": get_col("PerformanceRating", 3).fillna(3).astype(int),
        "TotalWorkingYears": get_col("TotalWorkingYears", 5).fillna(5).astype(int),
        "YearsAtCompany": get_col("YearsAtCompany", 3).fillna(3).astype(int),
        "YearsInCurrentRole": get_col("YearsInCurrentRole", 2).fillna(2).astype(int),
        "YearsSinceLastPromotion": get_col("YearsSinceLastPromotion", 0).fillna(0).astype(int),
        "YearsWithCurrManager": get_col("YearsWithCurrManager", 2).fillna(2).astype(int),
        "NumCompaniesWorked": get_col("NumCompaniesWorked", 1).fillna(1).astype(int)
    })

    # -------------------------------------------------------------
    # 5. HR Tickets Table (Sentiment & Satisfaction)
    # Columns: ticket_id, EmployeeNumber, EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, EmployeeFeedback
    # -------------------------------------------------------------
    df_hr_tickets = pd.DataFrame({
        "ticket_id": [f"TCK{i+1:06d}" for i in range(n_rows)],
        "EmployeeNumber": emp_ids,
        "EnvironmentSatisfaction": get_col("EnvironmentSatisfaction", 3).fillna(3).astype(int),
        "JobSatisfaction": get_col("JobSatisfaction", 3).fillna(3).astype(int),
        "RelationshipSatisfaction": get_col("RelationshipSatisfaction", 3).fillna(3).astype(int),
        "EmployeeFeedback": get_col("EmployeeFeedback", "Good workplace culture and manageable responsibilities.").fillna("Good workplace culture and manageable responsibilities.").astype(str)
    })

    # -------------------------------------------------------------
    # 6. Training Table
    # Columns: event_id, EmployeeNumber, TrainingTimesLastYear, Education, EducationField
    # -------------------------------------------------------------
    df_training = pd.DataFrame({
        "event_id": [f"TRN{i+1:06d}" for i in range(n_rows)],
        "EmployeeNumber": emp_ids,
        "TrainingTimesLastYear": get_col("TrainingTimesLastYear", 2).fillna(2).astype(int),
        "Education": get_col("Education", 3).fillna(3).astype(int),
        "EducationField": get_col("EducationField", "Life Sciences").fillna("Life Sciences").astype(str)
    })

    result_dict = {
        "employees": df_employees,
        "compensation": df_compensation,
        "workload": df_workload,
        "performance": df_performance,
        "hr_tickets": df_hr_tickets,
        "training": df_training
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        filename_map = {
            "employees": "mock_employees.csv",
            "compensation": "mock_compensation.csv",
            "workload": "mock_workload.csv",
            "performance": "mock_performance.csv",
            "hr_tickets": "mock_hr_tickets.csv",
            "training": "mock_training.csv"
        }
        for name, table_df in result_dict.items():
            fname = filename_map.get(name, f"mock_{name}.csv")
            out_file = os.path.join(output_dir, fname)
            table_df.to_csv(out_file, index=False)
            print(f"[Exported] {out_file} ({len(table_df)} rows, {len(table_df.columns)} columns)")

    return result_dict

def main():
    parser = argparse.ArgumentParser(
        description="Decompose a single IBM HR dataset CSV (35 columns) into 6 normalized relational tables with exact IBM attributes."
    )
    parser.add_argument("input_file", nargs="?", default=None, help="Path to the single IBM HR CSV file.")
    parser.add_argument("--output-dir", "-o", default="Mock Data", help="Target directory for output CSVs (default: 'Mock Data').")
    
    args = parser.parse_args()

    # Look for fallback IBM files if not provided
    input_file = args.input_file
    if not input_file:
        candidates = [
            "backend/data/raw/single_WA_Fn-UseC_-HR-Employee-Attrition.csv",
            "WA_Fn-UseC_-HR-Employee-Attrition.csv",
            "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
        ]
        for c in candidates:
            if os.path.exists(c):
                input_file = c
                break

    if not input_file or not os.path.exists(input_file):
        print(f"Error: IBM HR Dataset not found at '{input_file}'. Please specify a valid file path.")
        sys.exit(1)

    print(f"Processing '{input_file}' into 6 IBM relational tables in '{args.output_dir}'...")
    results = split_ibm_dataset(input_file, output_dir=args.output_dir)
    print("Decomposition completed successfully.")

if __name__ == "__main__":
    main()
