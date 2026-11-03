import os
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func, case
from app.db.database import get_db
from app.db import models

router = APIRouter(tags=["Exploratory Data Analysis (EDA)"])

def _get_fallback_df():
    candidates = [
        "data/raw/single_WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "backend/data/raw/single_WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "D:/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "D:/Employee_Attrition_Prediction/data/raw/single_WA_Fn-UseC_-HR-Employee-Attrition.csv"
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return pd.read_csv(p)
            except Exception:
                pass
    return None

@router.get("/eda/kpis")
def get_core_kpis(db: Session = Depends(get_db)):
    """
    Returns executive HR KPIs computed from the 35 IBM attributes:
    Total Headcount, Org Attrition Rate %, Average Annual Salary, Org Satisfaction Score.
    """
    try:
        total_headcount = int(db.query(func.count(models.Employee.EmployeeNumber)).scalar() or 0)
        
        # Average Salary from Compensation table (MonthlyIncome * 12)
        avg_monthly = float(db.query(func.avg(models.Compensation.MonthlyIncome)).scalar() or 5000.0)
        avg_salary = avg_monthly * 12.0
        
        # Attrition Rate from Employee table
        total_attrited = int(db.query(func.count(models.Employee.EmployeeNumber)).filter(
            func.lower(models.Employee.Attrition) == "yes"
        ).scalar() or 0)

        attrition_rate = (total_attrited / total_headcount * 100.0) if total_headcount > 0 else 16.1
        
        # Satisfaction Score from HRTicket table (1-4 scale converted to 0-100)
        avg_env_sat = float(db.query(func.avg(models.HRTicket.EnvironmentSatisfaction)).scalar() or 3.0)
        avg_job_sat = float(db.query(func.avg(models.HRTicket.JobSatisfaction)).scalar() or 3.0)
        avg_rel_sat = float(db.query(func.avg(models.HRTicket.RelationshipSatisfaction)).scalar() or 3.0)
        avg_sat_100 = ((avg_env_sat + avg_job_sat + avg_rel_sat) / 12.0) * 100.0

        return {
            "total_headcount": total_headcount,
            "org_attrition_rate": round(attrition_rate, 1),
            "average_salary": round(avg_salary, 2),
            "avg_satisfaction_score": round(avg_sat_100, 1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/eda/department-attrition")
def get_department_attrition(db: Session = Depends(get_db)):
    """
    Groups headcount and flight risk by Department for BarChart using IBM Attrition values.
    """
    try:
        results = db.query(
            models.Employee.Department,
            func.count(models.Employee.EmployeeNumber).label("total_employees"),
            func.sum(case((func.lower(models.Employee.Attrition) == "yes", 1), else_=0)).label("attrited_employees")
        ).group_by(models.Employee.Department).all()

        output = []
        for row in results:
            dept_name = str(row.Department) if row.Department else "Unknown"
            total = int(row.total_employees or 0)
            attrited = int(row.attrited_employees or 0)
            risk_pct = round((attrited / total * 100.0), 1) if total > 0 else 0.0
            output.append({
                "department": dept_name,
                "total_employees": total,
                "flight_risk_pct": risk_pct
            })
            
        return output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/eda/overtime-vs-satisfaction")
def get_overtime_vs_satisfaction(db: Session = Depends(get_db)):
    """
    Analyzes Overtime Rate vs Satisfaction Score by Department for ComposedChart.
    """
    try:
        results = db.query(
            models.Employee.Department,
            func.avg(case((func.lower(models.WorkloadAttendance.OverTime) == "yes", 12.5), else_=0.0)).label("avg_overtime"),
            func.avg(models.HRTicket.JobSatisfaction).label("avg_job_sat")
        ).join(
            models.WorkloadAttendance, models.Employee.EmployeeNumber == models.WorkloadAttendance.EmployeeNumber
        ).join(
            models.HRTicket, models.Employee.EmployeeNumber == models.HRTicket.EmployeeNumber
        ).group_by(models.Employee.Department).all()

        output = []
        for row in results:
            dept_name = str(row.Department) if row.Department else "Unknown"
            sat_score = round(float(row.avg_job_sat or 3.0) * 25.0, 1)
            output.append({
                "department": dept_name,
                "avg_overtime": round(float(row.avg_overtime or 0.0), 1),
                "avg_satisfaction": sat_score
            })

        if not output:
            df = _get_fallback_df()
            if df is not None and not df.empty and "Department" in df.columns:
                ot_col = df["OverTime"].astype(str).str.lower().apply(lambda x: 12.5 if x == "yes" else 0.0)
                df_temp = df.copy()
                df_temp["_ot_num"] = ot_col
                grouped = df_temp.groupby("Department").agg({
                    "_ot_num": "mean",
                    "JobSatisfaction": "mean"
                }).reset_index()
                for _, row in grouped.iterrows():
                    output.append({
                        "department": str(row["Department"]),
                        "avg_overtime": round(float(row["_ot_num"]), 1),
                        "avg_satisfaction": round(float(row["JobSatisfaction"]) * 25.0, 1)
                    })

        return output
    except Exception as e:
        df = _get_fallback_df()
        if df is not None and not df.empty and "Department" in df.columns:
            ot_col = df["OverTime"].astype(str).str.lower().apply(lambda x: 12.5 if x == "yes" else 0.0)
            df_temp = df.copy()
            df_temp["_ot_num"] = ot_col
            grouped = df_temp.groupby("Department").agg({
                "_ot_num": "mean",
                "JobSatisfaction": "mean"
            }).reset_index()
            output = []
            for _, row in grouped.iterrows():
                output.append({
                    "department": str(row["Department"]),
                    "avg_overtime": round(float(row["_ot_num"]), 1),
                    "avg_satisfaction": round(float(row["JobSatisfaction"]) * 25.0, 1)
                })
            return output
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/eda/compensation-trends")
def get_compensation_trends(db: Session = Depends(get_db)):
    """
    Returns average annual salary (MonthlyIncome * 12) grouped by Department.
    """
    try:
        results = db.query(
            models.Employee.Department,
            func.avg(models.Compensation.MonthlyIncome * 12.0).label("avg_salary")
        ).join(
            models.Compensation, models.Employee.EmployeeNumber == models.Compensation.EmployeeNumber
        ).group_by(models.Employee.Department).all()

        output = []
        for row in results:
            dept_name = str(row.Department) if row.Department else "Unknown"
            output.append({
                "department": dept_name,
                "avg_salary": round(float(row.avg_salary or 0.0), 2)
            })

        return output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/eda/hr-ticket-analysis")
def get_hr_ticket_analysis(db: Session = Depends(get_db)):
    """
    Groups Environment Satisfaction into Sentiment levels (High Dissatisfaction, Moderate, High Satisfaction).
    """
    severity_map = {1: "High Friction", 2: "Moderate Friction", 3: "Normal Culture", 4: "Positive Culture"}
    try:
        data = db.query(
            models.HRTicket.EnvironmentSatisfaction,
            func.avg(models.HRTicket.JobSatisfaction).label("avg_job_sat"),
            func.count(models.HRTicket.ticket_id).label("volume")
        ).group_by(models.HRTicket.EnvironmentSatisfaction).all()
        
        output = []
        for row in data:
            env_sat = int(row.EnvironmentSatisfaction or 3)
            label = severity_map.get(env_sat, f"Level {env_sat}")
            avg_csat = round(float(row.avg_job_sat or 3.0) * 1.25, 1)
            output.append({
                "severity": label,
                "avg_csat": avg_csat,
                "volume": int(row.volume or 0)
            })
            
        if not output:
            df = _get_fallback_df()
            if df is not None and not df.empty and "EnvironmentSatisfaction" in df.columns:
                grouped = df.groupby("EnvironmentSatisfaction").agg({
                    "JobSatisfaction": "mean",
                    "EmployeeNumber": "count"
                }).reset_index()
                for _, row in grouped.iterrows():
                    env_sat = int(row["EnvironmentSatisfaction"])
                    label = severity_map.get(env_sat, f"Level {env_sat}")
                    output.append({
                        "severity": label,
                        "avg_csat": round(float(row["JobSatisfaction"]) * 1.25, 1),
                        "volume": int(row["EmployeeNumber"])
                    })

        return output
    except Exception as e:
        df = _get_fallback_df()
        if df is not None and not df.empty and "EnvironmentSatisfaction" in df.columns:
            grouped = df.groupby("EnvironmentSatisfaction").agg({
                "JobSatisfaction": "mean",
                "EmployeeNumber": "count"
            }).reset_index()
            output = []
            for _, row in grouped.iterrows():
                env_sat = int(row["EnvironmentSatisfaction"])
                label = severity_map.get(env_sat, f"Level {env_sat}")
                output.append({
                    "severity": label,
                    "avg_csat": round(float(row["JobSatisfaction"]) * 1.25, 1),
                    "volume": int(row["EmployeeNumber"])
                })
            return output
        raise HTTPException(status_code=500, detail=str(e))
