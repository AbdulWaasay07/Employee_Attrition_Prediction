from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Index, Text
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.db.database import Base

class Employee(Base):
    """
    Table 1: employees
    IBM Attributes: EmployeeNumber, Age, Gender, MaritalStatus, Department, JobRole, Over18, EmployeeCount, Attrition
    """
    __tablename__ = "employees"

    EmployeeNumber = Column(String(50), primary_key=True, index=True)
    Age = Column(Integer, nullable=True)
    Gender = Column(String(20), nullable=True)
    MaritalStatus = Column(String(50), nullable=True)
    Department = Column(String(100), nullable=True)
    JobRole = Column(String(100), nullable=True)
    Over18 = Column(String(10), nullable=True, default="Y")
    EmployeeCount = Column(Integer, nullable=True, default=1)
    Attrition = Column(String(20), nullable=True, default="No")

    # Backward compatibility aliases
    @property
    def employee_id(self):
        return self.EmployeeNumber

    @property
    def department(self):
        return self.Department

    @property
    def job_role(self):
        return self.JobRole

    # Relationships
    compensation = relationship("Compensation", back_populates="employee", cascade="all, delete-orphan")
    performance_reviews = relationship("PerformanceReview", back_populates="employee", cascade="all, delete-orphan")
    workload = relationship("WorkloadAttendance", back_populates="employee", cascade="all, delete-orphan")
    hr_tickets = relationship("HRTicket", back_populates="employee", cascade="all, delete-orphan")
    training = relationship("TrainingEngagement", back_populates="employee", cascade="all, delete-orphan")
    features = relationship("EmployeeFeature", back_populates="employee", uselist=False, cascade="all, delete-orphan")

class Compensation(Base):
    """
    Table 2: compensation
    IBM Attributes: MonthlyIncome, DailyRate, HourlyRate, MonthlyRate, PercentSalaryHike, StockOptionLevel
    """
    __tablename__ = "compensation"

    comp_id = Column(String(50), primary_key=True, index=True)
    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), nullable=False, index=True)
    MonthlyIncome = Column(Float, nullable=False, default=0.0)
    DailyRate = Column(Float, nullable=True, default=0.0)
    HourlyRate = Column(Float, nullable=True, default=0.0)
    MonthlyRate = Column(Float, nullable=True, default=0.0)
    PercentSalaryHike = Column(Float, nullable=True, default=0.0)
    StockOptionLevel = Column(Integer, nullable=True, default=0)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    @property
    def salary(self):
        return self.MonthlyIncome * 12.0

    # Relationships
    employee = relationship("Employee", back_populates="compensation")

class WorkloadAttendance(Base):
    """
    Table 3: workload_attendance
    IBM Attributes: BusinessTravel, DistanceFromHome, StandardHours, OverTime, WorkLifeBalance
    """
    __tablename__ = "workload_attendance"

    workload_id = Column(String(50), primary_key=True, index=True)
    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), nullable=False, index=True)
    BusinessTravel = Column(String(50), nullable=True)
    DistanceFromHome = Column(Integer, nullable=True, default=0)
    StandardHours = Column(Integer, nullable=True, default=80)
    OverTime = Column(String(10), nullable=True, default="No")
    WorkLifeBalance = Column(Integer, nullable=True, default=3)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    # Relationships
    employee = relationship("Employee", back_populates="workload")

class PerformanceReview(Base):
    """
    Table 4: performance_reviews
    IBM Attributes: JobLevel, JobInvolvement, PerformanceRating, TotalWorkingYears, 
                    YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, 
                    YearsWithCurrManager, NumCompaniesWorked
    """
    __tablename__ = "performance_reviews"

    review_id = Column(String(50), primary_key=True, index=True)
    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), nullable=False, index=True)
    JobLevel = Column(Integer, nullable=True, default=1)
    JobInvolvement = Column(Integer, nullable=True, default=3)
    PerformanceRating = Column(Integer, nullable=True, default=3)
    TotalWorkingYears = Column(Integer, nullable=True, default=1)
    YearsAtCompany = Column(Integer, nullable=True, default=1)
    YearsInCurrentRole = Column(Integer, nullable=True, default=0)
    YearsSinceLastPromotion = Column(Integer, nullable=True, default=0)
    YearsWithCurrManager = Column(Integer, nullable=True, default=0)
    NumCompaniesWorked = Column(Integer, nullable=True, default=1)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    @property
    def rating(self):
        return self.PerformanceRating

    # Relationships
    employee = relationship("Employee", back_populates="performance_reviews")

class HRTicket(Base):
    """
    Table 5: hr_tickets
    IBM Attributes: EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, EmployeeFeedback
    """
    __tablename__ = "hr_tickets"

    ticket_id = Column(String(50), primary_key=True, index=True)
    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), nullable=False, index=True)
    EnvironmentSatisfaction = Column(Integer, nullable=True, default=3)
    JobSatisfaction = Column(Integer, nullable=True, default=3)
    RelationshipSatisfaction = Column(Integer, nullable=True, default=3)
    EmployeeFeedback = Column(Text, nullable=True)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    @property
    def satisfaction_score(self):
        return self.JobSatisfaction

    # Relationships
    employee = relationship("Employee", back_populates="hr_tickets")

class TrainingEngagement(Base):
    """
    Table 6: training_engagement
    IBM Attributes: TrainingTimesLastYear, Education, EducationField
    """
    __tablename__ = "training_engagement"

    event_id = Column(String(50), primary_key=True, index=True)
    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), nullable=False, index=True)
    TrainingTimesLastYear = Column(Integer, nullable=True, default=0)
    Education = Column(Integer, nullable=True, default=3)
    EducationField = Column(String(100), nullable=True)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    # Relationships
    employee = relationship("Employee", back_populates="training")

class EmployeeFeature(Base):
    """
    Integrated Feature Store Table for Machine Learning & Retention Engine
    Contains all 35 IBM features plus derived domain composite metrics and predictions.
    """
    __tablename__ = "employee_features"

    EmployeeNumber = Column(String(50), ForeignKey("employees.EmployeeNumber", ondelete="CASCADE"), primary_key=True, index=True)
    
    # 1. Core IBM Features
    Age = Column(Integer, nullable=True)
    Gender = Column(String(20), nullable=True)
    MaritalStatus = Column(String(50), nullable=True)
    Department = Column(String(100), nullable=True)
    JobRole = Column(String(100), nullable=True)
    MonthlyIncome = Column(Float, nullable=True)
    DailyRate = Column(Float, nullable=True)
    HourlyRate = Column(Float, nullable=True)
    MonthlyRate = Column(Float, nullable=True)
    PercentSalaryHike = Column(Float, nullable=True)
    StockOptionLevel = Column(Integer, nullable=True)
    BusinessTravel = Column(String(50), nullable=True)
    DistanceFromHome = Column(Integer, nullable=True)
    StandardHours = Column(Integer, nullable=True)
    OverTime = Column(String(10), nullable=True)
    WorkLifeBalance = Column(Integer, nullable=True)
    JobLevel = Column(Integer, nullable=True)
    JobInvolvement = Column(Integer, nullable=True)
    PerformanceRating = Column(Integer, nullable=True)
    TotalWorkingYears = Column(Integer, nullable=True)
    YearsAtCompany = Column(Integer, nullable=True)
    YearsInCurrentRole = Column(Integer, nullable=True)
    YearsSinceLastPromotion = Column(Integer, nullable=True)
    YearsWithCurrManager = Column(Integer, nullable=True)
    NumCompaniesWorked = Column(Integer, nullable=True)
    EnvironmentSatisfaction = Column(Integer, nullable=True)
    JobSatisfaction = Column(Integer, nullable=True)
    RelationshipSatisfaction = Column(Integer, nullable=True)
    TrainingTimesLastYear = Column(Integer, nullable=True)
    Education = Column(Integer, nullable=True)
    EducationField = Column(String(100), nullable=True)
    Attrition = Column(String(20), nullable=True)
    is_attrition = Column(Integer, nullable=True, default=0)

    # 2. Derived HR Domain Metrics
    workload_stress_index = Column(Float, nullable=True)
    promotion_velocity = Column(Float, nullable=True)
    employee_satisfaction_score = Column(Float, nullable=True)
    estimated_replacement_cost = Column(Float, nullable=True)
    
    # 3. NLP Neural Sentiment Features
    EmployeeFeedback = Column(Text, nullable=True)
    nlp_sentiment_score = Column(Float, nullable=True)
    nlp_burnout_flag = Column(Float, nullable=True)
    nlp_sentiment_label = Column(String(50), nullable=True)

    # 4. Model Outputs & Cohorts
    attrition_risk_score = Column(Float, nullable=True) # 0.0 - 1.0 probability
    employee_segment = Column(String(50), nullable=True)

    # Backward compatibility alias
    @property
    def employee_id(self):
        return self.EmployeeNumber

    @property
    def total_compensation(self):
        return (self.MonthlyIncome or 0.0) * 12.0

    @property
    def tenure_years(self):
        return float(self.YearsAtCompany or 0.0)

    @property
    def latest_performance_rating(self):
        return float(self.PerformanceRating or 3.0)

    @property
    def avg_overtime_hours(self):
        return 12.5 if str(self.OverTime).strip().lower() in ['yes', '1', 'true'] else 0.0

    # Relationships
    employee = relationship("Employee", back_populates="features")

class JobStatus(Base):
    __tablename__ = "job_status"
    
    job_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    dataset_type = Column(String(50))
    filename = Column(String(255))
    status = Column(String(50))
    total_rows_processed = Column(Integer, default=0)
    rows_inserted = Column(Integer, default=0)
    rows_rejected = Column(Integer, default=0)
    dataset_health_score = Column(Float, default=0.0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=func.now())
    completed_at = Column(DateTime, nullable=True)
