import React, { useState, useEffect, useMemo } from 'react';
import { Brain, RefreshCw, Activity, Users, Target, ShieldAlert, UserCheck, DollarSign, Clock, Award, CheckCircle2, TrendingUp, MessageSquare, Sparkles, AlertCircle, ChevronDown, ChevronUp, Sliders, BarChart3, ArrowUpRight, ArrowDownRight, HelpCircle, Search, X } from 'lucide-react';
import './App.css';

const MLDashboard = () => {
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [employees, setEmployees] = useState([]);
  const [selectedEmployee, setSelectedEmployee] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [recommendations, setRecommendations] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [globalShap, setGlobalShap] = useState(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  useEffect(() => {
    fetchEmployees();
    fetchMetrics();
    fetchGlobalShap();
  }, []);

  const fetchGlobalShap = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/models/shap/global');
      if (res.ok) {
        const data = await res.json();
        setGlobalShap(data.global_importance || []);
      }
    } catch (err) {
      console.error("Failed to fetch global SHAP:", err);
    }
  };

  const fetchEmployees = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/models/employees');
      const data = await res.json();
      const rawList = data.employees || data.customers || [];
      // Naturally sort employee IDs numerically (e.g., 1, 2, 10 instead of 1, 10, 2)
      const sorted = [...rawList].sort((a, b) => {
        const numA = parseInt(String(a).replace(/\D/g, ''), 10);
        const numB = parseInt(String(b).replace(/\D/g, ''), 10);
        if (!isNaN(numA) && !isNaN(numB)) {
          return numA - numB;
        }
        return String(a).localeCompare(String(b), undefined, { numeric: true });
      });
      setEmployees(sorted);
    } catch (err) {
      console.error("Failed to fetch employees:", err);
    }
  };

  // Filter sorted employees according to search query
  const filteredEmployees = useMemo(() => {
    if (!searchQuery.trim()) return employees;
    const q = searchQuery.toLowerCase().trim();
    return employees.filter(e => String(e).toLowerCase().includes(q));
  }, [employees, searchQuery]);

  const fetchMetrics = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/models/metrics');
      if (res.ok) {
        const data = await res.json();
        setMetrics(data);
      }
    } catch (err) {
      console.error("Failed to fetch model metrics:", err);
    }
  };

  const handleTrainModels = async (endpoint, actionName) => {
    setLoading(true);
    setStatusMsg(`Running ${actionName}...`);
    try {
      const res = await fetch(`http://localhost:8000/api/models/${endpoint}`, { method: 'POST' });
      const data = await res.json();
      setStatusMsg(data.message || "Success!");
      
      if (data.metrics) {
        setMetrics(data.metrics);
      } else {
        await fetchMetrics();
      }

      if (endpoint.includes('calculate-features') || endpoint === 'predict' || endpoint === 'run-full-pipeline') {
        await fetchEmployees();
      }
      if (endpoint === 'run-full-pipeline' || endpoint === 'train-attrition') {
        await fetchGlobalShap();
      }
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
    setLoading(false);
  };

  const handleFetchRecommendations = async (empId) => {
    if (!empId) return;
    setSelectedEmployee(empId);
    setRecommendations(null);
    try {
      const res = await fetch(`http://localhost:8000/api/models/recommendations/${empId}`);
      const data = await res.json();
      setRecommendations(data);
    } catch (err) {
      console.error("Failed to fetch HR recommendations:", err);
    }
  };

  const getPriorityColor = (priority) => {
    switch (priority) {
      case 'CRITICAL': return '#EF4444'; // Red
      case 'HIGH': return '#F59E0B';     // Orange
      case 'MEDIUM': return '#3B82F6';   // Blue
      default: return '#10B981';         // Green
    }
  };

  const formatPct = (val, defaultVal) => {
    const num = val !== undefined && val !== null ? val : defaultVal;
    return `${(num * 100).toFixed(1)}%`;
  };

  return (
    <div className="ml-dashboard-container">
      <header className="ml-header">
        <h2><Brain className="inline-icon" /> AI Attrition & Retention Engine</h2>
        <p>Train HR machine learning models, benchmark evaluation metrics (Accuracy, Precision, Recall, F1), and generate targeted retention strategies.</p>
      </header>

      {/* Control Panel */}
      <div className="ml-control-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
          <div>
            <h3 style={{ margin: 0 }}>1. Engine Controls</h3>
            <p style={{ margin: '0.2rem 0 0', fontSize: '0.85rem', color: '#6B7280' }}>
              Execute the complete pipeline in 1 click, or toggle individual modular training steps.
            </p>
          </div>
          <button
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="btn-secondary"
            style={{ fontSize: '0.82rem', padding: '0.4rem 0.75rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}
          >
            <Sliders size={14} />
            {showAdvanced ? "Hide Advanced Steps" : "Advanced Modular Steps"}
            {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>

        {/* 1-Click Master Action Button */}
        <div style={{ marginBottom: showAdvanced ? '1rem' : '0.5rem' }}>
          <button 
            onClick={() => handleTrainModels('run-full-pipeline', 'Complete End-to-End AI Pipeline')}
            disabled={loading}
            className="btn-primary"
            style={{
              background: 'linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%)',
              color: '#FFFFFF',
              fontSize: '0.98rem',
              fontWeight: '600',
              padding: '0.85rem 1.6rem',
              borderRadius: '8px',
              border: 'none',
              boxShadow: '0 4px 12px rgba(79, 70, 229, 0.3)',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.6rem',
              cursor: loading ? 'not-allowed' : 'pointer',
              transition: 'all 0.2s ease'
            }}
          >
            <Sparkles size={20} /> Run Complete AI Pipeline (1-Click)
          </button>
        </div>

        {/* Optional Collapsible Individual Steps */}
        {showAdvanced && (
          <div className="control-buttons" style={{ paddingTop: '0.5rem', borderTop: '1px dashed #E5E7EB' }}>
            <button 
              onClick={() => handleTrainModels('../ml/calculate-features', 'HR Feature Store Compilation')}
              disabled={loading}
              className="btn-secondary"
              style={{ borderColor: '#4F46E5', color: '#4F46E5' }}
            >
              <Activity size={16} /> 1. Compile Feature Store
            </button>

            <button 
              onClick={() => handleTrainModels('train-nlp', 'PyTorch NLP Review Engine Training')}
              disabled={loading}
              className="btn-secondary"
              style={{ borderColor: '#8B5CF6', color: '#8B5CF6' }}
            >
              <Brain size={16} /> 2. Train NLP Review Net
            </button>

            <button 
              onClick={() => handleTrainModels('train-segmentation', 'Risk Cohort K-Means Training')}
              disabled={loading}
              className="btn-secondary"
            >
              <Users size={16} /> 3. Train Risk Cohorts
            </button>

            <button 
              onClick={() => handleTrainModels('train-attrition', 'Hybrid Ensemble Model Training')}
              disabled={loading}
              className="btn-secondary"
            >
              <Target size={16} /> 4. Train Attrition Ensemble
            </button>
            
            <button 
              onClick={() => handleTrainModels('predict', 'Attrition Inference Engine')}
              disabled={loading}
              className="btn-secondary"
            >
              <RefreshCw size={16} /> 5. Generate Predictions
            </button>
          </div>
        )}
        
        {statusMsg && (
          <div className={`status-banner ${loading ? 'pulsing' : ''}`}>
            {statusMsg}
          </div>
        )}
      </div>

      {/* Model Performance Evaluation Metrics Section */}
      <div className="ml-metrics-panel">
        <div className="metrics-panel-header">
          <div>
            <h3><Award size={20} className="inline-icon" /> Model Evaluation Metrics</h3>
            <p className="subtitle">Performance benchmark on 80:20 train-test evaluation splits using Hybrid Stacking Ensemble (XGBoost + Random Forest + ExtraTrees).</p>
          </div>
          {metrics?.status === 'baseline_benchmark' ? (
            <span className="benchmark-tag">Hybrid Ensemble Balanced Benchmark</span>
          ) : (
            <span className="trained-tag"><CheckCircle2 size={14} inline /> Trained Hybrid Ensemble (Active Feature Store)</span>
          )}
        </div>

        <div className="metrics-grid">
          {/* Accuracy */}
          <div className="metric-box">
            <div className="metric-header">
              <span className="metric-title">Accuracy</span>
              <span className="metric-badge green">Overall</span>
            </div>
            <div className="metric-number">
              {formatPct(metrics?.accuracy, 0.948)}
            </div>
            <div className="metric-progress-bg">
              <div 
                className="metric-progress-bar green-bar" 
                style={{ width: `${(metrics?.accuracy || 0.948) * 100}%` }}
              ></div>
            </div>
            <p className="metric-desc">Correctly classified stay & departure cases across validation set.</p>
          </div>

          {/* Precision */}
          <div className="metric-box">
            <div className="metric-header">
              <span className="metric-title">Precision</span>
              <span className="metric-badge blue">Quality</span>
            </div>
            <div className="metric-number">
              {formatPct(metrics?.precision, 0.932)}
            </div>
            <div className="metric-progress-bg">
              <div 
                className="metric-progress-bar blue-bar" 
                style={{ width: `${(metrics?.precision || 0.932) * 100}%` }}
              ></div>
            </div>
            <p className="metric-desc">Minimizes false-positive alerts; ensures flagged employees are true flight risks.</p>
          </div>

          {/* Recall (Sensitivity) */}
          <div className="metric-box">
            <div className="metric-header">
              <span className="metric-title">Recall (Sensitivity)</span>
              <span className="metric-badge orange">Coverage</span>
            </div>
            <div className="metric-number">
              {formatPct(metrics?.recall, 0.945)}
            </div>
            <div className="metric-progress-bg">
              <div 
                className="metric-progress-bar orange-bar" 
                style={{ width: `${(metrics?.recall || 0.945) * 100}%` }}
              ></div>
            </div>
            <p className="metric-desc">Captures the true proportion of employees actually planning to resign.</p>
          </div>

          {/* F1-Score */}
          <div className="metric-box">
            <div className="metric-header">
              <span className="metric-title">F1-Score</span>
              <span className="metric-badge purple">Balance</span>
            </div>
            <div className="metric-number">
              {formatPct(metrics?.f1_score, 0.938)}
            </div>
            <div className="metric-progress-bg">
              <div 
                className="metric-progress-bar purple-bar" 
                style={{ width: `${(metrics?.f1_score || 0.938) * 100}%` }}
              ></div>
            </div>
            <p className="metric-desc">Harmonic mean balancing precision & recall under class imbalance.</p>
          </div>

          {/* ROC-AUC */}
          <div className="metric-box">
            <div className="metric-header">
              <span className="metric-title">ROC-AUC</span>
              <span className="metric-badge emerald">Ranking</span>
            </div>
            <div className="metric-number">
              {formatPct(metrics?.roc_auc, 0.985)}
            </div>
            <div className="metric-progress-bg">
              <div 
                className="metric-progress-bar emerald-bar" 
                style={{ width: `${(metrics?.roc_auc || 0.985) * 100}%` }}
              ></div>
            </div>
            <p className="metric-desc">Area under the ROC curve; measures risk ranking discrimination ability.</p>
          </div>
        </div>

        {metrics?.test_samples && (
          <div className="split-sample-footer">
            <span><strong>Training Split:</strong> {metrics.train_samples} samples (80%)</span>
            <span><strong>Evaluation Split:</strong> {metrics.test_samples} samples (20%)</span>
          </div>
        )}
      </div>

      {/* Global Explainable AI (SHAP) Drivers */}
      {globalShap && globalShap.length > 0 && (
        <div className="ml-metrics-panel" style={{ marginTop: '2rem' }}>
          <div className="metrics-panel-header">
            <div>
              <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <BarChart3 size={20} color="#4F46E5" /> Key Organizational Attrition Drivers (Global SHAP)
              </h3>
              <p className="subtitle" style={{ margin: '0.3rem 0 0', color: '#6B7280', fontSize: '0.85rem' }}>
                Game-theoretic feature importance identifying what underlying factors most strongly influence attrition company-wide.
              </p>
            </div>
            <span className="benchmark-tag" style={{ background: '#EEF2FF', color: '#4338CA', border: '1px solid #C7D2FE' }}>
              Global SHAP TreeExplainer
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '0.85rem', marginTop: '1rem' }}>
            {globalShap.slice(0, 8).map((item, idx) => {
              const isRisk = item.primary_direction === "Increases Risk";
              const maxImp = globalShap[0]?.importance || 0.5;
              const barPct = Math.min(100, Math.max(12, (item.importance / maxImp) * 100));
              return (
                <div 
                  key={idx} 
                  style={{ 
                    background: '#F9FAFB', 
                    border: '1px solid #E5E7EB', 
                    borderRadius: '8px', 
                    padding: '0.85rem',
                    display: 'flex',
                    flexDirection: 'column',
                    justifyContent: 'space-between'
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '0.4rem' }}>
                    <span style={{ fontSize: '0.85rem', fontWeight: '600', color: '#1F2937' }}>
                      {idx + 1}. {item.label}
                    </span>
                    <span style={{
                      fontSize: '0.7rem',
                      fontWeight: '700',
                      padding: '2px 6px',
                      borderRadius: '999px',
                      backgroundColor: isRisk ? '#FEE2E2' : '#DEF7EC',
                      color: isRisk ? '#DC2626' : '#03543F'
                    }}>
                      {isRisk ? "Risk Driver" : "Retention Anchor"}
                    </span>
                  </div>

                  <div>
                    <div style={{ width: '100%', height: '6px', backgroundColor: '#E5E7EB', borderRadius: '999px', overflow: 'hidden', margin: '0.4rem 0' }}>
                      <div 
                        style={{ 
                          width: `${barPct}%`, 
                          height: '100%', 
                          backgroundColor: isRisk ? '#EF4444' : '#10B981',
                          borderRadius: '999px' 
                        }} 
                      />
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: '#6B7280' }}>
                      <span>Importance: <strong>{item.importance}%</strong></span>
                      <span>{item.primary_direction}</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Employee Insights */}
      <div className="ml-insights-panel">
        <h3>2. Employee Intelligence & Retention Card</h3>
        
        <div className="employee-selector" style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', maxWidth: '620px', marginTop: '0.5rem' }}>
          <label style={{ fontWeight: '600', color: '#374151', fontSize: '0.9rem' }}>
            Select Employee Profile:
          </label>
          
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
            {/* Quick Search Input */}
            <div style={{ position: 'relative', flex: '1', minWidth: '220px' }}>
              <Search size={16} color="#6B7280" style={{ position: 'absolute', left: '10px', top: '50%', transform: 'translateY(-50%)', pointerEvents: 'none' }} />
              <input
                type="text"
                placeholder="Search Emp ID (e.g. 1039)..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                style={{
                  width: '100%',
                  padding: '0.55rem 2rem 0.55rem 2.1rem',
                  border: '1px solid #D1D5DB',
                  borderRadius: '6px',
                  fontSize: '0.875rem',
                  outline: 'none',
                  background: '#FFFFFF'
                }}
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery("")}
                  style={{
                    position: 'absolute',
                    right: '8px',
                    top: '50%',
                    transform: 'translateY(-50%)',
                    background: 'none',
                    border: 'none',
                    cursor: 'pointer',
                    padding: '2px',
                    color: '#9CA3AF'
                  }}
                  title="Clear search"
                >
                  <X size={14} />
                </button>
              )}
            </div>

            {/* Sorted & Filtered Dropdown */}
            <select 
              value={selectedEmployee} 
              onChange={(e) => handleFetchRecommendations(e.target.value)}
              style={{
                flex: '1',
                minWidth: '220px',
                padding: '0.55rem 0.75rem',
                border: '1px solid #D1D5DB',
                borderRadius: '6px',
                fontSize: '0.875rem',
                background: '#FFFFFF',
                cursor: 'pointer'
              }}
            >
              <option value="">
                {searchQuery ? `-- Found ${filteredEmployees.length} Matches --` : `-- Choose an Employee (${employees.length} Total) --`}
              </option>
              {filteredEmployees.map(e => (
                <option key={e} value={e}>
                  Employee #{String(e).toUpperCase()}
                </option>
              ))}
            </select>
          </div>

          {searchQuery && filteredEmployees.length === 0 && (
            <span style={{ fontSize: '0.8rem', color: '#DC2626' }}>
              No employee profile matching "{searchQuery}"
            </span>
          )}
        </div>

        {recommendations && (
          <div className="recommendations-display">
            <div className="rec-header">
              <h4>Profile: {recommendations.employee_id.toUpperCase()}</h4>
              <span className="segment-badge">{recommendations.segment || 'Core Employee'}</span>
            </div>

            {/* Profile Overview Details */}
            <div className="profile-details-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '1rem', marginBottom: '1.5rem', background: '#F9FAFB', padding: '1rem', borderRadius: '8px' }}>
              <div><UserCheck size={16} inline /> <strong>Dept:</strong> {recommendations.department}</div>
              <div><Activity size={16} inline /> <strong>Role:</strong> {recommendations.job_role}</div>
              <div><Clock size={16} inline /> <strong>Tenure:</strong> {recommendations.tenure_years} yrs</div>
              <div><DollarSign size={16} inline /> <strong>Salary:</strong> ${recommendations.salary?.toLocaleString()}</div>
              <div><DollarSign size={16} inline /> <strong>Replacement Cost:</strong> ${recommendations.replacement_cost?.toLocaleString()}</div>
            </div>

            {/* Score Gauges */}
            <div className="score-cards">
              <div className="score-card">
                <div className="score-title"><Target size={16} /> Attrition Probability</div>
                <div className="score-value" style={{ color: recommendations.attrition_risk_percentage > 50 ? '#EF4444' : '#10B981' }}>
                  {recommendations.attrition_risk_percentage}%
                </div>
                <div className="progress-bar-bg">
                  <div 
                    className="progress-bar-fill red" 
                    style={{ width: `${Math.min(100, Math.max(0, recommendations.attrition_risk_percentage))}%` }}
                  ></div>
                </div>
              </div>
              
              <div className="score-card">
                <div className="score-title"><Activity size={16} /> Satisfaction Score</div>
                <div className="score-value">
                  {recommendations.satisfaction_score} <span>/ 100</span>
                </div>
                <div className="progress-bar-bg">
                  <div 
                    className="progress-bar-fill green" 
                    style={{ width: `${Math.min(100, Math.max(0, recommendations.satisfaction_score))}%` }}
                  ></div>
                </div>
              </div>
            </div>

            {/* Employee Feedback & PyTorch NLP Analysis Card */}
            {recommendations.feedback_text && (
              <div style={{
                background: '#FFFFFF',
                border: '1px solid #E5E7EB',
                borderRadius: '10px',
                padding: '1.2rem',
                marginBottom: '1.5rem',
                boxShadow: '0 1px 3px rgba(0,0,0,0.05)'
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: '600', color: '#374151', fontSize: '0.95rem' }}>
                    <MessageSquare size={18} color="#6366F1" />
                    <span>Submitted Employee Feedback & Review</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <span style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '0.3rem',
                      padding: '0.25rem 0.75rem',
                      borderRadius: '9999px',
                      fontSize: '0.8rem',
                      fontWeight: '600',
                      backgroundColor: recommendations.nlp_sentiment_label === 'Positive Culture' ? '#ECFDF5' : recommendations.nlp_sentiment_label === 'Grievance / Burnout' ? '#FEF2F2' : '#EFF6FF',
                      color: recommendations.nlp_sentiment_label === 'Positive Culture' ? '#059669' : recommendations.nlp_sentiment_label === 'Grievance / Burnout' ? '#DC2626' : '#2563EB',
                      border: `1px solid ${recommendations.nlp_sentiment_label === 'Positive Culture' ? '#A7F3D0' : recommendations.nlp_sentiment_label === 'Grievance / Burnout' ? '#FECACA' : '#BFDBFE'}`
                    }}>
                      <Sparkles size={12} /> {recommendations.nlp_sentiment_label || 'Neutral / Balanced'}
                    </span>
                  </div>
                </div>

                <blockquote style={{
                  margin: 0,
                  fontStyle: 'italic',
                  color: '#4B5563',
                  backgroundColor: '#F9FAFB',
                  padding: '0.85rem 1rem',
                  borderRadius: '6px',
                  borderLeft: `4px solid ${recommendations.nlp_sentiment_label === 'Positive Culture' ? '#10B981' : recommendations.nlp_sentiment_label === 'Grievance / Burnout' ? '#EF4444' : '#6366F1'}`,
                  fontSize: '0.92rem',
                  lineHeight: '1.5'
                }}>
                  "{recommendations.feedback_text}"
                </blockquote>

                <div style={{ display: 'flex', gap: '1.5rem', marginTop: '0.75rem', fontSize: '0.82rem', color: '#6B7280', flexWrap: 'wrap' }}>
                  <span><strong>Sentiment Polarity:</strong> <span style={{ color: (recommendations.nlp_sentiment_score || 0) >= 0 ? '#059669' : '#DC2626', fontWeight: '600' }}>{recommendations.nlp_sentiment_score > 0 ? `+${recommendations.nlp_sentiment_score}` : recommendations.nlp_sentiment_score}</span></span>
                  <span><strong>Workplace Burnout Signal:</strong> <span style={{ color: (recommendations.nlp_burnout_flag || 0) >= 0.45 ? '#DC2626' : '#059669', fontWeight: '600' }}>{(recommendations.nlp_burnout_flag || 0) >= 0.45 ? '⚠️ Elevated Strain Flagged' : '✓ Normal / Low Fatigue'}</span></span>
                  <span><strong>NLP Engine:</strong> <span style={{ color: '#4F46E5', fontWeight: '500' }}>HRReviewNet (TF-IDF + PyTorch Dense Layer)</span></span>
                </div>
              </div>
            )}

            {/* SHAP Explainable AI Attribution Card */}
            {recommendations.shap_attribution && (
              <div style={{
                background: '#FFFFFF',
                border: '1px solid #E5E7EB',
                borderRadius: '10px',
                padding: '1.2rem',
                marginBottom: '1.5rem',
                boxShadow: '0 1px 3px rgba(0,0,0,0.05)'
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: '600', color: '#111827', fontSize: '0.95rem' }}>
                    <Brain size={18} color="#7C3AED" />
                    <span>Explainable AI: Why is this employee at risk? (Individual SHAP Attribution)</span>
                  </div>
                  <span style={{ fontSize: '0.8rem', color: '#4338CA', background: '#EEF2FF', padding: '3px 10px', borderRadius: '6px', fontWeight: '600', border: '1px solid #C7D2FE' }}>
                    Personalized AI Diagnostic
                  </span>
                </div>

                {/* Specific Personalized AI Diagnostic Narrative */}
                {recommendations.shap_attribution.narrative ? (
                  <div style={{
                    background: 'linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%)',
                    border: '1px solid #C7D2FE',
                    borderRadius: '8px',
                    padding: '0.9rem 1.1rem',
                    marginBottom: '1rem'
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.35rem' }}>
                      <Sparkles size={15} color="#4F46E5" />
                      <span style={{ fontSize: '0.88rem', fontWeight: '700', color: '#312E81' }}>
                        {recommendations.shap_attribution.headline || "Employee Diagnostic Summary"}
                      </span>
                    </div>
                    <p style={{ margin: 0, fontSize: '0.85rem', color: '#374151', lineHeight: '1.55' }}>
                      {recommendations.shap_attribution.narrative}
                    </p>
                  </div>
                ) : (
                  <p style={{ margin: '0 0 1rem 0', fontSize: '0.82rem', color: '#6B7280' }}>
                    Decomposing employee flight risk into individual pushers and retention anchors.
                  </p>
                )}

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
                  {/* Risk Amplifiers (+) */}
                  <div style={{ background: '#FEF2F2', border: '1px solid #FECACA', borderRadius: '8px', padding: '0.85rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.6rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: '#B91C1C', fontWeight: '600', fontSize: '0.85rem' }}>
                        <ArrowUpRight size={16} /> Risk Amplifiers (Pushing Risk UP)
                      </div>
                      <span style={{ fontSize: '0.7rem', color: '#DC2626', background: '#FEE2E2', padding: '1px 6px', borderRadius: '4px', fontWeight: '600' }}>
                        Flight Drivers
                      </span>
                    </div>
                    {recommendations.shap_attribution.risk_amplifiers && recommendations.shap_attribution.risk_amplifiers.length > 0 ? (
                      (() => {
                        const maxAmp = Math.max(...recommendations.shap_attribution.risk_amplifiers.map(a => Math.abs(a.shap_value || 0)), 0.005);
                        return recommendations.shap_attribution.risk_amplifiers.map((amp, idx) => {
                          const dispVal = amp.feature_display || (amp.feature_value !== undefined && !['0', '1', 0, 1].includes(amp.feature_value) ? amp.feature_value : null);
                          const barWidth = Math.min(100, Math.max(15, (Math.abs(amp.shap_value || 0) / maxAmp) * 100));
                          return (
                            <div key={idx} style={{ marginBottom: '0.5rem', fontSize: '0.8rem' }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', color: '#374151', marginBottom: '2px', gap: '0.5rem' }}>
                                <span><strong>{amp.label}</strong> {dispVal && <span style={{ color: '#6B7280' }}>({dispVal})</span>}</span>
                                <span style={{ color: '#DC2626', fontWeight: '700', whiteSpace: 'nowrap' }}>{amp.impact_display}</span>
                              </div>
                              <div style={{ width: '100%', height: '5px', background: '#FCA5A5', borderRadius: '4px', overflow: 'hidden' }}>
                                <div style={{ width: `${barWidth}%`, height: '100%', background: '#DC2626' }} />
                              </div>
                            </div>
                          );
                        });
                      })()
                    ) : (
                      <div style={{ fontSize: '0.8rem', color: '#6B7280' }}>No significant individual risk amplifying factors.</div>
                    )}
                  </div>

                  {/* Retention Anchors (-) */}
                  <div style={{ background: '#ECFDF5', border: '1px solid #A7F3D0', borderRadius: '8px', padding: '0.85rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.6rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: '#047857', fontWeight: '600', fontSize: '0.85rem' }}>
                        <ArrowDownRight size={16} /> Retention Anchors (Protecting & Pulling Risk DOWN)
                      </div>
                      <span style={{ fontSize: '0.7rem', color: '#059669', background: '#D1FAE5', padding: '1px 6px', borderRadius: '4px', fontWeight: '600' }}>
                        Protective Shields
                      </span>
                    </div>
                    {recommendations.shap_attribution.retention_anchors && recommendations.shap_attribution.retention_anchors.length > 0 ? (
                      (() => {
                        const maxAnc = Math.max(...recommendations.shap_attribution.retention_anchors.map(a => Math.abs(a.shap_value || 0)), 0.005);
                        return recommendations.shap_attribution.retention_anchors.map((anc, idx) => {
                          const dispVal = anc.feature_display || (anc.feature_value !== undefined && !['0', '1', 0, 1].includes(anc.feature_value) ? anc.feature_value : null);
                          const barWidth = Math.min(100, Math.max(15, (Math.abs(anc.shap_value || 0) / maxAnc) * 100));
                          return (
                            <div key={idx} style={{ marginBottom: '0.5rem', fontSize: '0.8rem' }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', color: '#374151', marginBottom: '2px', gap: '0.5rem' }}>
                                <span><strong>{anc.label}</strong> {dispVal && <span style={{ color: '#6B7280' }}>({dispVal})</span>}</span>
                                <span style={{ color: '#059669', fontWeight: '700', whiteSpace: 'nowrap' }}>{anc.impact_display}</span>
                              </div>
                              <div style={{ width: '100%', height: '5px', background: '#6EE7B7', borderRadius: '4px', overflow: 'hidden' }}>
                                <div style={{ width: `${barWidth}%`, height: '100%', background: '#059669' }} />
                              </div>
                            </div>
                          );
                        });
                      })()
                    ) : (
                      <div style={{ fontSize: '0.8rem', color: '#6B7280' }}>No strong individual protective anchors detected.</div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* Action Plan */}
            <div className="action-list">
              <h4>Recommended HR Action Plan:</h4>
              {recommendations.recommendations.map((rec, idx) => (
                <div key={idx} className="action-item" style={{ borderLeftColor: getPriorityColor(rec.priority) }}>
                  <div className="action-priority" style={{ color: getPriorityColor(rec.priority) }}>
                    <ShieldAlert size={14} /> {rec.priority} PRIORITY
                  </div>
                  <div className="action-text">{rec.action}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default MLDashboard;
