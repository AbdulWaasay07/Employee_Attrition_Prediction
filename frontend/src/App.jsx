import { useState } from 'react';
import Dashboard from './Dashboard';
import MLDashboard from './MLDashboard';
import './App.css';

const schemas = {
  employees: ["EmployeeNumber", "Age", "Gender", "MaritalStatus", "Department", "JobRole", "Over18", "EmployeeCount", "Attrition"],
  compensation: ["comp_id", "EmployeeNumber", "MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel"],
  workload: ["workload_id", "EmployeeNumber", "BusinessTravel", "DistanceFromHome", "StandardHours", "OverTime", "WorkLifeBalance"],
  performance: ["review_id", "EmployeeNumber", "JobLevel", "JobInvolvement", "PerformanceRating", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "NumCompaniesWorked"],
  hr_tickets: ["ticket_id", "EmployeeNumber", "EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction"],
  training: ["event_id", "EmployeeNumber", "TrainingTimesLastYear", "Education", "EducationField"]
};

const IBM_SAMPLE_COLUMNS = [
  "Age", "Attrition", "BusinessTravel", "DailyRate", "Department", "DistanceFromHome",
  "Education", "EducationField", "EmployeeCount", "EmployeeNumber", "EnvironmentSatisfaction",
  "Gender", "HourlyRate", "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
  "MaritalStatus", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "Over18", "OverTime",
  "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StandardHours",
  "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
  "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"
];

function App() {
  const [activeTab, setActiveTab] = useState('upload'); // 'upload', 'dashboard', or 'ml'
  
  // Data Importer Modes: 'single' (e.g. IBM 35-col) or 'multi' (6 different tables)
  const [importMode, setImportMode] = useState('single');
  
  // Multi-table mode states
  const [datasetType, setDatasetType] = useState('employees');
  const [file, setFile] = useState(null);
  const [csvHeaders, setCsvHeaders] = useState([]);
  const [mapping, setMapping] = useState({});
  const [uploadStatus, setUploadStatus] = useState(null);
  const [tableBreakdown, setTableBreakdown] = useState(null);

  // Handle File Selection & Parse Headers
  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    setFile(selectedFile);
    setUploadStatus(null);
    setTableBreakdown(null);
    setMapping({});

    if (selectedFile) {
      const reader = new FileReader();
      reader.onload = (event) => {
        const text = event.target.result;
        const firstLine = text.split('\n')[0];
        const headers = firstLine.split(',').map(h => h.trim().replace(/['"]/g, ''));
        setCsvHeaders(headers);
        
        // Auto-map exact matches for multi-dataset mode
        const initialMapping = {};
        const lowerHeaders = headers.map(h => h.toLowerCase());
        const requiredCols = schemas[datasetType] || [];
        requiredCols.forEach(reqCol => {
          const matchedHeader = headers.find(h => h.toLowerCase() === reqCol.toLowerCase());
          if (matchedHeader) {
            initialMapping[matchedHeader] = reqCol;
          }
        });
        setMapping(initialMapping);
      };
      reader.readAsText(selectedFile.slice(0, 10000));
    } else {
      setCsvHeaders([]);
    }
  };

  const handleDatasetTypeChange = (e) => {
    setDatasetType(e.target.value);
    setMapping({});
    setUploadStatus(null);
  };

  const handleMappingChange = (requiredCol, csvCol) => {
    setMapping(prev => {
      const newMapping = { ...prev };
      
      if (!csvCol) {
        Object.keys(newMapping).forEach(key => {
          if (newMapping[key] === requiredCol) delete newMapping[key];
        });
        return newMapping;
      }
      
      newMapping[csvCol] = requiredCol;
      return newMapping;
    });
  };

  // Upload Handler for Multi-Table Mode
  const handleMultiUpload = async () => {
    if (!file) return;

    setUploadStatus("Uploading & cleaning...");

    const formData = new FormData();
    formData.append("file", file);
    formData.append("column_mapping", JSON.stringify(mapping));

    try {
      const response = await fetch(`http://localhost:8000/api/upload/${datasetType}`, {
        method: "POST",
        body: formData,
      });
      
      const data = await response.json();
      
      if (response.ok) {
        if (data.rows_inserted === 0 && data.errors && data.errors.length > 0) {
          setUploadStatus(`Failed. 0 rows inserted. Issue: ${data.errors[0].issue}`);
        } else {
          setUploadStatus(`Success! Inserted ${data.rows_inserted} rows into '${datasetType}'. Health Score: ${data.dataset_health_score}`);
        }
      } else {
        setUploadStatus(`Error: ${JSON.stringify(data.detail)}`);
      }
    } catch (error) {
      setUploadStatus(`Error connecting to server: ${error.message}`);
    }
  };

  // Upload Handler for Single Dataset Mode (e.g. IBM HR Dataset)
  const handleSingleUpload = async () => {
    if (!file) return;

    setUploadStatus("Decomposing dataset into 6 relational schemas and ingesting...");
    setTableBreakdown(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://localhost:8000/api/upload/single-dataset", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (response.ok) {
        setUploadStatus(`Success! ${data.message}`);
        setTableBreakdown(data.table_breakdown || null);
      } else {
        setUploadStatus(`Error: ${data.detail || "Upload failed."}`);
      }
    } catch (error) {
      setUploadStatus(`Error connecting to server: ${error.message}`);
    }
  };

  const requiredColumns = schemas[datasetType] || [];
  const matchedIbmCount = csvHeaders.filter(h => 
    IBM_SAMPLE_COLUMNS.map(c => c.toLowerCase()).includes(h.toLowerCase())
  ).length;

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-logo">
          <h2>AttritionX</h2>
        </div>
        <nav className="sidebar-nav">
          <button 
            className={`nav-btn ${activeTab === 'upload' ? 'active' : ''}`}
            onClick={() => setActiveTab('upload')}
          >
            Data Importer
          </button>
          <button 
            className={`nav-btn ${activeTab === 'dashboard' ? 'active' : ''}`}
            onClick={() => setActiveTab('dashboard')}
          >
            HR EDA Dashboard
          </button>
          <button 
            className={`nav-btn ${activeTab === 'ml' ? 'active' : ''}`}
            onClick={() => setActiveTab('ml')}
          >
            AI Attrition Engine
          </button>
        </nav>
      </aside>

      <main className="main-content">
        {activeTab === 'dashboard' ? (
          <Dashboard />
        ) : activeTab === 'ml' ? (
          <MLDashboard />
        ) : (
          <div className="container">
            <header className="header">
              <h1>HR Data Importer</h1>
              <p>Choose between importing a single comprehensive dataset (IBM HR) or uploading 6 separate relational tables</p>
            </header>

            {/* Importer Mode Selection Toggle */}
            <div className="mode-toggle-card">
              <label className="mode-section-label">Select Ingestion Architecture:</label>
              <div className="mode-toggle-group">
                <button
                  type="button"
                  className={`mode-btn ${importMode === 'single' ? 'active' : ''}`}
                  onClick={() => { setImportMode('single'); setFile(null); setUploadStatus(null); setTableBreakdown(null); }}
                >
                  <span className="mode-badge">Option 1</span>
                  <strong>Single Full Dataset</strong>
                  <span className="mode-sub">e.g. IBM HR Analytics (35 Columns) - Auto-splits to 6 tables</span>
                </button>

                <button
                  type="button"
                  className={`mode-btn ${importMode === 'multi' ? 'active' : ''}`}
                  onClick={() => { setImportMode('multi'); setFile(null); setUploadStatus(null); setTableBreakdown(null); }}
                >
                  <span className="mode-badge">Option 2</span>
                  <strong>6 Relational Datasets</strong>
                  <span className="mode-sub">Upload separate CSVs (Employees, Payroll, Reviews, etc.)</span>
                </button>
              </div>
            </div>

            {/* ========================================================= */}
            {/* OPTION 1: SINGLE FULL DATASET (IBM HR 35-COLUMNS)         */}
            {/* ========================================================= */}
            {importMode === 'single' && (
              <div className="upload-card">
                <div className="single-mode-header">
                  <h3>Single Comprehensive Dataset Ingestion</h3>
                  <p>Upload a unified workforce CSV file (such as the 35-column IBM HR Dataset). The platform will automatically execute Relational Decomposition, splitting the 35 attributes into all 6 operational database tables.</p>
                </div>

                <div className="form-group">
                  <label>1. Select Single HR Dataset CSV</label>
                  <input type="file" accept=".csv" onChange={handleFileChange} />
                </div>

                {csvHeaders.length > 0 && (
                  <div className="dataset-preview-panel">
                    <div className="preview-stat-row">
                      <span><strong>Total CSV Columns Detected:</strong> {csvHeaders.length}</span>
                      <span className="ibm-match-tag">
                        {matchedIbmCount >= 20 ? `✓ Recognized as IBM HR Dataset (${matchedIbmCount}/35 columns)` : `${matchedIbmCount} IBM columns detected`}
                      </span>
                    </div>

                    <div className="tags-container">
                      {csvHeaders.slice(0, 15).map(h => (
                        <span key={h} className="col-pill">{h}</span>
                      ))}
                      {csvHeaders.length > 15 && <span className="col-pill-more">+{csvHeaders.length - 15} more columns</span>}
                    </div>

                    <div className="auto-split-notice">
                      <h4>Auto-Decomposition Pipeline Target Tables:</h4>
                      <div className="tables-pill-grid">
                        <span>1. Employees Hub</span>
                        <span>2. Compensation</span>
                        <span>3. Workload & Overtime</span>
                        <span>4. Performance Reviews</span>
                        <span>5. HR Complaints & CSAT</span>
                        <span>6. Training Engagement</span>
                      </div>
                    </div>

                    <button 
                      className="upload-button primary-action" 
                      onClick={handleSingleUpload}
                      disabled={uploadStatus && uploadStatus.includes("Decomposing")}
                    >
                      {uploadStatus && uploadStatus.includes("Decomposing") ? "Processing Auto-Decomposition..." : "Decompose & Run Full Pipeline"}
                    </button>
                  </div>
                )}

                {uploadStatus && (
                  <div className={`status-message ${uploadStatus.includes("Error") || uploadStatus.includes("Failed") ? "error" : "success"}`}>
                    {uploadStatus}
                  </div>
                )}

                {tableBreakdown && (
                  <div className="breakdown-card">
                    <h4>Ingested Table Breakdown:</h4>
                    <div className="breakdown-grid">
                      {Object.entries(tableBreakdown).map(([table, count]) => (
                        <div key={table} className="breakdown-item">
                          <span className="breakdown-name">{table.toUpperCase()}</span>
                          <span className="breakdown-count">{count} rows</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ========================================================= */}
            {/* OPTION 2: 6 INDIVIDUAL RELATIONAL DATASETS (EXISTING)     */}
            {/* ========================================================= */}
            {importMode === 'multi' && (
              <div className="upload-card">
                <div className="single-mode-header">
                  <h3>Modular Multi-Table Ingestion</h3>
                  <p>Upload individual operational CSV files one by one with customizable column mapping.</p>
                </div>

                <div className="form-group">
                  <label>1. Select HR Dataset Type</label>
                  <select value={datasetType} onChange={handleDatasetTypeChange}>
                    {Object.keys(schemas).map(type => (
                      <option key={type} value={type}>{type.toUpperCase()}</option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label>2. Upload HR CSV File for {datasetType.toUpperCase()}</label>
                  <input type="file" accept=".csv" onChange={handleFileChange} />
                </div>

                {csvHeaders.length > 0 && (
                  <div className="mapping-section">
                    <h3>3. Map Your Columns</h3>
                    <p className="subtitle">Match required database schema attributes to your CSV headers.</p>
                    
                    <div className="mapper-grid">
                      <div className="mapper-header">Required DB Column</div>
                      <div className="mapper-header">Your CSV Column</div>
                      
                      {requiredColumns.map(reqCol => {
                        const mappedCsvHeader = Object.keys(mapping).find(key => mapping[key] === reqCol) || "";
                        
                        return (
                          <div key={reqCol} className="mapper-row">
                            <div className="req-col-name">{reqCol} <span className="asterisk">*</span></div>
                            <select 
                              value={mappedCsvHeader}
                              onChange={(e) => handleMappingChange(reqCol, e.target.value)}
                            >
                              <option value="">-- Ignore / Use Default --</option>
                              {csvHeaders.map(header => (
                                <option key={header} value={header}>{header}</option>
                              ))}
                            </select>
                          </div>
                        );
                      })}
                    </div>

                    <button 
                      className="upload-button" 
                      onClick={handleMultiUpload}
                      disabled={uploadStatus === "Uploading & cleaning..."}
                    >
                      {uploadStatus === "Uploading & cleaning..." ? "Processing..." : `Run Upload & Cleaning for ${datasetType.toUpperCase()}`}
                    </button>
                    
                    {uploadStatus && (
                      <div className={`status-message ${uploadStatus.includes("Error") || uploadStatus.includes("Failed") ? "error" : "success"}`}>
                        {uploadStatus}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

          </div>
        )}
      </main>
    </div>
  );
}

export default App;
