import React, { useState, useEffect } from 'react';
import { analyzeSingleImage, analyzeBatchImages, getHealthStatus } from './api';
import ImageUploader from './components/ImageUploader';
import QualityGauge from './components/QualityGauge';
import IssueList from './components/IssueList';
import MetricsDashboard from './components/MetricsDashboard';
import HeatmapViewer from './components/HeatmapViewer';
import AnalysisHistory from './components/AnalysisHistory';
import BatchResultsView from './components/BatchResultsView';
import { HiOutlineSparkles, HiOutlineClock, HiOutlineExclamationTriangle, HiOutlineAdjustmentsHorizontal, HiXMark } from 'react-icons/hi2';

export default function App() {
  const [activeTab, setActiveTab] = useState('analyze'); // 'analyze' | 'history'
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [singleResult, setSingleResult] = useState(null);
  const [batchResult, setBatchResult] = useState(null);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState(null);
  const [showExplainModal, setShowExplainModal] = useState(false);

  useEffect(() => {
    getHealthStatus()
      .then(setHealth)
      .catch(() => setHealth({ status: 'offline', ml_model_loaded: false }));
  }, []);

  const handleSingleUpload = async (file) => {
    setIsAnalyzing(true);
    setError(null);
    setBatchResult(null);
    try {
      const data = await analyzeSingleImage(file);
      setSingleResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleBatchUpload = async (files) => {
    setIsAnalyzing(true);
    setError(null);
    setSingleResult(null);
    try {
      const data = await analyzeBatchImages(files);
      setBatchResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="app-container">
      {/* App Header */}
      <header className="app-header" style={{ paddingBottom: '8px', marginBottom: '8px' }}>
        <h1 style={{ fontSize: '1.05rem', fontWeight: '800', letterSpacing: '-0.02em', color: '#111827' }}>
          QualiVision
        </h1>
      </header>

      {/* Main Navigation */}
      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === 'analyze' ? 'active' : ''}`}
          onClick={() => setActiveTab('analyze')}
        >
          <HiOutlineSparkles size={18} /> Quality Analysis Engine
        </button>
        <button
          className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <HiOutlineClock size={18} /> Past Records & History
        </button>
      </nav>

      {/* Main Content Area */}
      <div className="main-view-container">
        {activeTab === 'analyze' ? (
          <div className="split-dashboard">
            {/* Left Half: Upload Section (~50%) */}
            <div className="panel-left">
              <ImageUploader
                onUploadSingle={handleSingleUpload}
                onUploadBatch={handleBatchUpload}
                isAnalyzing={isAnalyzing}
              />
            </div>

            {/* Right Half: Report Section (~50%) */}
            <div className="panel-right">
              <div className="glass-card" style={{ height: '100%', display: 'flex', flexDirection: 'column', padding: '20px', gap: '16px', overflowY: 'auto' }}>
                <h3 style={{ fontSize: '1.05rem', fontWeight: '700', borderBottom: '1px solid var(--border-color)', paddingBottom: '10px' }}>
                  Analysis & Quality Report
                </h3>

                {error && (
                  <div style={{
                    borderColor: '#e5e7eb',
                    background: '#f9fafb',
                    color: '#111827',
                    padding: '12px',
                    borderRadius: '6px',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px'
                  }}>
                    <HiOutlineExclamationTriangle size={20} color="#111827" />
                    <div>
                      <h4 style={{ fontWeight: '700', fontSize: '0.88rem' }}>Error</h4>
                      <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{error}</p>
                    </div>
                  </div>
                )}

                {batchResult ? (
                  <BatchResultsView
                    batchData={batchResult}
                    onSelectSingle={(record) => {
                      setSingleResult(record);
                      setBatchResult(null);
                    }}
                  />
                ) : singleResult ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', flex: 1, justifyContent: 'space-between' }}>
                    {/* Compact Gauge and Key Issues */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '20px', background: '#f9fafb', padding: '16px', borderRadius: '8px', border: '1px solid #e5e7eb' }}>
                      <QualityGauge
                        score={singleResult.quality_score}
                        label={singleResult.quality_label}
                      />
                      <div style={{ flex: 1 }}>
                        <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: '2px' }}>Target Image</div>
                        <div style={{ fontSize: '0.95rem', fontWeight: '700', wordBreak: 'break-all', color: '#111827' }}>
                          {singleResult.original_filename}
                        </div>
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                          {singleResult.width} × {singleResult.height}px
                        </div>
                      </div>
                    </div>

                    {/* Detected Issues */}
                    <IssueList issues={singleResult.issues} />

                    {/* Explain Button */}
                    <div style={{ marginTop: 'auto', paddingTop: '10px' }}>
                      <button
                        className="btn-primary"
                        onClick={() => setShowExplainModal(true)}
                        style={{ width: '100%', justifyContent: 'center', padding: '10px' }}
                      >
                        <HiOutlineAdjustmentsHorizontal size={18} /> Explain & Detailed Feature Metrics
                      </button>
                    </div>
                  </div>
                ) : (
                  <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', textAlign: 'center', gap: '8px' }}>
                    <HiOutlineSparkles size={38} color="#9ca3af" />
                    <p style={{ fontSize: '0.9rem', fontWeight: '500' }}>No Image Uploaded Yet</p>
                    <p style={{ fontSize: '0.8rem' }}>Upload an image on the left panel to generate the defect report.</p>
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          <AnalysisHistory />
        )}
      </div>

      {/* Explainability / Full Report Modal Overlay */}
      {showExplainModal && singleResult && (
        <div style={{
          position: 'fixed',
          top: 0, left: 0, right: 0, bottom: 0,
          background: 'rgba(0, 0, 0, 0.4)',
          backdropFilter: 'blur(4px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 9999,
          padding: '20px'
        }}>
          <div className="glass-card" style={{ maxWidth: '950px', width: '100%', maxHeight: '90vh', overflowY: 'auto', background: '#ffffff', color: '#111827', boxShadow: '0 20px 25px -5px rgba(0,0,0,0.1)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', borderBottom: '1px solid #e5e7eb', paddingBottom: '12px' }}>
              <div>
                <h3 style={{ fontSize: '1.1rem', fontWeight: '700' }}>CV Explainability & Technical Report</h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{singleResult.original_filename}</p>
              </div>
              <button className="btn-secondary" onClick={() => setShowExplainModal(false)} style={{ padding: '6px 12px' }}>
                <HiXMark size={18} /> Close
              </button>
            </div>

            <div className="results-grid" style={{ marginBottom: '20px' }}>
              <HeatmapViewer
                imageUrl={singleResult.image_url}
                heatmapUrl={singleResult.heatmap_url}
                width={singleResult.width}
                height={singleResult.height}
              />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', justifyContent: 'center' }}>
                <QualityGauge score={singleResult.quality_score} label={singleResult.quality_label} />
                <IssueList issues={singleResult.issues} />
              </div>
            </div>

            <MetricsDashboard metrics={singleResult.metrics} />
          </div>
        </div>
      )}
    </div>
  );
}
