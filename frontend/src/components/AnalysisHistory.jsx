import React, { useState, useEffect } from 'react';
import { getAnalysesHistory } from '../api';
import { HiClock, HiMagnifyingGlass, HiArrowRight, HiXMark } from 'react-icons/hi2';
import HeatmapViewer from './HeatmapViewer';
import QualityGauge from './QualityGauge';
import IssueList from './IssueList';
import MetricsDashboard from './MetricsDashboard';

export default function AnalysisHistory() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [filterLabel, setFilterLabel] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedRecord, setSelectedRecord] = useState(null);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getAnalysesHistory(0, 50, filterLabel || null);
      setHistory(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, [filterLabel]);

  const filteredHistory = history.filter(item =>
    item.original_filename.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', height: '100%' }}>
      {/* Header & Controls */}
      <div className="glass-card" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', padding: '12px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <HiClock size={20} color="#111827" />
          <h3 style={{ fontSize: '1rem', fontWeight: '700', color: '#111827' }}>Analysis History & Records</h3>
        </div>

        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <div style={{ position: 'relative' }}>
            <HiMagnifyingGlass size={16} style={{ position: 'absolute', left: '10px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
            <input
              type="text"
              placeholder="Search filename..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                background: '#ffffff',
                border: '1px solid var(--border-color)',
                borderRadius: '6px',
                padding: '6px 10px 6px 30px',
                color: '#111827',
                fontSize: '0.82rem'
              }}
            />
          </div>

          <select
            value={filterLabel}
            onChange={(e) => setFilterLabel(e.target.value)}
            style={{
              background: '#ffffff',
              border: '1px solid var(--border-color)',
              borderRadius: '6px',
              padding: '6px 10px',
              color: '#111827',
              fontSize: '0.82rem'
            }}
          >
            <option value="">All Quality Statuses</option>
            <option value="ACCEPTABLE">ACCEPTABLE</option>
            <option value="DEGRADED">DEGRADED</option>
            <option value="DEFECTIVE">DEFECTIVE</option>
          </select>
        </div>
      </div>

      {/* Table / List */}
      {loading ? (
        <div className="glass-card" style={{ textAlign: 'center', padding: '32px' }}>
          Loading analysis history...
        </div>
      ) : error ? (
        <div className="glass-card" style={{ color: '#111827', padding: '16px' }}>
          Error: {error}
        </div>
      ) : filteredHistory.length === 0 ? (
        <div className="glass-card" style={{ textAlign: 'center', padding: '32px', color: 'var(--text-muted)' }}>
          No analysis history found. Upload images on the Quality Analysis tab.
        </div>
      ) : (
        <div className="glass-card" style={{ padding: 0, overflow: 'auto', flex: 1 }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
            <thead>
              <tr style={{ background: '#f9fafb', borderBottom: '1px solid var(--border-color)' }}>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>PREVIEW</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>FILENAME</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>SCORE</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>LABEL</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>ISSUES</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>DATE</th>
                <th style={{ padding: '10px 14px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>ACTION</th>
              </tr>
            </thead>
            <tbody>
              {filteredHistory.map((item) => (
                <tr key={item.id} style={{ borderBottom: '1px solid var(--border-color)', transition: 'background 0.15s' }}>
                  <td style={{ padding: '8px 14px' }}>
                    <img
                      src={item.image_url}
                      alt={item.original_filename}
                      style={{ width: '38px', height: '38px', objectFit: 'cover', borderRadius: '4px' }}
                    />
                  </td>
                  <td style={{ padding: '8px 14px', fontWeight: '600', fontSize: '0.88rem', color: '#111827' }}>
                    {item.original_filename}
                  </td>
                  <td style={{ padding: '8px 14px', fontWeight: '700', fontSize: '0.95rem', color: '#111827' }}>
                    {item.quality_score}
                  </td>
                  <td style={{ padding: '8px 14px' }}>
                    <span className={`badge badge-${item.quality_label.toLowerCase()}`}>
                      {item.quality_label}
                    </span>
                  </td>
                  <td style={{ padding: '8px 14px', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                    {item.issues?.length ? item.issues.map(i => i.type).join(', ') : 'None'}
                  </td>
                  <td style={{ padding: '8px 14px', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td style={{ padding: '8px 14px' }}>
                    <button
                      className="btn-secondary"
                      onClick={() => setSelectedRecord(item)}
                      style={{ padding: '4px 10px', fontSize: '0.75rem' }}
                    >
                      Inspect <HiArrowRight size={14} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Inspection Modal */}
      {selectedRecord && (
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
          <div className="glass-card" style={{ maxWidth: '900px', width: '100%', maxHeight: '90vh', overflowY: 'auto', background: '#ffffff', color: '#111827', boxShadow: '0 20px 25px -5px rgba(0,0,0,0.1)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px', borderBottom: '1px solid #e5e7eb', paddingBottom: '12px' }}>
              <h3>Historical Record: {selectedRecord.original_filename}</h3>
              <button className="btn-secondary" onClick={() => setSelectedRecord(null)} style={{ padding: '6px 12px' }}>
                <HiXMark size={18} /> Close
              </button>
            </div>

            <div className="results-grid" style={{ marginBottom: '16px' }}>
              <HeatmapViewer
                imageUrl={selectedRecord.image_url}
                heatmapUrl={selectedRecord.heatmap_url}
                width={selectedRecord.width}
                height={selectedRecord.height}
              />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <QualityGauge score={selectedRecord.quality_score} label={selectedRecord.quality_label} />
                <IssueList issues={selectedRecord.issues} />
              </div>
            </div>

            <MetricsDashboard metrics={selectedRecord.metrics} />
          </div>
        </div>
      )}
    </div>
  );
}
