import React from 'react';
import { HiArrowRight } from 'react-icons/hi2';

export default function BatchResultsView({ batchData, onSelectSingle }) {
  if (!batchData) return null;

  const { total_processed, summary, results } = batchData;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      {/* Summary Banner */}
      <div style={{ background: '#f9fafb', border: '1px solid #e5e7eb', padding: '12px 16px', borderRadius: '6px' }}>
        <h4 style={{ fontSize: '0.95rem', fontWeight: '700', color: '#111827', marginBottom: '8px' }}>
          Batch Analysis Complete ({total_processed} Images)
        </h4>

        <div className="stats-grid" style={{ marginTop: '6px' }}>
          <div className="stat-item">
            <div className="stat-label">ACCEPTABLE</div>
            <div className="stat-value" style={{ color: '#111827' }}>
              {summary.ACCEPTABLE || 0}
            </div>
          </div>
          <div className="stat-item">
            <div className="stat-label">DEGRADED</div>
            <div className="stat-value" style={{ color: '#4b5563' }}>
              {summary.DEGRADED || 0}
            </div>
          </div>
          <div className="stat-item">
            <div className="stat-label">DEFECTIVE</div>
            <div className="stat-value" style={{ color: '#6b7280' }}>
              {summary.DEFECTIVE || 0}
            </div>
          </div>
        </div>
      </div>

      {/* Grid of Results */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
        gap: '12px'
      }}>
        {results.map((res) => (
          <div key={res.id} style={{ background: '#ffffff', border: '1px solid #e5e7eb', borderRadius: '6px', padding: '10px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <img
              src={res.image_url}
              alt={res.original_filename}
              style={{ width: '100%', height: '110px', objectFit: 'cover', borderRadius: '4px' }}
            />

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontWeight: '700', fontSize: '0.82rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: '110px', color: '#111827' }}>
                {res.original_filename}
              </span>
              <span className={`badge badge-${res.quality_label.toLowerCase()}`} style={{ fontSize: '0.65rem', padding: '2px 6px' }}>
                {res.quality_label}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              <span>Score: <strong style={{ color: '#111827' }}>{res.quality_score}</strong></span>
              <span>Issues: {res.issues?.length || 0}</span>
            </div>

            <button
              className="btn-secondary"
              onClick={() => onSelectSingle(res)}
              style={{ width: '100%', justifyContent: 'center', fontSize: '0.75rem', padding: '4px 8px' }}
            >
              Inspect <HiArrowRight size={14} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
