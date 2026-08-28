import React from 'react';
import { HiExclamationCircle, HiCheckCircle } from 'react-icons/hi2';

export default function IssueList({ issues }) {
  if (!issues || issues.length === 0) {
    return (
      <div style={{
        padding: '14px 16px',
        borderRadius: '6px',
        background: '#f9fafb',
        border: '1px solid #e5e7eb',
        display: 'flex',
        alignItems: 'center',
        gap: '10px',
        color: '#111827'
      }}>
        <HiCheckCircle size={22} color="#111827" />
        <div>
          <h4 style={{ fontWeight: '700', fontSize: '0.9rem' }}>No Visual Defects Detected</h4>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Passes focus, exposure, noise, and structure checks.</p>
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      <h4 style={{ fontSize: '0.82rem', fontWeight: '700', textTransform: 'uppercase', color: 'var(--text-muted)' }}>
        Detected Quality Issues ({issues.length})
      </h4>

      {issues.map((issue, idx) => {
        const sevClass = `sev-${issue.severity.toLowerCase()}`;
        const confPercent = Math.round(issue.confidence * 100);

        return (
          <div key={idx} style={{
            background: '#f9fafb',
            border: '1px solid var(--border-color)',
            borderRadius: '6px',
            padding: '10px 14px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '10px'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <HiExclamationCircle size={20} color="#111827" />
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ textTransform: 'capitalize', fontWeight: '700', fontSize: '0.92rem', color: '#111827' }}>
                    {issue.type}
                  </span>
                  <span className={`badge ${sevClass}`} style={{ fontSize: '0.65rem', padding: '2px 6px' }}>
                    {issue.severity}
                  </span>
                </div>
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  Visual quality degradation flag
                </span>
              </div>
            </div>

            <div style={{ minWidth: '90px', textAlign: 'right' }}>
              <div style={{ fontSize: '0.8rem', fontWeight: '700', marginBottom: '2px', color: '#111827' }}>
                {confPercent}% Conf
              </div>
              <div style={{
                height: '4px',
                width: '100%',
                background: '#e5e7eb',
                borderRadius: '2px',
                overflow: 'hidden'
              }}>
                <div style={{
                  height: '100%',
                  width: `${confPercent}%`,
                  background: '#000000',
                  borderRadius: '2px'
                }} />
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
