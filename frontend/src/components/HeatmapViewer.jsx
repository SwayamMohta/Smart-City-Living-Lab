import React, { useState } from 'react';
import { HiEye, HiFire } from 'react-icons/hi2';

export default function HeatmapViewer({ imageUrl, heatmapUrl, width, height }) {
  const [showHeatmap, setShowHeatmap] = useState(false);

  const currentUrl = showHeatmap && heatmapUrl ? heatmapUrl : imageUrl;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        paddingBottom: '8px',
        borderBottom: '1px solid var(--border-color)'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <HiEye size={18} color="#111827" />
          <span style={{ fontWeight: '700', fontSize: '0.9rem', color: '#111827' }}>Visual Inspector</span>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>({width} × {height}px)</span>
        </div>

        {heatmapUrl && (
          <button
            className={`btn-secondary ${showHeatmap ? 'active' : ''}`}
            onClick={() => setShowHeatmap(!showHeatmap)}
            style={{
              padding: '4px 10px',
              fontSize: '0.78rem'
            }}
          >
            <HiFire size={16} />
            {showHeatmap ? 'Showing Overlay' : 'View Heatmap'}
          </button>
        )}
      </div>

      <div style={{
        position: 'relative',
        borderRadius: '6px',
        overflow: 'hidden',
        background: '#f3f4f6',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        minHeight: '240px',
        border: '1px solid var(--border-color)'
      }}>
        <img
          src={currentUrl}
          alt="Visual Inspection Target"
          style={{
            maxWidth: '100%',
            maxHeight: '360px',
            objectFit: 'contain',
            transition: 'opacity 0.2s'
          }}
        />

        {showHeatmap && (
          <div style={{
            position: 'absolute',
            bottom: '8px',
            left: '8px',
            background: '#ffffff',
            border: '1px solid #d1d5db',
            padding: '4px 8px',
            borderRadius: '4px',
            fontSize: '0.72rem',
            color: '#111827',
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            boxShadow: '0 1px 3px rgba(0,0,0,0.1)'
          }}>
            <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#000000' }} />
            Defect / Degradation Heatmap Overlay Active
          </div>
        )}
      </div>
    </div>
  );
}
