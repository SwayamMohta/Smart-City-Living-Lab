import React from 'react';
import { Activity, Zap, Eye, Sliders } from 'lucide-react';

export default function MetricsDashboard({ metrics }) {
  if (!metrics) return null;

  const metricCards = [
    { label: 'Sharpness (Laplacian)', value: metrics.sharpness_laplacian, desc: 'Variance of Laplacian (Focus clarity)' },
    { label: 'Mean Brightness', value: metrics.brightness_mean, desc: 'Grayscale luminance 0-255' },
    { label: 'Noise Sigma (MAD)', value: metrics.noise_sigma, desc: 'Wavelet noise variance' },
    { label: 'Signal-to-Noise Ratio', value: `${metrics.snr_db} dB`, desc: 'Luminance to noise ratio' },
    { label: 'Histogram Entropy', value: metrics.entropy, desc: 'Information density (bits)' },
    { label: 'RMS Contrast', value: metrics.rms_contrast, desc: 'Luminance standard deviation' },
    { label: 'Underexposed Ratio', value: `${(metrics.underexposed_ratio * 100).toFixed(1)}%`, desc: 'Dark clipped pixels' },
    { label: 'Overexposed Ratio', value: `${(metrics.overexposed_ratio * 100).toFixed(1)}%`, desc: 'Bright clipped pixels' },
  ];

  return (
    <div style={{ marginTop: '24px' }}>
      <h4 style={{ fontSize: '0.95rem', fontWeight: '700', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '12px' }}>
        Computer Vision Feature Breakdown (Explainability)
      </h4>

      <div className="stats-grid">
        {metricCards.map((card, idx) => (
          <div key={idx} className="stat-item">
            <div className="stat-label">{card.label}</div>
            <div className="stat-value">{card.value}</div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-dim)', marginTop: '4px' }}>
              {card.desc}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
