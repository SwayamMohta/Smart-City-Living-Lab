import React from 'react';
import { HiCheckCircle, HiExclamationTriangle, HiXCircle } from 'react-icons/hi2';

export default function QualityGauge({ score, label }) {
  const radius = 50;
  const strokeWidth = 8;
  const normalizedRadius = radius - strokeWidth * 0.5;
  const circumference = normalizedRadius * 2 * Math.PI;
  const strokeDashoffset = circumference - (score / 100) * circumference;

  let color = '#000000';
  let BadgeIcon = HiCheckCircle;
  let badgeClass = 'badge-acceptable';

  if (label === 'DEGRADED' || (score >= 50 && score < 80)) {
    color = '#4b5563';
    BadgeIcon = HiExclamationTriangle;
    badgeClass = 'badge-degraded';
  } else if (label === 'DEFECTIVE' || score < 50) {
    color = '#111827';
    BadgeIcon = HiXCircle;
    badgeClass = 'badge-defective';
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px' }}>
      <div style={{ position: 'relative', width: radius * 2, height: radius * 2 }}>
        <svg height={radius * 2} width={radius * 2}>
          <circle
            stroke="#e5e7eb"
            fill="transparent"
            strokeWidth={strokeWidth}
            r={normalizedRadius}
            cx={radius}
            cy={radius}
          />
          <circle
            stroke={color}
            fill="transparent"
            strokeWidth={strokeWidth}
            strokeDasharray={circumference + ' ' + circumference}
            style={{ strokeDashoffset, transition: 'stroke-dashoffset 0.4s ease' }}
            strokeLinecap="round"
            r={normalizedRadius}
            cx={radius}
            cy={radius}
            transform={`rotate(-90 ${radius} ${radius})`}
          />
        </svg>

        <div style={{
          position: 'absolute',
          top: 0, left: 0, right: 0, bottom: 0,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center'
        }}>
          <span style={{ fontSize: '1.8rem', fontWeight: '800', lineHeight: 1, color: '#111827' }}>
            {score}
          </span>
          <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
            Score
          </span>
        </div>
      </div>

      <div className={`badge ${badgeClass}`} style={{ fontSize: '0.78rem', padding: '4px 10px' }}>
        <BadgeIcon size={16} />
        {label}
      </div>
    </div>
  );
}
