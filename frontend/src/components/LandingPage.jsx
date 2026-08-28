import React from 'react';
import { HiOutlineArrowRight } from 'react-icons/hi2';

export default function LandingPage({ onLaunchEngine }) {
  return (
    <div style={{
      flex: 1,
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      padding: '20px',
      textAlign: 'center'
    }}>
      <div className="glass-card" style={{
        maxWidth: '520px',
        width: '100%',
        padding: '48px 36px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: '24px',
        background: '#ffffff'
      }}>
        <h2 style={{ fontSize: '2.2rem', fontWeight: '900', letterSpacing: '-0.03em', color: '#111827' }}>
          QualiVision
        </h2>

        <div style={{
          width: '100%',
          height: '180px',
          background: '#f9fafb',
          border: '1px solid #e5e7eb',
          borderRadius: '8px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '16px',
          padding: '16px'
        }}>
          <div style={{ flex: 1, height: '100%', background: '#e5e7eb', borderRadius: '6px', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '0.8rem', color: '#6b7280', fontWeight: '700' }}>
            IMAGE
          </div>
          <HiOutlineArrowRight size={20} color="#9ca3af" />
          <div style={{ flex: 1, height: '100%', background: '#111827', borderRadius: '6px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', color: '#ffffff' }}>
            <span style={{ fontSize: '1.6rem', fontWeight: '800' }}>94</span>
            <span style={{ fontSize: '0.65rem', letterSpacing: '0.05em' }}>SCORE</span>
          </div>
        </div>

        <button
          className="btn-primary"
          onClick={onLaunchEngine}
          style={{ width: '100%', justifyContent: 'center', padding: '14px', fontSize: '1rem' }}
        >
          Start Inspection <HiOutlineArrowRight size={18} />
        </button>
      </div>
    </div>
  );
}
