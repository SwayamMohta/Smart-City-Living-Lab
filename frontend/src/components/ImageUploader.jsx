import React, { useState, useRef } from 'react';
import { HiOutlineCloudArrowUp, HiOutlinePhoto, HiOutlineSquare3Stack3D } from 'react-icons/hi2';

export default function ImageUploader({ onUploadSingle, onUploadBatch, isAnalyzing }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [mode, setMode] = useState('single'); // 'single' | 'batch'
  const fileInputRef = useRef(null);

  const handleFileDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);

    const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('image/'));
    if (files.length === 0) return;

    if (mode === 'single' || files.length === 1) {
      onUploadSingle(files[0]);
    } else {
      onUploadBatch(files);
    }
  };

  const handleFileSelect = (e) => {
    const files = Array.from(e.target.files).filter(f => f.type.startsWith('image/'));
    if (files.length === 0) return;

    if (mode === 'single') {
      onUploadSingle(files[0]);
    } else {
      onUploadBatch(files);
    }
  };

  return (
    <div className="glass-card" style={{ height: '100%', display: 'flex', flexDirection: 'column', padding: '20px' }}>
      {/* Mode Switcher */}
      <div style={{ display: 'flex', gap: '8px', marginBottom: '16px' }}>
        <button
          className={`tab-btn ${mode === 'single' ? 'active' : ''}`}
          onClick={() => setMode('single')}
          style={{ flex: 1, justifyContent: 'center' }}
        >
          <HiOutlinePhoto size={18} /> Single Image
        </button>
        <button
          className={`tab-btn ${mode === 'batch' ? 'active' : ''}`}
          onClick={() => setMode('batch')}
          style={{ flex: 1, justifyContent: 'center' }}
        >
          <HiOutlineSquare3Stack3D size={18} /> Batch Mode (Max 20)
        </button>
      </div>

      {/* Drag & Drop Zone */}
      <div
        onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={handleFileDrop}
        onClick={() => fileInputRef.current?.click()}
        style={{
          flex: 1,
          border: `2px dashed ${isDragOver ? '#000000' : '#d1d5db'}`,
          borderRadius: '8px',
          padding: '24px 16px',
          backgroundColor: isDragOver ? '#f3f4f6' : '#f9fafb',
          cursor: isAnalyzing ? 'wait' : 'pointer',
          transition: 'all 0.15s ease',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '14px',
          textAlign: 'center'
        }}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileSelect}
          accept="image/jpeg,image/png,image/webp,image/bmp"
          multiple={mode === 'batch'}
          style={{ display: 'none' }}
        />

        <div style={{
          width: '52px',
          height: '52px',
          borderRadius: '50%',
          background: '#ffffff',
          border: '1px solid #e5e7eb',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#111827',
          boxShadow: '0 1px 2px rgba(0,0,0,0.05)'
        }}>
          <HiOutlineCloudArrowUp size={28} />
        </div>

        <div>
          <h3 style={{ fontSize: '1.05rem', fontWeight: '700', marginBottom: '4px', color: '#111827' }}>
            {mode === 'single' ? 'Drop image here, or browse' : 'Drop multiple images for Batch'}
          </h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
            Supports JPEG, PNG, WEBP, BMP up to 15MB
          </p>
        </div>

        {isAnalyzing ? (
          <div className="btn-primary" style={{ pointerEvents: 'none', opacity: 0.7 }}>
            <span>Processing Image...</span>
          </div>
        ) : (
          <button className="btn-primary" type="button">
            Select {mode === 'single' ? 'Image' : 'Images'}
          </button>
        )}
      </div>
    </div>
  );
}
