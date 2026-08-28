/**
 * API Wrapper for FastAPI Backend Communication
 */

const API_BASE_URL = '/api/v1';

export async function analyzeSingleImage(file) {
  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${API_BASE_URL}/analyze`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Upload failed with status ${response.status}`);
  }

  return response.json();
}

export async function analyzeBatchImages(files) {
  const formData = new FormData();
  for (let i = 0; i < files.length; i++) {
    formData.append('files', files[i]);
  }

  const response = await fetch(`${API_BASE_URL}/analyze/batch`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `Batch analysis failed with status ${response.status}`);
  }

  return response.json();
}

export async function getAnalysesHistory(skip = 0, limit = 50, labelFilter = null) {
  let url = `${API_BASE_URL}/analyses?skip=${skip}&limit=${limit}`;
  if (labelFilter) {
    url += `&label=${encodeURIComponent(labelFilter)}`;
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch history: ${response.statusText}`);
  }

  return response.json();
}

export async function getHealthStatus() {
  const response = await fetch(`${API_BASE_URL}/health`);
  if (!response.ok) {
    throw new Error('Backend health check failed');
  }
  return response.json();
}
