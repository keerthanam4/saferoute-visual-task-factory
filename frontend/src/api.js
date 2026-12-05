async function j(res) {
  if (!res.ok) {
    let msg = res.statusText
    try {
      const b = await res.json()
      msg = typeof b.detail === 'string' ? b.detail : JSON.stringify(b.detail)
    } catch {}
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  config: () => fetch('/api/config').then(j),
  reports: () => fetch('/api/reports?limit=1000').then(j),
  heatmap: () => fetch('/api/heatmap').then(j),
  dashboard: () => fetch('/api/dashboard').then(j),
  detect: (file) => {
    const fd = new FormData()
    fd.append('image', file)
    return fetch('/api/detect', { method: 'POST', body: fd }).then(j)
  },
  createReport: ({ file, lat, lng, hazard_type, severity, description, review_confirmed }) => {
    const fd = new FormData()
    if (file) fd.append('image', file)
    fd.append('lat', lat)
    fd.append('lng', lng)
    if (hazard_type) fd.append('hazard_type', hazard_type)
    if (severity) fd.append('severity', severity)
    if (description) fd.append('description', description)
    if (review_confirmed !== undefined && review_confirmed !== null) {
      fd.append('review_confirmed', String(review_confirmed))
    }
    return fetch('/api/reports', { method: 'POST', body: fd }).then(j)
  },
  setStatus: (id, status, review_status) => {
    const payload = {}
    if (status !== undefined) payload.status = status
    if (review_status !== undefined) payload.review_status = review_status
    return fetch(`/api/reports/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(j)
  },
  route: (start, end, profile) =>
    fetch('/api/route', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ start, end, profile }),
    }).then(j),
  evalOverview: () => fetch('/api/eval/overview').then(j),
  evalDataset: (datasetId, split) =>
    fetch(`/api/eval/datasets/${encodeURIComponent(datasetId)}${split ? `?split=${encodeURIComponent(split)}` : ''}`).then(j),
  validateDataset: (datasetId) =>
    fetch(`/api/eval/datasets/${encodeURIComponent(datasetId)}/validate`, { method: 'POST' }).then(j),
  runEval: (payload) =>
    fetch('/api/eval/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(j),
  compareModels: (payload) =>
    fetch('/api/eval/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(j),
  getRun: (runId) => fetch(`/api/eval/runs/${encodeURIComponent(runId)}`).then(j),
  getRunPredictions: (runId) => fetch(`/api/eval/runs/${encodeURIComponent(runId)}/predictions`).then(j),
  explorePrediction: ({ dataset_id, image_id, file, iou_threshold = 0.5, conf_threshold = 0.25 }) => {
    const fd = new FormData()
    if (file) fd.append('image', file)
    if (dataset_id) fd.append('dataset_id', dataset_id)
    if (image_id) fd.append('image_id', image_id)
    fd.append('iou_threshold', String(iou_threshold))
    fd.append('conf_threshold', String(conf_threshold))
    return fetch('/api/eval/explore', { method: 'POST', body: fd }).then(j)
  },
  exportRunUrl: (runId, fmt) => `/api/eval/runs/${encodeURIComponent(runId)}/export/${fmt}`,
  vqaOverview: (datasetId) =>
    fetch(`/api/eval/vqa/overview${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`).then(j),
  vqaGenerate: (payload) =>
    fetch('/api/eval/vqa/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(j),
  vqaRun: (payload) =>
    fetch('/api/eval/vqa/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }).then(j),
}

export const TYPE_META = {
  pothole: { label: 'Pothole', color: '#F4A261' },
  broken_footpath: { label: 'Broken footpath', color: '#E76F51' },
  open_drain: { label: 'Open drain', color: '#2A6FDB' },
  streetlight_issue: { label: 'Streetlight issue', color: '#8E44AD' },
  obstruction: { label: 'Obstruction', color: '#C9A227' },
}
export const PROFILE_LABEL = {
  default: 'Standard',
  wheelchair: 'Wheelchair user',
  elderly: 'Elderly pedestrian',
  night: 'Walking at night',
}
