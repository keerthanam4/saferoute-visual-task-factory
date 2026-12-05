import { useState } from 'react'
import { api, TYPE_META } from '../api'

export default function ReportPanel({ hazardTypes, point, pickMode, setPickMode, onLocate, onCreated }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [detect, setDetect] = useState(null)
  const [type, setType] = useState('')
  const [severity, setSeverity] = useState(2)
  const [desc, setDesc] = useState('')
  const [reviewConfirmed, setReviewConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState('')

  async function onFile(e) {
    const f = e.target.files?.[0]
    setDone('')
    setError('')
    setDetect(null)
    setReviewConfirmed(false)
    setFile(f || null)
    setPreview(f ? URL.createObjectURL(f) : null)
    if (!f) return
    try {
      setBusy(true)
      const d = await api.detect(f)
      setDetect(d)
      if (d.detections[0]) {
        setType(d.detections[0].label)
        setSeverity(d.detections[0].severity)
        setReviewConfirmed(!d.needs_review)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function submit() {
    setError('')
    setDone('')
    try {
      setBusy(true)
      const res = await api.createReport({
        file,
        lat: point.lat,
        lng: point.lng,
        hazard_type: type,
        severity,
        description: desc,
        review_confirmed: detect?.detections?.length ? reviewConfirmed : undefined,
      })
      setDone(
        `Report #${res.report.id} saved as ${TYPE_META[res.report.hazard_type]?.label} ` +
          `(${res.report.review_status.replace('_', ' ')}).`
      )
      setFile(null)
      setPreview(null)
      setDetect(null)
      setType('')
      setDesc('')
      setReviewConfirmed(false)
      onCreated()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const best = detect?.detections?.[0]
  const canSubmit = point && (file || type) && type && !busy && (!best || !detect.needs_review || reviewConfirmed)

  return (
    <div className="space-y-4">
      <label className="block">
        <span className="mb-1 block text-sm font-medium text-slate-700">1. Street photo</span>
        <input type="file" accept="image/*" capture="environment" onChange={onFile} className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-brand file:px-3 file:py-2 file:text-white" />
      </label>

      {preview && <img src={preview} alt="preview" className="max-h-40 w-full rounded-lg object-cover" />}

      {detect && (
        <div className={`space-y-2 rounded-lg p-3 text-sm ${best && !detect.needs_review ? 'bg-green-50 text-green-800' : 'bg-amber-50 text-amber-800'}`}>
          {best ? (
            <>
              <div>
                <b>{detect.model_name || detect.source}</b> suggested <b>{TYPE_META[best.label]?.label}</b> ({(best.confidence * 100).toFixed(0)}% score).
                {!detect.is_trained_model && ' (Classical CV baseline — not a trained ML model.)'}
              </div>
              <div className="text-xs opacity-90">
                Confidence reflects detection score only, not actual hazard severity.
              </div>
              {detect.needs_review && (
                <label className="flex items-start gap-2 rounded bg-white/70 p-2 text-xs font-medium text-amber-900">
                  <input
                    type="checkbox"
                    checked={reviewConfirmed}
                    onChange={(e) => setReviewConfirmed(e.target.checked)}
                    className="mt-0.5"
                  />
                  <span>Low-confidence prediction flagged for human verification: I have reviewed and confirmed the hazard type &amp; severity below.</span>
                </label>
              )}
            </>
          ) : (
            'No hazard detected automatically. Please choose the type below.'
          )}
        </div>
      )}

      <div>
        <span className="mb-1 block text-sm font-medium text-slate-700">2. Location</span>
        <div className="flex gap-2">
          <button
            onClick={() => setPickMode(pickMode === 'report' ? null : 'report')}
            className={`flex-1 rounded-lg border px-3 py-2 text-sm font-medium ${
              pickMode === 'report' ? 'border-red-600 bg-red-600 text-white' : 'border-slate-300 bg-white hover:bg-slate-50'
            }`}
          >
            {point ? 'Move pin' : 'Drop pin on map'}
          </button>
          <button onClick={() => onLocate('report')} className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm hover:bg-slate-50">
            My location
          </button>
        </div>
        {point && <p className="mt-1 text-xs text-slate-500">{point.lat.toFixed(5)}, {point.lng.toFixed(5)}</p>}
      </div>

      <div className="grid grid-cols-2 gap-2">
        <label className="text-sm">
          <span className="mb-1 block font-medium text-slate-700">3. Hazard type</span>
          <select value={type} onChange={(e) => setType(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-2">
            <option value="">Select…</option>
            {hazardTypes.map((t) => (
              <option key={t} value={t}>
                {TYPE_META[t]?.label || t}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="mb-1 block font-medium text-slate-700">Severity</span>
          <select value={severity} onChange={(e) => setSeverity(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-2 py-2">
            <option value={1}>1 · Minor</option>
            <option value={2}>2 · Moderate</option>
            <option value={3}>3 · Severe</option>
          </select>
        </label>
      </div>

      <textarea
        value={desc}
        onChange={(e) => setDesc(e.target.value)}
        maxLength={500}
        rows={2}
        placeholder="Optional note (e.g. 'open drain next to bus stop')"
        className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
      />

      <button onClick={submit} disabled={!canSubmit} className="w-full rounded-lg bg-brand-accent px-4 py-2.5 font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40">
        {busy ? 'Working…' : 'Submit report'}
      </button>
      {!point && <p className="text-xs text-slate-500">Drop a pin so the hazard can be mapped.</p>}
      {error && <p className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}
      {done && <p className="rounded-lg bg-green-50 p-3 text-sm text-green-800">{done}</p>}
    </div>
  )
}
