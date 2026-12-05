import { useEffect, useState } from 'react'
import { api, TYPE_META } from '../api'

function Tile({ label, value, tone }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className={`text-3xl font-bold ${tone}`}>{value}</div>
      <div className="text-sm text-slate-500">{label}</div>
    </div>
  )
}

function Bars({ data, colorFor, labelFor }) {
  const max = Math.max(1, ...Object.values(data))
  return (
    <div className="space-y-2">
      {Object.entries(data)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => (
          <div key={k}>
            <div className="mb-0.5 flex justify-between text-sm">
              <span>{labelFor(k)}</span>
              <span className="font-medium">{v}</span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-100">
              <div className="h-2.5 rounded-full" style={{ width: `${(v / max) * 100}%`, background: colorFor(k) }} />
            </div>
          </div>
        ))}
    </div>
  )
}

export default function Dashboard({ statuses, onChanged, refreshKey }) {
  const [d, setD] = useState(null)
  const [err, setErr] = useState('')

  const load = () => api.dashboard().then(setD).catch((e) => setErr(e.message))
  useEffect(() => {
    load()
    // eslint-disable-next-line
  }, [refreshKey])

  async function change(id, status) {
    await api.setStatus(id, status)
    await load()
    onChanged()
  }

  async function verifyReport(id, review_status) {
    await api.setStatus(id, undefined, review_status)
    await load()
    onChanged()
  }

  if (err) return <p className="p-6 text-red-700">{err}</p>
  if (!d) return <p className="p-6 text-slate-500">Loading…</p>

  const statusColor = { open: '#dc2626', in_review: '#d97706', resolved: '#16a34a' }

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <div>
        <h2 className="text-xl font-bold">Civic intelligence dashboard</h2>
        <p className="text-sm text-slate-500">Recurring problems, inspection priorities and report status. Seeded demo reports are synthetic.</p>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
        <Tile label="Total reports" value={d.total} tone="text-brand" />
        <Tile label="Open" value={d.open} tone="text-red-600" />
        <Tile label="In review" value={d.by_status.in_review || 0} tone="text-amber-600" />
        <Tile label="Resolved" value={d.by_status.resolved || 0} tone="text-green-600" />
        <Tile label="AI-detected" value={d.ai_detected_count || 0} tone="text-indigo-600" />
        <Tile label="Needs verification" value={d.needs_review_count || 0} tone="text-orange-600" />
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-4">
          <h3 className="mb-3 font-semibold">Reports by hazard type</h3>
          <Bars data={d.by_type} colorFor={(k) => TYPE_META[k]?.color || '#666'} labelFor={(k) => TYPE_META[k]?.label || k} />
        </section>
        <section className="rounded-xl border border-slate-200 bg-white p-4">
          <h3 className="mb-3 font-semibold">Inspection priority (recurring hotspots)</h3>
          {d.hotspots.length === 0 ? (
            <p className="text-sm text-slate-500">No recurring hotspots yet.</p>
          ) : (
            <table className="w-full text-sm">
              <thead className="text-left text-slate-500">
                <tr>
                  <th className="py-1">Area (lat, lng)</th>
                  <th>Reports</th>
                  <th>Main issue</th>
                  <th className="text-right">Priority</th>
                </tr>
              </thead>
              <tbody>
                {d.hotspots.map((h, i) => (
                  <tr key={i} className="border-t border-slate-100">
                    <td className="py-1.5">{h.lat.toFixed(3)}, {h.lng.toFixed(3)}</td>
                    <td>{h.count}</td>
                    <td>{TYPE_META[h.top_type]?.label}</td>
                    <td className="text-right font-semibold">{h.priority_score}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-4">
        <h3 className="mb-3 font-semibold">Recent reports</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-slate-500">
              <tr>
                <th className="py-1">#</th>
                <th>Type</th>
                <th>Severity</th>
                <th>Origin / Model</th>
                <th>Review</th>
                <th>Date</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {d.recent.map((r) => (
                <tr key={r.id} className="border-t border-slate-100">
                  <td className="py-1.5">{r.id}</td>
                  <td>
                    <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: TYPE_META[r.hazard_type]?.color }} />
                    {TYPE_META[r.hazard_type]?.label}
                  </td>
                  <td>{r.severity}/3</td>
                  <td>
                    {r.ai_detected ? (
                      <span className="inline-flex items-center gap-1 rounded bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700">
                        AI · {r.source} {r.confidence ? `(${Math.round(r.confidence * 100)}%)` : ''}
                      </span>
                    ) : (
                      <span className="inline-flex items-center rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-600">
                        {r.source === 'seed' ? 'synthetic seed' : 'manual'}
                      </span>
                    )}
                  </td>
                  <td>
                    {r.review_status === 'needs_review' ? (
                      <button
                        onClick={() => verifyReport(r.id, 'verified')}
                        className="rounded bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800 hover:bg-amber-200"
                        title="Confirm AI prediction"
                      >
                        Needs review · Verify
                      </button>
                    ) : (
                      <span className="text-xs text-slate-600">{r.review_status || 'manual'}</span>
                    )}
                  </td>
                  <td>{r.created_at?.slice(0, 10)}</td>
                  <td>
                    <select
                      value={r.status}
                      onChange={(e) => change(r.id, e.target.value)}
                      className="rounded-md border border-slate-300 bg-white px-2 py-1"
                      style={{ color: statusColor[r.status] }}
                    >
                      {statuses.map((s) => (
                        <option key={s} value={s}>
                          {s.replace('_', ' ')}
                        </option>
                      ))}
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
