import { useCallback, useEffect, useState } from 'react'
import { api, TYPE_META } from './api'
import MapView from './components/MapView'
import RoutePanel from './components/RoutePanel'
import ReportPanel from './components/ReportPanel'
import Dashboard from './components/Dashboard'
import EvaluationTab from './components/EvaluationTab'

const TABS = [
  { id: 'route', label: 'Safe route' },
  { id: 'report', label: 'Report hazard' },
  { id: 'dashboard', label: 'Authority dashboard' },
  { id: 'evaluation', label: 'AI Model Evaluation' },
]

export default function App() {
  const [cfg, setCfg] = useState(null)
  const [tab, setTab] = useState('route')
  const [hazards, setHazards] = useState([])
  const [heat, setHeat] = useState([])
  const [showHeat, setShowHeat] = useState(true)
  const [showMarkers, setShowMarkers] = useState(true)
  const [refreshKey, setRefreshKey] = useState(0)
  const [fatal, setFatal] = useState('')

  // route state
  const [profile, setProfile] = useState('default')
  const [start, setStart] = useState(null)
  const [end, setEnd] = useState(null)
  const [pickMode, setPickMode] = useState(null)
  const [routeResult, setRouteResult] = useState(null)
  const [selected, setSelected] = useState(0)
  const [routing, setRouting] = useState(false)
  const [routeError, setRouteError] = useState('')

  // report state
  const [reportPoint, setReportPoint] = useState(null)

  const loadData = useCallback(async () => {
    const [r, h] = await Promise.all([api.reports(), api.heatmap()])
    setHazards(r)
    setHeat(h)
  }, [])

  useEffect(() => {
    api
      .config()
      .then(setCfg)
      .then(loadData)
      .catch((e) => setFatal(`Cannot reach the SafeRoute API: ${e.message}`))
  }, [loadData])

  const onPick = (mode, ll) => {
    if (mode === 'start') setStart(ll)
    if (mode === 'end') setEnd(ll)
    if (mode === 'report') setReportPoint(ll)
    setRouteResult(null)
    setPickMode(null)
  }

  const locate = (mode) => {
    if (!navigator.geolocation) return alert('Geolocation is not available in this browser')
    navigator.geolocation.getCurrentPosition(
      (p) => onPick(mode, { lat: p.coords.latitude, lng: p.coords.longitude }),
      () => alert('Could not get your location. You can click the map instead.')
    )
  }

  const findRoute = async () => {
    setRouteError('')
    setRouting(true)
    try {
      const res = await api.route(start, end, profile)
      setRouteResult(res)
      setSelected(res.routes.find((r) => r.recommended)?.id ?? 0)
    } catch (e) {
      setRouteError(e.message)
      setRouteResult(null)
    } finally {
      setRouting(false)
    }
  }

  const refreshAll = async () => {
    await loadData()
    setRefreshKey((k) => k + 1)
  }

  if (fatal) return <div className="p-8 text-red-700">{fatal}</div>
  if (!cfg) return <div className="p-8 text-slate-500">Loading SafeRoute…</div>

  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-4 bg-brand-dark px-4 py-2.5 text-white">
        <div className="text-lg font-bold">
          Safe<span className="text-brand-accent">Route</span>
        </div>
        <nav className="flex gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => {
                setTab(t.id)
                setPickMode(null)
              }}
              className={`rounded-lg px-3 py-1.5 text-sm font-medium ${tab === t.id ? 'bg-white text-brand-dark' : 'text-slate-300 hover:bg-white/10'}`}
            >
              {t.label}
            </button>
          ))}
        </nav>
        <div className="ml-auto hidden text-xs text-slate-400 md:block">AI-powered pedestrian safety intelligence</div>
      </header>

      {tab === 'dashboard' ? (
        <main className="flex-1 overflow-auto">
          <Dashboard statuses={cfg.statuses} onChanged={loadData} refreshKey={refreshKey} />
        </main>
      ) : tab === 'evaluation' ? (
        <main className="flex-1 overflow-auto">
          <EvaluationTab />
        </main>
      ) : (
        <main className="flex min-h-0 flex-1 flex-col md:flex-row">
          <aside className="w-full overflow-y-auto border-b border-slate-200 bg-white p-4 md:w-96 md:border-b-0 md:border-r">
            {tab === 'route' ? (
              <RoutePanel
                profiles={cfg.profiles}
                profile={profile}
                setProfile={(p) => {
                  setProfile(p)
                  setRouteResult(null)
                }}
                start={start}
                end={end}
                pickMode={pickMode}
                setPickMode={setPickMode}
                onFind={findRoute}
                loading={routing}
                error={routeError}
                result={routeResult}
                selected={selected}
                setSelected={setSelected}
                onLocate={locate}
              />
            ) : (
              <ReportPanel
                hazardTypes={cfg.hazard_types}
                point={reportPoint}
                pickMode={pickMode}
                setPickMode={setPickMode}
                onLocate={locate}
                onCreated={refreshAll}
              />
            )}

            <div className="mt-6 border-t border-slate-200 pt-4 text-sm">
              <div className="mb-2 flex gap-4">
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} /> Risk heatmap
                </label>
                <label className="flex items-center gap-1.5">
                  <input type="checkbox" checked={showMarkers} onChange={(e) => setShowMarkers(e.target.checked)} /> Hazard pins
                </label>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-600">
                {Object.entries(TYPE_META).map(([k, m]) => (
                  <span key={k} className="flex items-center gap-1">
                    <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: m.color }} />
                    {m.label}
                  </span>
                ))}
              </div>
            </div>
          </aside>

          <section className="relative min-h-[320px] flex-1">
            <MapView
              center={cfg.center}
              hazards={hazards}
              heat={heat}
              showHeat={showHeat}
              showMarkers={showMarkers}
              routes={routeResult?.routes}
              selectedRoute={selected}
              start={start}
              end={end}
              reportPoint={reportPoint}
              pickMode={pickMode}
              onPick={onPick}
            />
          </section>
        </main>
      )}
    </div>
  )
}
