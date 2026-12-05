import { PROFILE_LABEL } from '../api'

function scoreColor(s) {
  if (s >= 75) return 'bg-green-100 text-green-800'
  if (s >= 45) return 'bg-amber-100 text-amber-800'
  return 'bg-red-100 text-red-800'
}

export default function RoutePanel({
  profiles,
  profile,
  setProfile,
  start,
  end,
  pickMode,
  setPickMode,
  onFind,
  loading,
  error,
  result,
  selected,
  setSelected,
  onLocate,
}) {
  return (
    <div className="space-y-4">
      <div className="space-y-2">
        <div className="flex gap-2">
          <button
            onClick={() => setPickMode(pickMode === 'start' ? null : 'start')}
            className={`flex-1 rounded-lg border px-3 py-2 text-sm font-medium ${
              pickMode === 'start' ? 'border-brand bg-brand text-white' : 'border-slate-300 bg-white hover:bg-slate-50'
            }`}
          >
            {start ? 'Move start (A)' : 'Pick start (A)'}
          </button>
          <button
            onClick={() => onLocate('start')}
            title="Use my current location as start"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm hover:bg-slate-50"
          >
            My location
          </button>
        </div>
        <button
          onClick={() => setPickMode(pickMode === 'end' ? null : 'end')}
          className={`w-full rounded-lg border px-3 py-2 text-sm font-medium ${
            pickMode === 'end' ? 'border-brand-accent bg-brand-accent text-white' : 'border-slate-300 bg-white hover:bg-slate-50'
          }`}
        >
          {end ? 'Move destination (B)' : 'Pick destination (B)'}
        </button>
        {pickMode && <p className="text-xs text-slate-500">Click on the map to place point {pickMode === 'start' ? 'A' : 'B'}.</p>}
      </div>

      <label className="block text-sm">
        <span className="mb-1 block font-medium text-slate-700">Who is walking?</span>
        <select value={profile} onChange={(e) => setProfile(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2">
          {profiles.map((p) => (
            <option key={p} value={p}>
              {PROFILE_LABEL[p] || p}
            </option>
          ))}
        </select>
      </label>

      <button
        disabled={!start || !end || loading}
        onClick={onFind}
        className="w-full rounded-lg bg-brand px-4 py-2.5 font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
      >
        {loading ? 'Finding routes…' : 'Find safer route'}
      </button>

      {error && <p className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}

      {result && (
        <div className="space-y-3">
          {result.note && <p className="rounded-lg bg-amber-50 p-3 text-xs text-amber-800">{result.note}</p>}
          <p className="rounded-lg bg-slate-50 px-2.5 py-2 text-xs text-slate-600">
            Scores estimate reported infrastructure-hazard risk only — not crime risk or personal safety guarantees.
          </p>
          <p className="text-sm text-slate-700">
            {result.summary.recommended_is_fastest
              ? 'The fastest route also has the lowest estimated infrastructure-hazard risk.'
              : `Recommended route adds ${result.summary.extra_minutes} min and avoids ${result.summary.hazards_avoided} reported hazard${
                  result.summary.hazards_avoided === 1 ? '' : 's'
                } compared with the fastest.`}
          </p>
          {result.routes.map((r) => (
            <button
              key={r.id}
              onClick={() => setSelected(r.id)}
              className={`w-full rounded-xl border p-3 text-left transition ${
                selected === r.id ? 'border-brand bg-blue-50 shadow-sm' : 'border-slate-200 bg-white hover:bg-slate-50'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold">{r.label}</span>
                <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${scoreColor(r.safety_score)}`}>Hazard Score {r.safety_score}/100</span>
              </div>
              <div className="mt-1 text-sm text-slate-600">
                {r.duration_min} min · {(r.distance_m / 1000).toFixed(2)} km · {r.hazard_count} hazard{r.hazard_count === 1 ? '' : 's'} nearby
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
