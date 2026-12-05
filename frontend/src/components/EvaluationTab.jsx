import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from '../api'

const SUB_TABS = [
  { id: 'dataset', label: 'A. Dataset Overview' },
  { id: 'performance', label: 'B. Model Performance' },
  { id: 'compare', label: 'C. Model Comparison' },
  { id: 'explorer', label: 'D. Prediction Explorer' },
  { id: 'failures', label: 'E. Failure Analysis' },
  { id: 'export', label: 'F. Export' },
  { id: 'vqa', label: 'G. Visual Task Factory (VQA)' },
]

function fmtMetric(v, digits = 3) {
  if (v === null || v === undefined) return 'Unavailable'
  if (typeof v === 'number') return v.toFixed(digits)
  return String(v)
}

function fmtPct(v) {
  if (v === null || v === undefined) return 'Unavailable'
  return `${(v * 100).toFixed(1)}%`
}

function MetricCard({ label, value, sub, tone = 'text-brand' }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
      <div className="text-xs font-medium text-slate-500">{label}</div>
      <div className={`mt-1 text-2xl font-bold ${tone}`}>{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-400">{sub}</div>}
    </div>
  )
}

function HorizontalBar({ label, value, max = 1, display, color = '#1E6FBF' }) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="font-semibold text-slate-800">{display}</span>
      </div>
      <div className="h-2.5 w-full rounded-full bg-slate-100">
        <div className="h-2.5 rounded-full transition-all" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  )
}

export default function EvaluationTab() {
  const [subTab, setSubTab] = useState('dataset')
  const [overview, setOverview] = useState(null)
  const [selectedDatasetId, setSelectedDatasetId] = useState('')
  const [datasetDetail, setDatasetDetail] = useState(null)
  const [selectedRunId, setSelectedRunId] = useState('')
  const [runDetail, setRunDetail] = useState(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [banner, setBanner] = useState('')

  // Run controls
  const [split, setSplit] = useState('test')
  const [iouThr, setIouThr] = useState(0.5)
  const [confThr, setConfThr] = useState(0.35)
  const [collapseCracks, setCollapseCracks] = useState(false)

  // Explorer state
  const [exploreImageId, setExploreImageId] = useState('')
  const [exploreFile, setExploreFile] = useState(null)
  const [exploreUploadUrl, setExploreUploadUrl] = useState(null)
  const [exploreResult, setExploreResult] = useState(null)
  const [showGt, setShowGt] = useState(true)
  const [visibleModels, setVisibleModels] = useState({ opencv_heuristic: true, yolo_road_hazard: true })

  // Failure gallery filter
  const [failureCat, setFailureCat] = useState('false_positives')

  // Visual Task Factory (VQA) state
  const [vqaState, setVqaState] = useState(null)
  const [vqaEvalId, setVqaEvalId] = useState('yolo_road_hazard')

  const loadAll = useCallback(async (preferredRunId) => {
    setErr('')
    try {
      const ov = await api.evalOverview()
      setOverview(ov)
      const did = selectedDatasetId || ov.datasets?.[0]?.metadata?.dataset_id || ''
      if (did) {
        setSelectedDatasetId(did)
        const dd = await api.evalDataset(did)
        setDatasetDetail(dd)
        if (!exploreImageId && dd.images?.length) {
          const testImg = dd.images.find((im) => im.split === 'test') || dd.images[0]
          setExploreImageId(testImg.image_id)
        }
      }
      const rid = preferredRunId || selectedRunId || ov.runs?.find((r) => r.status === 'completed')?.run_id || ov.runs?.[0]?.run_id || ''
      if (rid) {
        setSelectedRunId(rid)
        const rd = await api.getRun(rid)
        setRunDetail(rd)
      }
      if (did) {
        const vqaOv = await api.vqaOverview(did)
        setVqaState(vqaOv)
      }
    } catch (e) {
      setErr(e.message)
    }
  }, [selectedDatasetId, selectedRunId, exploreImageId])

  useEffect(() => {
    loadAll()
    // eslint-disable-next-line
  }, [])

  async function onChangeDataset(did) {
    setSelectedDatasetId(did)
    const [dd, vqaOv] = await Promise.all([api.evalDataset(did), api.vqaOverview(did)])
    setDatasetDetail(dd)
    setVqaState(vqaOv)
    if (dd.images?.length) setExploreImageId(dd.images[0].image_id)
  }

  async function generateVqaTasks() {
    setBusy(true)
    setErr('')
    try {
      await api.vqaGenerate({ dataset_id: selectedDatasetId, split })
      const vqaOv = await api.vqaOverview(selectedDatasetId)
      setVqaState(vqaOv)
      setBanner(`Generated verifiable Visual QA tasks for ${selectedDatasetId} (${split}).`)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function runVqaBench(evaluatorId) {
    setBusy(true)
    setErr('')
    try {
      const res = await api.vqaRun({
        dataset_id: selectedDatasetId,
        evaluator_id: evaluatorId || vqaEvalId,
        split,
        conf_threshold: Number(confThr),
      })
      const vqaOv = await api.vqaOverview(selectedDatasetId)
      setVqaState(vqaOv)
      setBanner(
        res.status === 'completed'
          ? `VQA benchmark ${res.evaluator.name}: ${(res.accuracy * 100).toFixed(1)}% accuracy on ${res.total_tasks} tasks.`
          : `VQA evaluator unavailable: ${res.unavailable_reason}`
      )
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function onSelectRun(rid) {
    setSelectedRunId(rid)
    if (!rid) return setRunDetail(null)
    const rd = await api.getRun(rid)
    setRunDetail(rd)
  }

  async function runSingle(modelId) {
    setBusy(true)
    setErr('')
    setBanner('')
    try {
      const res = await api.runEval({
        dataset_id: selectedDatasetId,
        model_id: modelId,
        split,
        iou_threshold: Number(iouThr),
        conf_threshold: Number(confThr),
        collapse_cracks: collapseCracks,
      })
      setBanner(
        res.status === 'completed'
          ? `Completed run ${res.run_id} (${res.model.name})`
          : `Run ${res.run_id} recorded as unavailable: ${res.unavailable_reason}`
      )
      await loadAll(res.run_id)
      setSubTab('performance')
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function runCompareAll() {
    setBusy(true)
    setErr('')
    setBanner('')
    try {
      const cmp = await api.compareModels({
        dataset_id: selectedDatasetId,
        split,
        model_ids: (overview?.models || []).map((m) => m.model_id),
        iou_threshold: Number(iouThr),
        collapse_cracks: collapseCracks,
      })
      const firstCompleted = cmp.runs?.find((r) => r.status === 'completed')?.run_id || cmp.runs?.[0]?.run_id
      setBanner(`Comparison completed across ${cmp.runs?.length || 0} model(s).`)
      await loadAll(firstCompleted)
      setSubTab('compare')
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function runExplore(overrideImageId, overrideFile) {
    setBusy(true)
    setErr('')
    try {
      const useFile = overrideFile !== undefined ? overrideFile : exploreFile
      const useId = useFile ? null : overrideImageId || exploreImageId
      const res = await api.explorePrediction({
        dataset_id: useFile ? null : selectedDatasetId,
        image_id: useId,
        file: useFile,
        iou_threshold: Number(iouThr),
        conf_threshold: Number(confThr),
      })
      setExploreResult(res)
    } catch (e) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  const runsList = overview?.runs || []
  const comparison = overview?.comparison || { runs: [], best_model: null, disagreements: [] }
  const currentMeta = datasetDetail?.metadata
  const currentStats = datasetDetail?.statistics

  const completedMetrics = runDetail?.metrics || null
  const cm = completedMetrics?.confusion_matrix
  const failureItems = useMemo(() => {
    if (!runDetail?.failures) return []
    return runDetail.failures[failureCat] || []
  }, [runDetail, failureCat])

  if (!overview) return <div className="p-6 text-slate-500">Loading Visual AI Evaluation Platform…</div>

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-6">
      {/* Header & Problem Statement */}
      <div className="rounded-xl border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-brand">Track 2 · Visual AI Research &amp; Model Evaluation</div>
            <h1 className="mt-0.5 text-xl font-bold text-slate-900">{overview.taxonomy.research_problem}</h1>
            <p className="mt-1 text-xs text-slate-500">{overview.taxonomy.notes}</p>
          </div>
          {currentMeta?.is_synthetic_sample && (
            <span className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-900">
              Synthetic Sample Fixture Active — for pipeline verification only, not real-world accuracy evidence
            </span>
          )}
        </div>

        {/* Evaluation Controls */}
        <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-100 pt-3 md:grid-cols-6">
          <label className="text-xs">
            <span className="mb-1 block font-medium text-slate-600">Dataset</span>
            <select
              value={selectedDatasetId}
              onChange={(e) => onChangeDataset(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
            >
              {(overview.datasets || []).map((d) => (
                <option key={d.metadata.dataset_id} value={d.metadata.dataset_id}>
                  {d.metadata.dataset_id} ({d.statistics.total_images})
                </option>
              ))}
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-medium text-slate-600">Split (Test Isolated)</span>
            <select value={split} onChange={(e) => setSplit(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm">
              <option value="test">test</option>
              <option value="val">val</option>
              <option value="train">train</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-medium text-slate-600">IoU Threshold</span>
            <select value={iouThr} onChange={(e) => setIouThr(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm">
              <option value={0.5}>0.50</option>
              <option value={0.75}>0.75</option>
              <option value={0.3}>0.30</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="mb-1 block font-medium text-slate-600">Conf Threshold</span>
            <select value={confThr} onChange={(e) => setConfThr(Number(e.target.value))} className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm">
              <option value={0.25}>0.25</option>
              <option value={0.35}>0.35</option>
              <option value={0.5}>0.50</option>
            </select>
          </label>
          <div className="flex items-end">
            <label className="flex items-center gap-1.5 text-xs text-slate-700">
              <input type="checkbox" checked={collapseCracks} onChange={(e) => setCollapseCracks(e.target.checked)} />
              Collapse crack subtypes
            </label>
          </div>
          <div className="flex flex-wrap items-end justify-end gap-2">
            <button
              disabled={busy || !selectedDatasetId}
              onClick={() => runSingle('opencv_heuristic')}
              className="rounded-lg bg-brand px-3 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-40"
            >
              {busy ? 'Running…' : 'Evaluate Baseline'}
            </button>
            <button
              disabled={busy || !selectedDatasetId}
              onClick={runCompareAll}
              className="rounded-lg bg-brand-accent px-3 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-40"
            >
              Compare Models
            </button>
          </div>
        </div>

        {banner && <div className="mt-3 rounded-lg bg-blue-50 px-3 py-2 text-xs text-blue-800">{banner}</div>}
        {err && <div className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700">{err}</div>}
      </div>

      {/* Sub-navigation */}
      <div className="flex flex-wrap gap-1.5">
        {SUB_TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setSubTab(t.id)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              subTab === t.id ? 'bg-brand-dark text-white' : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-100'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* A. DATASET OVERVIEW */}
      {subTab === 'dataset' && datasetDetail && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <MetricCard label="Total Images" value={currentStats.total_images} sub={`${currentStats.negative_images} clean negatives`} />
            <MetricCard label="Annotated Objects" value={currentStats.total_annotations} tone="text-brand-accent" />
            <MetricCard label="Train Split" value={currentStats.split_sizes.train} tone="text-slate-800" />
            <MetricCard label="Validation Split" value={currentStats.split_sizes.val} tone="text-slate-800" />
            <MetricCard label="Test Split (Locked)" value={currentStats.split_sizes.test} tone="text-green-700" />
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-4">
              <h3 className="mb-3 font-semibold text-slate-900">Class Distribution (Annotations &amp; Images)</h3>
              <div className="space-y-3">
                {Object.entries(currentStats.annotations_per_class).map(([cls, count]) => (
                  <HorizontalBar
                    key={cls}
                    label={`${cls} (${currentStats.images_per_class[cls] || 0} images)`}
                    value={count}
                    max={Math.max(1, ...Object.values(currentStats.annotations_per_class))}
                    display={`${count} boxes`}
                  />
                ))}
              </div>
              <div className="mt-4 border-t border-slate-100 pt-3 text-xs text-slate-600">
                <b>Image dimensions:</b> Width {currentStats.dimensions.min_width}–{currentStats.dimensions.max_width}px (median {currentStats.dimensions.median_width}px),
                Height {currentStats.dimensions.min_height}–{currentStats.dimensions.max_height}px (median {currentStats.dimensions.median_height}px).
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-4 text-sm">
              <div className="mb-2 flex items-center justify-between">
                <h3 className="font-semibold text-slate-900">Dataset Metadata, License &amp; Integrity</h3>
                <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${datasetDetail.validation.valid ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'}`}>
                  {datasetDetail.validation.valid ? 'Validation Passed' : 'Validation Failed'}
                </span>
              </div>
              <dl className="grid grid-cols-3 gap-y-1.5 text-xs">
                <dt className="text-slate-500">Name</dt><dd className="col-span-2 font-medium">{currentMeta.name}</dd>
                <dt className="text-slate-500">Version</dt><dd className="col-span-2">{currentMeta.version}</dd>
                <dt className="text-slate-500">Format</dt><dd className="col-span-2">{currentMeta.annotation_format}</dd>
                <dt className="text-slate-500">License</dt><dd className="col-span-2 font-medium">{currentMeta.license}</dd>
                <dt className="text-slate-500">Permitted Use</dt><dd className="col-span-2">{currentMeta.permitted_use}</dd>
                <dt className="text-slate-500">Source URL</dt><dd className="col-span-2 break-all">{currentMeta.source_url}</dd>
                <dt className="text-slate-500">Split Grouping</dt><dd className="col-span-2">{datasetDetail.split_policy.group_by} (leakage groups: {datasetDetail.validation.leakage_groups.length})</dd>
                <dt className="text-slate-500">Duplicates / Corrupt</dt><dd className="col-span-2">{datasetDetail.validation.duplicate_groups.length} dup groups · {datasetDetail.validation.corrupt_files.length} corrupt</dd>
              </dl>
            </section>
          </div>

          <section className="rounded-xl border border-slate-200 bg-white p-4 text-xs">
            <h3 className="mb-2 text-sm font-semibold text-slate-900">Benchmark Visual Classes vs. SafeRoute Application Categories</h3>
            <div className="grid gap-3 md:grid-cols-2">
              <div>
                <div className="mb-1 font-semibold text-slate-700">Benchmark Classes Mapped to SafeRoute</div>
                <ul className="space-y-1 text-slate-600">
                  {Object.entries(overview.taxonomy.benchmark_to_application_mapping).map(([bc, ac]) => (
                    <li key={bc}><code>{bc}</code> &rarr; <code>{ac}</code></li>
                  ))}
                </ul>
              </div>
              <div>
                <div className="mb-1 font-semibold text-slate-700">Application-Only Categories (Not in Default Road-Damage Benchmarks)</div>
                <ul className="space-y-1 text-slate-600">
                  {overview.taxonomy.application_only_without_default_benchmark_support.map((ac) => (
                    <li key={ac}><code>{ac}</code> — requires dedicated annotated dataset or human reporting</li>
                  ))}
                </ul>
              </div>
            </div>
          </section>
        </div>
      )}

      {/* B. MODEL PERFORMANCE */}
      {subTab === 'performance' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4">
            <label className="text-xs">
              <span className="mr-2 font-semibold text-slate-700">Evaluation Run:</span>
              <select
                value={selectedRunId}
                onChange={(e) => onSelectRun(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
              >
                {runsList.length === 0 && <option value="">No evaluation runs recorded yet</option>}
                {runsList.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.model.model_id} ({r.status})
                  </option>
                ))}
              </select>
            </label>
            {runDetail && (
              <div className="flex flex-wrap gap-2 text-xs">
                <span className={`rounded-full px-2.5 py-1 font-semibold ${runDetail.model.is_trained_model ? 'bg-indigo-100 text-indigo-800' : 'bg-slate-100 text-slate-700'}`}>
                  {runDetail.model.is_trained_model ? 'Trained Object Detector' : 'Classical CV Baseline (Non-ML)'}
                </span>
                <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                  Split: {runDetail.split} · IoU &ge; {runDetail.iou_threshold} · Conf &ge; {runDetail.confidence_threshold}
                </span>
              </div>
            )}
          </div>

          {!runDetail ? (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
              No evaluation run selected. Click <b>Evaluate Baseline</b> or <b>Compare Models</b> above to execute a reproducible run.
            </div>
          ) : runDetail.status !== 'completed' ? (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-5 text-sm text-amber-900">
              <div className="font-semibold">Model Unavailable: {runDetail.model.name}</div>
              <p className="mt-1">{runDetail.unavailable_reason}</p>
              {runDetail.setup_instructions && <p className="mt-2 text-xs text-amber-800"><b>Setup path:</b> {runDetail.setup_instructions}</p>}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
                <MetricCard label="Precision" value={fmtPct(completedMetrics.precision)} />
                <MetricCard label="Recall" value={fmtPct(completedMetrics.recall)} />
                <MetricCard label="F1-Score" value={fmtPct(completedMetrics.f1_score)} />
                <MetricCard label="mAP@0.5" value={fmtMetric(completedMetrics['mAP@0.5'])} tone="text-brand-accent" />
                <MetricCard label="mAP@0.5:0.95" value={fmtMetric(completedMetrics['mAP@0.5:0.95'])} />
                <MetricCard
                  label="Latency / Throughput"
                  value={`${fmtMetric(completedMetrics.avg_inference_ms_per_image, 1)} ms`}
                  sub={`${fmtMetric(completedMetrics.throughput_img_per_sec, 1)} img/s`}
                  tone="text-slate-800"
                />
              </div>

              <div className="rounded-lg bg-slate-100 px-3 py-2 text-xs text-slate-600">
                <b>Matching Rule:</b> {completedMetrics.matching_protocol}
                {' '}FP: <b>{completedMetrics.false_positive_count}</b> · FN: <b>{completedMetrics.false_negative_count}</b> · Mean Matched IoU: <b>{fmtMetric(completedMetrics.mean_iou)}</b>.
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <section className="rounded-xl border border-slate-200 bg-white p-4">
                  <h3 className="mb-3 font-semibold text-slate-900">Per-Class Detection Results</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs">
                      <thead className="text-left text-slate-500">
                        <tr>
                          <th className="py-1">Class</th>
                          <th>GT</th>
                          <th>TP</th>
                          <th>FP</th>
                          <th>FN</th>
                          <th>Prec</th>
                          <th>Rec</th>
                          <th>F1</th>
                          <th>AP@0.5</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(completedMetrics.per_class).map(([cls, s]) => (
                          <tr key={cls} className="border-t border-slate-100">
                            <td className="py-1.5 font-medium">{cls}</td>
                            <td>{s.ground_truth_count}</td>
                            <td>{s.tp}</td>
                            <td>{s.fp}</td>
                            <td>{s.fn}</td>
                            <td>{fmtMetric(s.precision)}</td>
                            <td>{fmtMetric(s.recall)}</td>
                            <td>{fmtMetric(s.f1_score)}</td>
                            <td className="font-semibold">{fmtMetric(s['ap@0.5'])}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>

                <section className="rounded-xl border border-slate-200 bg-white p-4">
                  <h3 className="mb-3 font-semibold text-slate-900">Confusion Matrix (Rows = Ground Truth, Cols = Predicted)</h3>
                  {cm && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="text-slate-500">
                            <th className="py-1 text-left">GT \ Pred</th>
                            {cm.col_labels.map((cl) => (
                              <th key={cl} className="px-2 py-1 text-right">{cl}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {cm.row_labels.map((rl) => (
                            <tr key={rl} className="border-t border-slate-100">
                              <td className="py-1.5 font-medium">{rl}</td>
                              {cm.col_labels.map((cl) => (
                                <td key={cl} className={`px-2 py-1.5 text-right ${rl === cl && cm.matrix[rl][cl] > 0 ? 'font-bold text-green-700' : ''}`}>
                                  {cm.matrix[rl][cl]}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>
              </div>
            </>
          )}
        </div>
      )}

      {/* C. MODEL COMPARISON */}
      {subTab === 'compare' && (
        <div className="space-y-4">
          {comparison.best_model ? (
            <div className="rounded-xl border border-green-200 bg-green-50 p-4 text-sm text-green-900">
              <div className="font-semibold">
                Best Evaluated Model: {comparison.best_model.model_name} (mAP@0.5 = {fmtMetric(comparison.best_model['mAP@0.5'])}, F1 = {fmtMetric(comparison.best_model.f1_score)})
              </div>
              <div className="mt-1 text-xs">{comparison.best_model.note}</div>
            </div>
          ) : (
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm text-slate-500">
              No completed runs to compare yet. Click <b>Compare Models</b> above.
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-4">
              <h3 className="mb-3 font-semibold text-slate-900">Registered Detectors &amp; Availability</h3>
              <div className="space-y-3 text-xs">
                {(overview.models || []).map((m) => (
                  <div key={m.model_id} className="rounded-lg border border-slate-100 p-3">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-slate-900">{m.name}</span>
                      <span className={`rounded-full px-2 py-0.5 font-semibold ${m.available ? 'bg-green-100 text-green-800' : 'bg-amber-100 text-amber-800'}`}>
                        {m.available ? 'Available' : 'Unavailable'}
                      </span>
                    </div>
                    <div className="mt-1 text-slate-500">
                      Type: <code>{m.model_type}</code> · Trained: <b>{String(m.is_trained_model)}</b> · Classes: {m.supported_classes.join(', ')}
                    </div>
                    {!m.available && (
                      <div className="mt-2 rounded bg-amber-50 p-2 text-amber-900">
                        <div>{m.unavailable_reason}</div>
                        {m.setup_instructions && <div className="mt-1 opacity-90">{m.setup_instructions}</div>}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-4">
              <h3 className="mb-3 font-semibold text-slate-900">mAP@0.5 &amp; F1 Comparison Chart</h3>
              <div className="space-y-3">
                {comparison.runs.filter((r) => r.status === 'completed').map((r) => (
                  <div key={r.run_id} className="space-y-1.5 rounded-lg border border-slate-100 p-2.5">
                    <div className="text-xs font-semibold text-slate-700">{r.model_name} ({r.split}, {r.run_id.slice(0, 15)})</div>
                    <HorizontalBar label="mAP@0.5" value={r['mAP@0.5'] || 0} display={fmtMetric(r['mAP@0.5'])} color="#E8832A" />
                    <HorizontalBar label="F1-Score" value={r.f1_score || 0} display={fmtMetric(r.f1_score)} color="#1E6FBF" />
                  </div>
                ))}
              </div>
            </section>
          </div>

          <section className="rounded-xl border border-slate-200 bg-white p-4">
            <h3 className="mb-3 font-semibold text-slate-900">Evaluation Runs Comparison Table</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="text-left text-slate-500">
                  <tr>
                    <th className="py-1">Run ID</th>
                    <th>Model</th>
                    <th>Type</th>
                    <th>Status</th>
                    <th>Split</th>
                    <th>Prec</th>
                    <th>Rec</th>
                    <th>F1</th>
                    <th>mAP@0.5</th>
                    <th>ms/img</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.runs.map((r) => (
                    <tr key={r.run_id} className="border-t border-slate-100">
                      <td className="py-1.5 font-mono">{r.run_id.slice(0, 22)}…</td>
                      <td className="font-medium">{r.model_id}</td>
                      <td>{r.model_type}</td>
                      <td>{r.status}</td>
                      <td>{r.split}</td>
                      <td>{fmtMetric(r.precision)}</td>
                      <td>{fmtMetric(r.recall)}</td>
                      <td>{fmtMetric(r.f1_score)}</td>
                      <td className="font-semibold">{fmtMetric(r['mAP@0.5'])}</td>
                      <td>{fmtMetric(r.avg_inference_ms_per_image, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* D. PREDICTION EXPLORER */}
      {subTab === 'explorer' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4">
            <label className="text-xs">
              <span className="mb-1 block font-medium text-slate-600">Select Dataset Image</span>
              <select
                value={exploreImageId}
                onChange={(e) => {
                  setExploreFile(null)
                  setExploreUploadUrl(null)
                  setExploreImageId(e.target.value)
                  runExplore(e.target.value, null)
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm"
              >
                {(datasetDetail?.images || []).map((im) => (
                  <option key={im.image_id} value={im.image_id}>
                    [{im.split}] {im.file_name} ({im.annotations.length} GT)
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs">
              <span className="mb-1 block font-medium text-slate-600">Or Upload Test Image</span>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null
                  setExploreFile(f)
                  setExploreUploadUrl(f ? URL.createObjectURL(f) : null)
                  if (f) runExplore(null, f)
                }}
                className="text-xs"
              />
            </label>
            <button
              onClick={() => runExplore()}
              disabled={busy}
              className="rounded-lg bg-brand px-3 py-1.5 text-xs font-semibold text-white"
            >
              Inspect Image
            </button>
            <div className="ml-auto flex gap-3 text-xs">
              <label className="flex items-center gap-1">
                <input type="checkbox" checked={showGt} onChange={(e) => setShowGt(e.target.checked)} />
                <span className="font-semibold text-green-700">Ground Truth</span>
              </label>
              {(exploreResult?.models || []).map((mr) => (
                <label key={mr.model.model_id} className="flex items-center gap-1">
                  <input
                    type="checkbox"
                    checked={visibleModels[mr.model.model_id] ?? true}
                    onChange={(e) => setVisibleModels((prev) => ({ ...prev, [mr.model.model_id]: e.target.checked }))}
                  />
                  <span>{mr.model.model_id}</span>
                </label>
              ))}
            </div>
          </div>

          {exploreResult && (
            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="relative inline-block w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
                  <img
                    src={exploreUploadUrl || exploreResult.image_url}
                    alt="explored"
                    className="block w-full"
                  />
                  {exploreResult.width > 0 && (
                    <svg
                      viewBox={`0 0 ${exploreResult.width} ${exploreResult.height}`}
                      className="pointer-events-none absolute inset-0 h-full w-full"
                    >
                      {showGt &&
                        exploreResult.ground_truth.map((gt, idx) => {
                          const [x1, y1, x2, y2] = gt.bbox_xyxy
                          return (
                            <g key={`gt-${idx}`}>
                              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke="#22c55e" strokeWidth={3} />
                              <text x={x1 + 4} y={Math.max(14, y1 - 4)} fill="#22c55e" fontSize="14" fontWeight="bold">
                                GT: {gt.class_name}
                              </text>
                            </g>
                          )
                        })}
                      {exploreResult.models.map((mr) => {
                        if (!(visibleModels[mr.model.model_id] ?? true)) return null
                        return mr.predictions.map((p, idx) => {
                          const [x1, y1, x2, y2] = p.bbox_xyxy
                          const matched = (p.same_class_gt_iou ?? 0) >= exploreResult.iou_threshold
                          const stroke = matched ? '#f97316' : '#ef4444'
                          return (
                            <g key={`${mr.model.model_id}-${idx}`}>
                              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={stroke} strokeDasharray="6 3" strokeWidth={2.5} />
                              <text x={x1 + 4} y={Math.min(exploreResult.height - 6, y2 + 15)} fill={stroke} fontSize="13" fontWeight="bold">
                                {p.class_name} {(p.confidence * 100).toFixed(0)}% {p.same_class_gt_iou !== null ? `IoU=${p.same_class_gt_iou.toFixed(2)}` : ''}
                              </text>
                            </g>
                          )
                        })
                      })}
                    </svg>
                  )}
                </div>
                <div className="mt-2 flex gap-4 text-xs text-slate-600">
                  <span className="text-green-700 font-semibold">Green solid = Ground Truth</span>
                  <span className="text-orange-600 font-semibold">Orange dashed = Matched Prediction</span>
                  <span className="text-red-600 font-semibold">Red dashed = False Positive / Low IoU</span>
                </div>
              </div>

              <div className="space-y-3">
                {exploreResult.models.map((mr) => (
                  <div key={mr.model.model_id} className="rounded-xl border border-slate-200 bg-white p-4 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold">{mr.model.name}</span>
                      <span className="text-slate-500">{mr.available ? `${mr.inference_time_ms} ms` : 'Unavailable'}</span>
                    </div>
                    {!mr.available ? (
                      <p className="mt-2 text-amber-800">{mr.error}</p>
                    ) : (
                      <div className="mt-2 space-y-2">
                        {mr.predictions.length === 0 ? (
                          <div className="text-slate-500">No detections above confidence threshold.</div>
                        ) : (
                          mr.predictions.map((p, idx) => (
                            <div key={idx} className="flex items-center justify-between rounded bg-slate-50 px-2.5 py-1.5">
                              <span><b>{p.class_name}</b> · conf {(p.confidence * 100).toFixed(1)}%</span>
                              <span>same-cls IoU: <b>{p.same_class_gt_iou !== null ? p.same_class_gt_iou.toFixed(3) : 'N/A'}</b></span>
                            </div>
                          ))
                        )}
                        {mr.match_summary && (
                          <div className="flex gap-3 pt-1 text-slate-700">
                            <span className="text-green-700">TP: <b>{mr.match_summary.matched_pairs.length}</b></span>
                            <span className="text-red-600">FP: <b>{mr.match_summary.false_positives.length}</b></span>
                            <span className="text-amber-700">FN (Missed): <b>{mr.match_summary.false_negatives.length}</b></span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* E. FAILURE ANALYSIS */}
      {subTab === 'failures' && (
        <div className="space-y-4">
          {!runDetail || runDetail.status !== 'completed' ? (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
              Select a completed evaluation run in tab B (or click <b>Evaluate Baseline</b>) to inspect failure examples and image-condition breakdowns.
            </div>
          ) : (
            <>
              {/* Stratified conditions */}
              <section className="rounded-xl border border-slate-200 bg-white p-4">
                <h3 className="mb-3 font-semibold text-slate-900">Performance Across Image Conditions &amp; Hazard Sizes</h3>
                <div className="grid gap-3 md:grid-cols-3">
                  {Object.entries(runDetail.condition_analysis.stratified_metrics).map(([dim, info]) => (
                    <div key={dim} className="rounded-lg border border-slate-100 p-3 text-xs">
                      <div className="mb-1.5 font-semibold capitalize text-slate-800">{dim.replace('_', ' ')}</div>
                      {info.status !== 'evaluated' ? (
                        <div className="text-amber-700">Unavailable (no ground-truth condition labels in dataset).</div>
                      ) : (
                        <div className="space-y-1">
                          {Object.entries(info.buckets).map(([b, st]) => (
                            <div key={b} className="flex justify-between">
                              <span className="text-slate-600">{b}</span>
                              <span>
                                GT={st.ground_truth_count ?? st.gt} · Rec={fmtPct(st.recall)}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
                {runDetail.condition_analysis.incomplete_analyses?.length > 0 && (
                  <div className="mt-3 rounded-lg bg-amber-50 p-3 text-xs text-amber-900">
                    <b>Incomplete Analyses:</b>{' '}
                    {runDetail.condition_analysis.incomplete_analyses.map((a) => `${a.condition} (${a.reason})`).join(' | ')}
                  </div>
                )}
              </section>

              {/* Failure gallery */}
              <section className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-semibold text-slate-900">Failure &amp; Detection Examples</h3>
                  <div className="flex flex-wrap gap-1">
                    {[
                      ['false_positives', 'False Positives'],
                      ['false_negatives', 'False Negatives'],
                      ['incorrect_class_predictions', 'Incorrect Class'],
                      ['low_confidence_predictions', 'Low Confidence'],
                      ['correct_detections', 'Correct Detections'],
                    ].map(([key, lbl]) => (
                      <button
                        key={key}
                        onClick={() => setFailureCat(key)}
                        className={`rounded-lg px-2.5 py-1 text-xs font-medium ${
                          failureCat === key ? 'bg-brand text-white' : 'bg-slate-100 text-slate-700'
                        }`}
                      >
                        {lbl} ({runDetail.failures[key]?.length || 0})
                      </button>
                    ))}
                  </div>
                </div>

                {failureItems.length === 0 ? (
                  <p className="text-xs text-slate-500">No examples in this category for the current run.</p>
                ) : (
                  <div className="grid gap-3 md:grid-cols-3">
                    {failureItems.map((ex) => {
                      const vis = (runDetail.visualizations || []).find(
                        (v) => v.category === failureCat && v.image_id === ex.image_id
                      )
                      return (
                        <div key={ex.image_id} className="overflow-hidden rounded-lg border border-slate-200 text-xs">
                          {vis ? (
                            <img src={vis.rel_url} alt={ex.image_id} className="w-full" />
                          ) : (
                            <img src={`/api/eval/datasets/${runDetail.dataset.dataset_id}/image/${ex.image_id}`} alt={ex.image_id} className="w-full" />
                          )}
                          <div className="p-2.5">
                            <div className="font-semibold">{ex.image_id}</div>
                            <div className="text-slate-500">
                              {ex.conditions?.lighting || 'n/a'} · {ex.conditions?.blur_level || 'n/a'} · {ex.conditions?.resolution_bucket || 'n/a'}
                            </div>
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </section>
            </>
          )}
        </div>
      )}

      {/* F. EXPORT */}
      {subTab === 'export' && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
          <h3 className="font-semibold text-slate-900">Export Evaluation Artifacts &amp; Research Report</h3>
          {!runDetail ? (
            <p className="text-sm text-slate-500">Select or run an evaluation experiment first.</p>
          ) : (
            <>
              <div className="text-xs text-slate-600">
                Active Run: <code>{runDetail.run_id}</code> · Saved on disk under <code>{runDetail.output_locations.run_dir}</code>
              </div>
              <div className="flex flex-wrap gap-3">
                <a
                  href={api.exportRunUrl(runDetail.run_id, 'json')}
                  download
                  className="rounded-lg bg-brand px-4 py-2 text-xs font-semibold text-white"
                >
                  Download Run JSON
                </a>
                <a
                  href={api.exportRunUrl(runDetail.run_id, 'csv')}
                  download
                  className="rounded-lg bg-brand-dark px-4 py-2 text-xs font-semibold text-white"
                >
                  Download Metrics CSV
                </a>
                <a
                  href={api.exportRunUrl(runDetail.run_id, 'markdown')}
                  download
                  className="rounded-lg bg-brand-accent px-4 py-2 text-xs font-semibold text-white"
                >
                  Download Research Report (.md)
                </a>
              </div>
              {runDetail.visualizations?.length > 0 && (
                <div>
                  <h4 className="mb-2 text-xs font-semibold text-slate-700">Sample Prediction Visualizations</h4>
                  <div className="flex flex-wrap gap-2">
                    {runDetail.visualizations.map((v) => (
                      <a
                        key={v.file_name}
                        href={v.rel_url}
                        download={v.file_name}
                        className="rounded border border-slate-200 px-2.5 py-1 text-xs text-brand hover:bg-slate-50"
                      >
                        {v.file_name}
                      </a>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* G. VISUAL TASK FACTORY (VQA) */}
      {subTab === 'vqa' && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-semibold text-slate-900">Visual Task Factory: Automated Visual QA Generation &amp; Verification</h3>
                <p className="text-xs text-slate-500">
                  Generates visual questions (presence, counting, dominant hazard, spatial quadrant) with deterministic reference answers derived independently from ground-truth boxes.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  disabled={busy}
                  onClick={generateVqaTasks}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold hover:bg-slate-50"
                >
                  Generate Tasks ({split})
                </button>
                <select
                  value={vqaEvalId}
                  onChange={(e) => setVqaEvalId(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  {(vqaState?.evaluators || []).map((ev) => (
                    <option key={ev.evaluator_id} value={ev.evaluator_id}>
                      {ev.name} {ev.available ? '' : '(Unavailable)'}
                    </option>
                  ))}
                </select>
                <button
                  disabled={busy}
                  onClick={() => runVqaBench()}
                  className="rounded-lg bg-brand px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-40"
                >
                  Run VQA Benchmark
                </button>
              </div>
            </div>

            {vqaState?.tasks_summary && (
              <div className="mt-3 grid grid-cols-2 gap-3 border-t border-slate-100 pt-3 md:grid-cols-5">
                <MetricCard label="Generated Tasks" value={vqaState.tasks_summary.total_tasks} />
                {Object.entries(vqaState.tasks_summary.task_type_counts || {}).map(([k, v]) => (
                  <MetricCard key={k} label={k.replace(/_/g, ' ')} value={v} tone="text-slate-800" />
                ))}
              </div>
            )}
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-4">
              <h4 className="mb-3 font-semibold text-slate-900">VQA Benchmark Runs</h4>
              {!(vqaState?.runs?.length) ? (
                <p className="text-xs text-slate-500">No VQA runs yet. Click <b>Run VQA Benchmark</b> above.</p>
              ) : (
                <div className="space-y-2.5 text-xs">
                  {vqaState.runs.map((vr) => (
                    <div key={vr.run_id} className="rounded-lg border border-slate-100 p-3">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold">{vr.evaluator?.name}</span>
                        <span className={`rounded-full px-2 py-0.5 font-semibold ${vr.status === 'completed' ? 'bg-green-100 text-green-800' : 'bg-amber-100 text-amber-800'}`}>
                          {vr.status === 'completed' ? `${(vr.accuracy * 100).toFixed(1)}% acc` : 'Unavailable'}
                        </span>
                      </div>
                      <div className="mt-1 text-slate-500">
                        Dataset: <code>{vr.dataset_id}</code> ({vr.split}) · Tasks: {vr.total_tasks}
                      </div>
                      {vr.per_task_type && Object.keys(vr.per_task_type).length > 0 && (
                        <div className="mt-2 grid grid-cols-2 gap-1.5">
                          {Object.entries(vr.per_task_type).map(([tt, st]) => (
                            <div key={tt} className="rounded bg-slate-50 px-2 py-1">
                              {tt.replace(/_/g, ' ')}: <b>{(st.accuracy * 100).toFixed(1)}%</b> ({st.correct}/{st.count})
                            </div>
                          ))}
                        </div>
                      )}
                      {vr.unavailable_reason && <div className="mt-1 text-amber-800">{vr.unavailable_reason}</div>}
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-4">
              <h4 className="mb-3 font-semibold text-slate-900">Sample Generated Tasks &amp; Reference Answers</h4>
              {!(vqaState?.sample_tasks?.length) ? (
                <p className="text-xs text-slate-500">Click <b>Generate Tasks</b> to inspect generated Visual QA pairs.</p>
              ) : (
                <div className="max-h-96 space-y-2 overflow-y-auto text-xs">
                  {vqaState.sample_tasks.slice(0, 10).map((t) => (
                    <div key={t.task_id} className="rounded-lg border border-slate-100 p-2.5">
                      <div className="flex justify-between text-slate-500">
                        <span className="font-semibold text-brand">{t.task_type}</span>
                        <code>{t.image_id}</code>
                      </div>
                      <div className="mt-1 font-medium text-slate-800">{t.question}</div>
                      <div className="mt-1 text-green-700">
                        Reference Answer: <b>{t.reference_answer}</b> <span className="text-slate-400">({t.verification_rule})</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  )
}
