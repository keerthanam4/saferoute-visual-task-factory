import { useEffect, useRef } from 'react'
import L from 'leaflet'
import { TYPE_META } from '../api'

window.L = L // leaflet.heat expects a global L

const ROUTE_COLORS = ['#1F9D55', '#E8832A', '#6B7280', '#8E44AD']

function pin(color, label) {
  return L.divIcon({
    className: '',
    html: `<div style="background:${color};color:#fff;width:26px;height:26px;border-radius:50%;border:2px solid #fff;box-shadow:0 1px 4px rgba(0,0,0,.4);display:flex;align-items:center;justify-content:center;font:700 12px sans-serif">${label}</div>`,
    iconSize: [26, 26],
    iconAnchor: [13, 13],
  })
}

export default function MapView({
  center,
  hazards,
  heat,
  showHeat,
  showMarkers,
  routes,
  selectedRoute,
  start,
  end,
  reportPoint,
  pickMode,
  onPick,
}) {
  const el = useRef(null)
  const map = useRef(null)
  const layers = useRef({})
  const pickRef = useRef({ pickMode, onPick })
  pickRef.current = { pickMode, onPick }

  // init once
  useEffect(() => {
    map.current = L.map(el.current, { zoomControl: true }).setView(center, 14)
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors',
    }).addTo(map.current)
    layers.current.markers = L.layerGroup().addTo(map.current)
    layers.current.routes = L.layerGroup().addTo(map.current)
    layers.current.points = L.layerGroup().addTo(map.current)
    map.current.on('click', (e) => {
      const { pickMode: m, onPick: cb } = pickRef.current
      if (m && cb) cb(m, { lat: e.latlng.lat, lng: e.latlng.lng })
    })
    return () => map.current.remove()
    // eslint-disable-next-line
  }, [])

  // cursor feedback
  useEffect(() => {
    if (el.current) el.current.style.cursor = pickMode ? 'crosshair' : ''
  }, [pickMode])

  // hazard markers
  useEffect(() => {
    const g = layers.current.markers
    if (!g) return
    g.clearLayers()
    if (!showMarkers) return
    hazards.forEach((h) => {
      const meta = TYPE_META[h.hazard_type] || { label: h.hazard_type, color: '#666' }
      const m = L.circleMarker([h.lat, h.lng], {
        radius: 5 + h.severity * 1.5,
        color: '#fff',
        weight: 1.5,
        fillColor: meta.color,
        fillOpacity: h.status === 'resolved' ? 0.25 : 0.9,
      })
      const img = h.image_url ? `<img src="${h.image_url}" style="width:160px;border-radius:6px;margin-top:6px"/>` : ''
      const originLabel = h.ai_detected
        ? `AI-detected (${h.model_name || h.source})`
        : h.source === 'seed'
        ? 'Synthetic seed demo'
        : 'Manual citizen report'
      m.bindPopup(
        `<b>${meta.label}</b><br/>Severity ${h.severity}/3 &middot; ${h.status.replace('_', ' ')}` +
          `<br/><span style="color:#475569;font-size:11px">${originLabel} &middot; ${h.review_status?.replace('_', ' ') || 'manual'}</span>` +
          (h.confidence ? `<br/>Detection score ${(h.confidence * 100).toFixed(0)}%` : '') +
          (h.description ? `<br/><i>${h.description}</i>` : '') +
          img
      )
      m.addTo(g)
    })
  }, [hazards, showMarkers])

  // heatmap
  useEffect(() => {
    let cancelled = false
    ;(async () => {
      await import('leaflet.heat')
      if (cancelled || !map.current) return
      if (layers.current.heat) {
        map.current.removeLayer(layers.current.heat)
        layers.current.heat = null
      }
      if (showHeat && heat.length) {
        layers.current.heat = L.heatLayer(heat, {
          radius: 28,
          blur: 22,
          maxZoom: 17,
          gradient: { 0.2: '#fde68a', 0.5: '#fb923c', 0.8: '#ef4444', 1: '#7f1d1d' },
        }).addTo(map.current)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [heat, showHeat])

  // routes
  useEffect(() => {
    const g = layers.current.routes
    if (!g) return
    g.clearLayers()
    if (!routes?.length) return
    const bounds = []
    // draw non-selected first so the selected one is on top
    const order = [...routes].sort((a, b) => (a.id === selectedRoute ? 1 : 0) - (b.id === selectedRoute ? 1 : 0))
    order.forEach((r) => {
      const latlngs = r.coords.map(([lng, lat]) => [lat, lng])
      const sel = r.id === selectedRoute
      const color = r.recommended ? ROUTE_COLORS[0] : ROUTE_COLORS[(r.id % 3) + 1]
      L.polyline(latlngs, { color: '#fff', weight: sel ? 9 : 6, opacity: 0.9 }).addTo(g)
      L.polyline(latlngs, { color, weight: sel ? 5 : 3, opacity: sel ? 1 : 0.7, dashArray: r.recommended ? null : '6 6' }).addTo(g)
      latlngs.forEach((p) => bounds.push(p))
      r.hazards.forEach((h) => {
        if (!sel) return
        L.circleMarker([h.lat, h.lng], { radius: 9, color: '#dc2626', weight: 2, fill: false }).addTo(g)
      })
    })
    if (bounds.length) map.current.fitBounds(bounds, { padding: [40, 40] })
    // fit only when a new route set arrives
    // eslint-disable-next-line
  }, [routes])

  useEffect(() => {
    // re-render emphasis when selection changes without re-fitting the map
    const g = layers.current.routes
    if (!g || !routes?.length) return
    g.clearLayers()
    const order = [...routes].sort((a, b) => (a.id === selectedRoute ? 1 : 0) - (b.id === selectedRoute ? 1 : 0))
    order.forEach((r) => {
      const latlngs = r.coords.map(([lng, lat]) => [lat, lng])
      const sel = r.id === selectedRoute
      const color = r.recommended ? ROUTE_COLORS[0] : ROUTE_COLORS[(r.id % 3) + 1]
      L.polyline(latlngs, { color: '#fff', weight: sel ? 9 : 6, opacity: 0.9 }).addTo(g)
      L.polyline(latlngs, { color, weight: sel ? 5 : 3, opacity: sel ? 1 : 0.7, dashArray: r.recommended ? null : '6 6' }).addTo(g)
      if (sel) r.hazards.forEach((h) => L.circleMarker([h.lat, h.lng], { radius: 9, color: '#dc2626', weight: 2, fill: false }).addTo(g))
    })
    // eslint-disable-next-line
  }, [selectedRoute])

  // start / end / report pins
  useEffect(() => {
    const g = layers.current.points
    if (!g) return
    g.clearLayers()
    if (start) L.marker([start.lat, start.lng], { icon: pin('#1E6FBF', 'A') }).addTo(g)
    if (end) L.marker([end.lat, end.lng], { icon: pin('#E8832A', 'B') }).addTo(g)
    if (reportPoint) L.marker([reportPoint.lat, reportPoint.lng], { icon: pin('#dc2626', '!') }).addTo(g)
  }, [start, end, reportPoint])

  return <div ref={el} className="h-full w-full" />
}
