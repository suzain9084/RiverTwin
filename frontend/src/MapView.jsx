import { useEffect, useRef } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'

const ALERT_COLOR = {
  Normal: '#3f6212',
  Warning: '#9a6700',
  Danger: '#9f1239',
}

function escapeHtml(value) {
  return String(value ?? '—').replace(/[&<>"']/g, (character) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[character]))
}

const number = (value) => (value == null ? '—' : Math.round(value).toLocaleString('en-IN'))

function move(lat, lon, eastKm, northKm) {
  return [
    lat + northKm / 111,
    lon + eastKm / (111 * Math.cos((lat * Math.PI) / 180)),
  ]
}

function reachBounds(gauge) {
  const south = move(gauge.lat, gauge.lon, 0, -16)
  const north = move(gauge.lat, gauge.lon, 0, 22)
  const west = move(gauge.lat, gauge.lon, -14, 0)
  const east = move(gauge.lat, gauge.lon, 14, 0)
  return L.latLngBounds([south, north, west, east])
}

function popupHtml(gauge, day, showFlood) {
  const landing = day.landing?.twin
  let yesterday = 'No forecast from yesterday'
  if (landing && day.flow != null) {
    const inside = day.flow >= landing.low && day.flow <= landing.high
    yesterday = `${number(landing.value)} m³/s · ${inside ? 'inside' : 'outside'} the likely range`
  } else if (landing) {
    yesterday = `${number(landing.value)} m³/s`
  }
  const ground = showFlood
    ? 'Sentinel-1 flood water, 23 July to 11 August 2017'
    : 'No radar scene on this day'
  return [
    `<strong>${escapeHtml(gauge.name)} on the ${escapeHtml(gauge.river)}</strong>`,
    `Observed today: ${escapeHtml(number(day.flow))} m³/s · ${escapeHtml(day.observed_alert || '—')}`,
    `Flood water: ${escapeHtml(ground)}`,
    `Twin said yesterday: ${escapeHtml(yesterday)}`,
    `Rain: ${escapeHtml(day.rain)} mm`,
  ].join('<br>')
}

export default function MapView({ gauge, flood, showFlood, day }) {
  const el = useRef(null)
  const mapRef = useRef(null)
  const floodRef = useRef(null)
  const markerRef = useRef(null)

  useEffect(() => {
    if (!el.current || mapRef.current || !gauge) return undefined
    const map = L.map(el.current, { scrollWheelZoom: false }).setView([gauge.lat, gauge.lon], 11)
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap',
    }).addTo(map)
    floodRef.current = L.geoJSON(flood || { type: 'FeatureCollection', features: [] }, {
      style: {
        color: '#9f1239',
        weight: 1.5,
        fillColor: '#9f1239',
        fillOpacity: 0.45,
      },
    }).addTo(map)
    markerRef.current = L.circleMarker([gauge.lat, gauge.lon], {
      radius: 7,
      color: '#ffffff',
      weight: 2,
      fillColor: ALERT_COLOR.Normal,
      fillOpacity: 1,
    }).addTo(map)
    markerRef.current.bindPopup('')
    map.fitBounds(reachBounds(gauge), { padding: [18, 18], maxZoom: 12, animate: false })
    mapRef.current = map
    const timer = setTimeout(() => map.invalidateSize(), 150)
    return () => {
      clearTimeout(timer)
      map.remove()
      mapRef.current = null
      floodRef.current = null
      markerRef.current = null
    }
  }, [gauge, flood])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !floodRef.current || !markerRef.current || !day) return undefined
    const alert = day.observed_alert || 'Normal'
    const bounds = showFlood ? floodRef.current.getBounds() : reachBounds(gauge)
    floodRef.current.setStyle({
      opacity: showFlood ? 1 : 0,
      fillOpacity: showFlood ? 0.45 : 0,
    })
    markerRef.current.setStyle({ fillColor: ALERT_COLOR[alert] || ALERT_COLOR.Normal })
    markerRef.current.setRadius(alert === 'Danger' ? 9 : alert === 'Warning' ? 8 : 6)
    markerRef.current.setPopupContent(popupHtml(gauge, day, showFlood))
    const frame = () => {
      map.invalidateSize()
      if (bounds && bounds.isValid()) map.fitBounds(bounds, { padding: [28, 28], maxZoom: 13, animate: false })
    }
    frame()
    const timer = setTimeout(frame, 180)
    return () => clearTimeout(timer)
  }, [day, gauge, showFlood])

  return <div ref={el} className="map" />
}
