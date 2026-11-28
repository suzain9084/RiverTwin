import { useEffect, useRef } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'

export default function MapView({ gauge, catchment }) {
  const el = useRef(null)
  const mapRef = useRef(null)

  useEffect(() => {
    if (!el.current || mapRef.current || !gauge || !catchment) return undefined
    const map = L.map(el.current, { scrollWheelZoom: false }).setView([gauge.lat, gauge.lon], 7)
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap',
    }).addTo(map)
    const layer = L.geoJSON(catchment, {
      style: { color: '#0e6b6b', weight: 2, fillColor: '#0e6b6b', fillOpacity: 0.12 },
    }).addTo(map)
    L.circleMarker([gauge.lat, gauge.lon], {
      radius: 7,
      color: '#9f1239',
      fillColor: '#9f1239',
      fillOpacity: 1,
    }).addTo(map).bindPopup(`${gauge.name} on the ${gauge.river}`)
    map.fitBounds(layer.getBounds(), { padding: [16, 16] })
    mapRef.current = map
    const timer = setTimeout(() => map.invalidateSize(), 150)
    return () => {
      clearTimeout(timer)
      map.remove()
      mapRef.current = null
    }
  }, [gauge, catchment])

  return <div ref={el} className="map" />
}
