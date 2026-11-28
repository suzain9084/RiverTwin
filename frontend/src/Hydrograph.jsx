export default function Hydrograph({ days, selected }) {
  const width = 860
  const height = 320
  const pad = { left: 58, right: 12, top: 16, bottom: 28 }
  const values = days.flatMap((day) => [
    day.flow,
    day.landing?.twin?.high,
    day.landing?.open_loop?.high,
  ].filter((value) => value != null))
  const max = Math.max(1, ...values)
  const innerW = width - pad.left - pad.right
  const innerH = height - pad.top - pad.bottom
  const x = (index) => pad.left + (index / Math.max(days.length - 1, 1)) * innerW
  const y = (value) => pad.top + (1 - value / max) * innerH

  const line = (reader) => {
    let penUp = true
    let path = ''
    days.forEach((day, index) => {
      const value = reader(day)
      if (value == null) {
        penUp = true
        return
      }
      path += `${penUp ? 'M' : 'L'}${x(index).toFixed(1)},${y(value).toFixed(1)} `
      penUp = false
    })
    return path.trim()
  }

  const band = days
    .map((day, index) => (day.landing?.twin ? `${x(index).toFixed(1)},${y(day.landing.twin.high).toFixed(1)}` : null))
    .filter(Boolean)
  const bandBack = [...days]
    .reverse()
    .map((day, reversed) => {
      const index = days.length - 1 - reversed
      return day.landing?.twin ? `${x(index).toFixed(1)},${y(day.landing.twin.low).toFixed(1)}` : null
    })
    .filter(Boolean)
  const selectedIndex = days.findIndex((day) => day.date === selected)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((share) => Math.round(max * share))

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="River flow, forecast and uncertainty band">
      {ticks.map((tick) => (
        <g key={tick}>
          <line x1={pad.left} x2={width - pad.right} y1={y(tick)} y2={y(tick)} stroke="#e4ebe6" />
          <text x={pad.left - 8} y={y(tick) + 4} textAnchor="end" fontSize="11" fill="#526158">
            {tick.toLocaleString('en-IN')}
          </text>
        </g>
      ))}
      {band.length > 1 && bandBack.length > 1 && (
        <polygon points={`${band.join(' ')} ${bandBack.join(' ')}`} fill="#b7d4d4" opacity="0.85" />
      )}
      <path d={line((day) => day.landing?.open_loop?.value)} fill="none" stroke="#8aa097" strokeDasharray="5 4" strokeWidth="1.6" />
      <path d={line((day) => day.landing?.twin?.value)} fill="none" stroke="#0e6b6b" strokeWidth="2" />
      <path d={line((day) => day.flow)} fill="none" stroke="#1c2b24" strokeWidth="2" />
      {selectedIndex >= 0 && (
        <line x1={x(selectedIndex)} x2={x(selectedIndex)} y1={pad.top} y2={height - pad.bottom} stroke="#9f1239" strokeWidth="1.4" />
      )}
    </svg>
  )
}
