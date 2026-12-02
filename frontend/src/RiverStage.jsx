import { useEffect, useId, useState } from 'react'

const WATER = {
  Normal: { deep: '#0e4c5a', mid: '#1c7c8a', surface: '#9ad4d4', line: '#e7f6f5', streak: '#083843' },
  Warning: { deep: '#6b4e28', mid: '#a8833f', surface: '#ead7a6', line: '#fbf6ea', streak: '#4a3518' },
  Danger: { deep: '#5a3128', mid: '#9a5342', surface: '#e0b09f', line: '#f8f1ec', streak: '#3d1e18' },
}

const TREES = [
  [168, 0.9],
  [230, 1.2],
  [292, 0.78],
  [354, 1.35],
  [424, 0.95],
  [490, 1.25],
  [552, 0.85],
]

function stageFraction(flow, warning, danger) {
  if (flow == null || !Number.isFinite(flow)) return 0
  const value = Math.max(flow, 0)
  if (value <= warning) {
    const span = Math.log1p(warning)
    return span === 0 ? 0 : 0.62 * (Math.log1p(value) / span)
  }
  if (value <= danger) {
    return 0.62 + 0.22 * ((value - warning) / (danger - warning))
  }
  return 0.84 + 0.16 * Math.min((value - danger) / danger, 1)
}

function alertOf(flow, warning, danger) {
  if (flow == null || !Number.isFinite(flow)) return null
  if (flow >= danger) return 'Danger'
  if (flow >= warning) return 'Warning'
  return 'Normal'
}

function surfaceY(fraction) {
  const far = 156
  const near = 266
  if (fraction <= 0.84) return near - (fraction / 0.84) * (near - far)
  return far - Math.min((fraction - 0.84) / 0.16, 1.2) * 34
}

function wave(y, from, to, amplitude, segment) {
  let path = `M ${from} ${y}`
  let flip = false
  for (let x = from; x < to; x += segment) {
    path += ` q ${segment / 2} ${flip ? amplitude : -amplitude} ${segment} 0`
    flip = !flip
  }
  return path
}

function sheet(y) {
  return `${wave(y, -20, 700, 3.2, 46)} L 700 340 L -20 340 Z`
}

const number = (value) => (value == null ? '—' : Math.round(value).toLocaleString('en-IN'))

function signed(value) {
  if (value == null) return '—'
  const rounded = Math.round(value)
  const text = Math.abs(rounded).toLocaleString('en-IN')
  if (rounded > 0) return `+${text}`
  if (rounded < 0) return `−${text}`
  return '0'
}

function useStillWater() {
  const [still, setStill] = useState(false)
  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)')
    const apply = () => setStill(media.matches)
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [])
  return still
}

function Crown({ x, scale }) {
  return (
    <g>
      <ellipse cx={x} cy={148} rx={16 * scale} ry={22 * scale} fill="#2d6a3e" />
      <ellipse cx={x - 10 * scale} cy={156} rx={11 * scale} ry={14 * scale} fill="#3d7d4b" />
      <ellipse cx={x + 11 * scale} cy={154} rx={10 * scale} ry={13 * scale} fill="#245232" />
    </g>
  )
}

function Reach({ title, flow, low, high, warning, danger, staff }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, '')
  const still = useStillWater()
  const alert = alertOf(flow, warning, danger)
  const palette = WATER[alert] || WATER.Normal
  const fraction = stageFraction(flow, warning, danger)
  const surface = flow == null ? 266 : surfaceY(fraction)
  const highY = high == null ? null : surfaceY(stageFraction(high, warning, danger))
  const lowY = low == null ? null : surfaceY(stageFraction(low, warning, danger))
  const warningY = surfaceY(0.62)
  const dangerY = surfaceY(0.84)
  const duration = alert === 'Danger' ? '1.15s' : alert === 'Warning' ? '1.9s' : '3.2s'
  const overbank = surface < 148

  return (
    <div className={`reach-card ${staff ? 'hero' : ''}`}>
      <div className="reach-frame">
        <svg className="reach" viewBox="0 0 640 320" role="img" aria-label={`${title}. ${number(flow)} cubic metres per second. ${alert || 'No reading'}.`}>
          <defs>
            <linearGradient id={`sky-${id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="#c5e6ee" />
              <stop offset="1" stopColor="#f6f1e4" />
            </linearGradient>
            <linearGradient id={`water-${id}`} x1="0" y1={surface} x2="0" y2="320" gradientUnits="userSpaceOnUse">
              <stop offset="0" stopColor={palette.surface} />
              <stop offset="0.28" stopColor={palette.mid} />
              <stop offset="1" stopColor={palette.deep} />
            </linearGradient>
            <clipPath id={`wet-${id}`}>
              <path d={sheet(surface)} />
            </clipPath>
            <clipPath id={`above-${id}`}>
              <rect x="0" y="0" width="640" height={Math.max(surface, 0)} />
            </clipPath>
          </defs>

          <rect width="640" height="320" fill={`url(#sky-${id})`} />
          <circle cx="548" cy="58" r="22" fill="#fff4d2" />
          <ellipse cx="90" cy="154" rx="150" ry="42" fill="#b7d0a4" />
          <ellipse cx="330" cy="160" rx="230" ry="50" fill="#8fb48a" />
          <ellipse cx="540" cy="156" rx="170" ry="44" fill="#a3c498" />

          <path d="M0 168 Q160 150 320 164 T640 156 L640 320 L0 320 Z" fill="#d5c6ae" />
          <path d="M0 150 Q80 138 160 148 T320 140 T480 150 T640 142 L640 176 Q480 188 320 178 T0 186 Z" fill="#3f7a49" />
          <path d="M0 172 Q160 160 320 170 T640 164 L640 188 Q320 200 0 190 Z" fill="#6d543c" />

          {TREES.map(([x, scale]) => (
            <rect key={`trunk-${x}`} x={x - 2.2} y={162} width={4.4} height={26} rx="1" fill="#5c4332" />
          ))}

          {flow != null && highY != null && lowY != null && lowY - highY > 6 && (
            <path d={sheet(highY)} fill={palette.mid} opacity="0.28" />
          )}

          {flow != null && (
            <g clipPath={`url(#wet-${id})`}>
              <path d={sheet(surface)} fill={`url(#water-${id})`} />
              {[0, 1].map((layer) => (
                <g key={layer} opacity={layer === 0 ? 0.55 : 0.35}>
                  {!still && (
                    <animateTransform
                      attributeName="transform"
                      type="translate"
                      from="0 0"
                      to={layer === 0 ? '-72 0' : '-108 0'}
                      dur={layer === 0 ? duration : alert === 'Danger' ? '1.7s' : '4.4s'}
                      repeatCount="indefinite"
                    />
                  )}
                  {Array.from({ length: 11 }, (_, index) => {
                    const y = 150 + index * 16
                    if (y < surface - 8) return null
                    const light = index % 2 === 0
                    return (
                      <path
                        key={y}
                        d={wave(y + layer * 6, -120, 860, light ? 2.4 : 4.2, layer === 0 ? 36 : 54)}
                        fill="none"
                        stroke={light ? palette.line : palette.streak}
                        strokeWidth={light ? 1.6 : 2.2}
                        strokeLinecap="round"
                        opacity={light ? 0.75 : 0.28}
                      />
                    )
                  })}
                  {Array.from({ length: 12 }, (_, index) => (
                    <ellipse
                      key={index}
                      cx={-72 + index * 72}
                      cy={surface + 10 + (index % 3) * 14}
                      rx={alert === 'Danger' ? 11 : 8}
                      ry="2.3"
                      fill={palette.line}
                      opacity={alert === 'Danger' ? 0.7 : 0.45}
                    />
                  ))}
                </g>
              ))}
            </g>
          )}

          {flow != null && <path d={wave(surface, -20, 700, 3.2, 46)} fill="none" stroke={palette.line} strokeWidth="2.4" opacity="0.9" />}

          <path d={overbank
            ? 'M0 292 Q320 280 640 294 L640 320 L0 320 Z'
            : 'M0 262 Q150 246 300 258 T640 250 L640 320 L0 320 Z'} fill={overbank ? '#245636' : '#2f6b40'} />
          {!overbank && (
            <g>
              <path d="M0 268 Q150 254 300 264 T640 256" fill="none" stroke="#8fbf78" strokeWidth="3" opacity="0.7" />
              <path d="M40 276 q6 -18 1 -30 M52 278 q10 -20 2 -34 M28 274 q-4 -16 2 -26" fill="none" stroke="#1e4d30" strokeWidth="1.5" />
              <path d="M590 274 q8 -22 2 -36 M604 276 q12 -18 4 -32 M576 272 q-6 -16 1 -28" fill="none" stroke="#1e4d30" strokeWidth="1.5" />
            </g>
          )}

          <g clipPath={`url(#above-${id})`}>
            {TREES.map(([x, scale]) => <Crown key={`crown-${x}`} x={x} scale={scale} />)}
          </g>

          {staff && (
            <g>
              <rect x="46" y="128" width="8" height="168" rx="2" fill="#6a442c" />
              <rect x="43" y="124" width="14" height="8" rx="2" fill="#8a5a38" />
              <line x1="40" x2="68" y1={warningY} y2={warningY} stroke="#fffaf3" strokeWidth="5" />
              <line x1="40" x2="68" y1={dangerY} y2={dangerY} stroke="#fffaf3" strokeWidth="5" />
              <line x1="42" x2="66" y1={warningY} y2={warningY} stroke="#9a6700" strokeWidth="2" />
              <line x1="42" x2="66" y1={dangerY} y2={dangerY} stroke="#9f1239" strokeWidth="2" />
              <text x="74" y={warningY + 4} fontSize="13" fill="#9a6700">Warning</text>
              <text x="74" y={dangerY + 4} fontSize="13" fill="#9f1239">Danger</text>
            </g>
          )}
        </svg>
      </div>
      <div className="reach-meta">
        <span>{title}</span>
        <b>{number(flow)} <small>m³/s</small></b>
        <em className={alert || ''}>{alert || 'No reading'}</em>
      </div>
    </div>
  )
}

export default function RiverStage({ day, warning, danger, assessment }) {
  const forecasts = [1, 2, 3].map((horizon) => {
    const forecast = day.issued?.twin?.[`h${horizon}`]
    return {
      key: `h${horizon}`,
      title: `+${horizon} day`,
      flow: forecast?.value ?? null,
      low: forecast?.low ?? null,
      high: forecast?.high ?? null,
    }
  })

  const riseToday = assessment?.rise?.find((item) => item.date === day.date)

  return (
    <figure className="river">
      <Reach title="Today" flow={day.flow} warning={warning} danger={danger} staff />
      <div className="river-forecasts">
        {forecasts.map((forecast) => (
          <Reach key={forecast.key} {...forecast} warning={warning} danger={danger} />
        ))}
      </div>
      {assessment && (
        <p className="peak-miss">
          <b>
            Peak on 27 July: the twin said {number(assessment.peak_forecast)} m³/s the day before.
            The river was {number(assessment.peak_flow)}. The miss was {signed(assessment.peak_error)} m³/s.
          </b>
          The likely range that day reached {number(assessment.peak_low)}–{number(assessment.peak_high)} m³/s, and the peak sits outside it.
          {riseToday && riseToday.date !== assessment.peak_date && (
            <> On this day the river was {number(riseToday.flow)} and yesterday’s forecast was {number(riseToday.forecast)}, a miss of {signed(riseToday.error)} m³/s.</>
          )}
        </p>
      )}
      <figcaption className="note">
        Looking across the Brahmani. The waterline is that day’s stage, and the current runs faster as the alert rises.
        The post marks warning and danger, at {number(warning)} and {number(danger)} m³/s.
      </figcaption>
    </figure>
  )
}
