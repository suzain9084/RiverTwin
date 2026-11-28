import { useEffect, useMemo, useState } from 'react'
import Hydrograph from './Hydrograph'
import MapView from './MapView'
import './App.css'

const number = (value) => (value == null ? '—' : Math.round(value).toLocaleString('en-IN'))

function ScoreTable({ metrics }) {
  const rows = [
    ['Persistence', metrics.persistence],
    ['Open loop', metrics.open_loop],
    ['New reading only', metrics.update_only],
    ['Twin', metrics.twin],
  ]
  return (
    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>1-day NSE</th>
          <th>2-day</th>
          <th>3-day</th>
          <th>1-day RMSE</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, score]) => (
          <tr key={label}>
            <td>{label}</td>
            <td>{score.h1.nse}</td>
            <td>{score.h2.nse}</td>
            <td>{score.h3.nse}</td>
            <td>{number(score.h1.rmse)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function App() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [index, setIndex] = useState(0)

  useEffect(() => {
    fetch('/api/dashboard')
      .then((response) => {
        if (!response.ok) throw new Error('The API has no replay yet. Train it with python -m backend.pipeline.')
        return response.json()
      })
      .then((payload) => {
        setData(payload)
        const peak = payload.summary.flood.peak_date
        const peakIndex = payload.days.findIndex((day) => day.date === peak)
        setIndex(peakIndex >= 0 ? peakIndex : 0)
      })
      .catch((reason) => setError(reason.message))
  }, [])

  const day = data?.days[index]
  const yearDays = useMemo(() => {
    if (!day) return []
    const year = day.date.slice(0, 4)
    return data.days.filter((item) => item.date.startsWith(year))
  }, [data, day])

  if (error) return <div className="status">{error}</div>
  if (!data || !day) return <div className="status">Loading the Gomlai replay…</div>

  const { summary } = data
  const alert = day.issued?.alert_twin || 'Normal'
  const flood = summary.flood

  return (
    <div className="page">
      <div className="wrap">
        <header>
          <h1>{summary.gauge.name}, {summary.gauge.river}</h1>
          <p>
            Flood digital twin for gauge {summary.gauge.id}. Catchment {number(summary.gauge.area_km2)} km².
            Replaying {summary.splits.test}.
          </p>
        </header>

        <section className={`alert ${alert}`}>
          <div>
            <span>Warning issued for the next 3 days</span>
            <strong>{alert}</strong>
          </div>
          <div className="meta">
            <div>{new Date(day.date).toLocaleDateString('en-IN', { day: 'numeric', month: 'long', year: 'numeric' })}</div>
            <div>River today: {day.observed_alert || '—'} · {number(day.flow)} m³/s</div>
            <div>Rain {day.rain} mm · correction {number(day.issued?.correction)} m³/s</div>
          </div>
        </section>

        <div className="controls">
          <input
            type="range"
            min="0"
            max={data.days.length - 1}
            value={index}
            aria-label="Replay date"
            onChange={(event) => setIndex(Number(event.target.value))}
          />
          <input
            type="date"
            value={day.date}
            min={data.days[0].date}
            max={data.days[data.days.length - 1].date}
            onChange={(event) => {
              const next = data.days.findIndex((item) => item.date === event.target.value)
              if (next >= 0) setIndex(next)
            }}
          />
          <button className="jump" type="button" onClick={() => {
            const next = data.days.findIndex((item) => item.date === flood.peak_date)
            if (next >= 0) setIndex(next)
          }}
          >
            Jump to flood peak
          </button>
        </div>

        <div className="grid">
          <section className="card">
            <h2>Flow, forecast and band</h2>
            <Hydrograph days={yearDays} selected={day.date} />
            <div className="legend">
              <span><i className="swatch" style={{ background: '#1c2b24' }} /> Observed</span>
              <span><i className="swatch" style={{ background: '#0e6b6b' }} /> Twin, 1 day ahead</span>
              <span><i className="swatch" style={{ background: '#8aa097' }} /> Open loop</span>
              <span><i className="swatch band" /> Likely range</span>
            </div>
            <div className="horizons">
              {[1, 2, 3].map((horizon) => {
                const forecast = day.issued?.twin?.[`h${horizon}`]
                return (
                  <div className="horizon" key={horizon}>
                    <span>+{horizon} day</span>
                    <b>{number(forecast?.value)} m³/s</b>
                    <span>{forecast ? `${number(forecast.low)} – ${number(forecast.high)}` : '—'}</span>
                  </div>
                )
              })}
            </div>
          </section>

          <section className="card">
            <h2>Catchment</h2>
            <MapView gauge={summary.gauge} catchment={data.catchment} />
            <p className="note">
              Warning at {number(summary.thresholds.warning)} m³/s. Danger at {number(summary.thresholds.danger)} m³/s.
              The twin adds {summary.alpha} of its recent average error to the next forecast.
            </p>
          </section>
        </div>

        <div className="grid">
          <section className="card">
            <h2>Did self-correction help? Test years 2017–2018</h2>
            <ScoreTable metrics={summary.metrics} />
            <p className="note">
              NSE is 1 for a perfect forecast and 0 for a forecast no better than the average flow.
              RMSE is the typical error in m³/s. Open loop never sees a new reading.
              “New reading only” restarts from the gauge each day. The twin does that and then corrects the bias.
            </p>
            <p className="note">
              1-day warnings, twin: {summary.warnings.twin.hits} hits, {summary.warnings.twin.misses} misses, {summary.warnings.twin.false_alarms} false alarms.
              Mean notice {summary.warnings.twin.mean_lead_days} days.
              Open loop: {summary.warnings.open_loop.hits} hits, {summary.warnings.open_loop.misses} misses, {summary.warnings.open_loop.false_alarms} false alarm{summary.warnings.open_loop.false_alarms === 1 ? '' : 's'}.
            </p>
          </section>

          <section className="card">
            <h2>Sentinel-1, {flood.peak_date}</h2>
            <p className="note">
              Peak {number(flood.peak_flow)} m³/s. High flow {flood.high_flow_start} to {flood.high_flow_end}.
              {summary.note}
            </p>
            <ul className="passes">
              {flood.sentinel.passes.map((pass) => (
                <li key={pass.date}>
                  {pass.date} · {pass.satellite} · {pass.days_from_peak > 0 ? `${pass.days_from_peak} days after the peak` : `${Math.abs(pass.days_from_peak)} days before the peak`}
                </li>
              ))}
            </ul>
            <p className="note">{flood.sentinel.method}</p>
          </section>
        </div>
      </div>
    </div>
  )
}
