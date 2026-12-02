import { useEffect, useMemo, useState } from 'react'
import Hydrograph from './Hydrograph'
import MapView from './MapView'
import RiverStage from './RiverStage'
import './App.css'

const number = (value) => (value == null ? '—' : Math.round(value).toLocaleString('en-IN'))

function longDate(iso) {
  if (!iso) return '—'
  return new Date(`${iso}T00:00:00`).toLocaleDateString('en-IN', { day: 'numeric', month: 'long', year: 'numeric' })
}

function dayMonth(iso) {
  return new Date(`${iso}T00:00:00`).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })
}

function signed(value) {
  if (value == null) return '—'
  const rounded = Math.round(value)
  const text = Math.abs(rounded).toLocaleString('en-IN')
  if (rounded > 0) return `+${text}`
  if (rounded < 0) return `−${text}`
  return '0'
}

function TwinState({ day }) {
  const landing = day.landing?.twin
  const inBand = landing && day.flow != null ? day.flow >= landing.low && day.flow <= landing.high : null
  const correction = day.issued?.correction
  let adjustment = 'No forecast issued'
  if (correction != null) {
    adjustment = Math.abs(correction) < 20
      ? 'Tracking the gauge'
      : correction > 0 ? 'Raising the forecast' : 'Lowering the forecast'
  }
  const outlook = day.issued?.alert_twin || 'No forecast'
  let yesterday = 'No forecast from yesterday'
  if (landing) yesterday = inBand ? 'Inside the likely range' : 'Outside the likely range'

  return (
    <section className="twin-state" aria-label="State of the twin">
      <article>
        <span>River now</span>
        <b>{number(day.flow)} m³/s</b>
        <em className={day.observed_alert || ''}>{day.observed_alert || 'No reading'}</em>
      </article>
      <article>
        <span>Twin said yesterday</span>
        <b>{number(landing?.value)} m³/s</b>
        <em className={inBand == null ? '' : inBand ? 'in' : 'out'}>{yesterday}</em>
      </article>
      <article>
        <span>Adjustment today</span>
        <b>{signed(correction)} m³/s</b>
        <em>{adjustment}</em>
      </article>
      <article>
        <span>Next 3 days</span>
        <b className={day.issued?.alert_twin || ''}>{outlook}</b>
        <em>Highest alert the twin is issuing</em>
      </article>
    </section>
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
  const assessment = flood.assessment
  const radar = flood.radar
  const radarStart = radar?.start || '2017-07-23'
  const radarEnd = radar?.end || '2017-08-11'
  const radarLabel = `${longDate(radarStart)} to ${longDate(radarEnd)}`
  const showFlood = Boolean(data.flood) && day.date >= radarStart && day.date <= radarEnd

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
            <div>Gauge {summary.gauge.id} on the {summary.gauge.river}</div>
          </div>
        </section>

        <TwinState day={day} />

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

        <section className="card">
          <h2>River at the gauge</h2>
          <RiverStage
            day={day}
            warning={summary.thresholds.warning}
            danger={summary.thresholds.danger}
            assessment={flood.assessment}
          />
        </section>

        <div className="grid">
          <section className="card">
            <h2>Flow, forecast and band</h2>
            <Hydrograph days={yearDays} selected={day.date} />
            <div className="legend">
              <span><i className="swatch" style={{ background: '#1c2b24' }} /> Observed</span>
              <span><i className="swatch" style={{ background: '#0e6b6b' }} /> Twin, 1 day ahead</span>
              <span><i className="swatch band" /> Likely range</span>
            </div>
          </section>

          <section className="card">
            <h2>Flood water</h2>
            <MapView
              gauge={summary.gauge}
              flood={data.flood}
              showFlood={showFlood}
              day={day}
            />
            <div className="legend">
              <span><i className="swatch flood-danger" /> Sentinel-1 flood water</span>
            </div>
            <p className="note">
              {showFlood
                ? `This polygon is the radar water from ${radarLabel}. The map is fitted to it.`
                : `No radar scene on this day. The water mask covers ${radarLabel} only.`}
              {radar?.area_km2 ? ` Mapped area ${radar.area_km2} km².` : ''}
            </p>
          </section>
        </div>

        <section className="card">
            <h2>The July 2017 flood</h2>
            {assessment && (
              <>
                <div className="event-facts">
                  <article>
                    <span>Notice before the peak</span>
                    <b>{assessment.notice_days} days</b>
                    <em>
                      Issued {longDate(assessment.notice_issued)}. The forecast for the peak day was already {number(assessment.notice_forecast)} m³/s, and 3 days is as far ahead as this model looks.
                    </em>
                  </article>
                  <article>
                    <span>Error on the day of {number(assessment.peak_flow)} m³/s</span>
                    <b>{signed(assessment.peak_error)} m³/s</b>
                    <em>
                      The twin had said {number(assessment.peak_forecast)}. The likely range reached {number(assessment.peak_high)}.
                    </em>
                  </article>
                </div>
                <table>
                  <caption>Rise from 23 to 27 July. The error is the river minus the forecast from the day before.</caption>
                  <thead>
                    <tr>
                      <th>Day</th>
                      <th>River</th>
                      <th>Twin, day before</th>
                      <th>Error</th>
                    </tr>
                  </thead>
                  <tbody>
                    {assessment.rise.map((item) => (
                      <tr key={item.date} className={item.date === assessment.peak_date ? 'peak-row' : ''}>
                        <td>{dayMonth(item.date)}</td>
                        <td>{number(item.flow)}</td>
                        <td>{number(item.forecast)}</td>
                        <td>{signed(item.error)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
        </section>
      </div>
    </div>
  )
}
