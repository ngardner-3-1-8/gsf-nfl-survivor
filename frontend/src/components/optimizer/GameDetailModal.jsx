import { useEffect, useState } from 'react'
import { fetchGameDetail } from '../../api/client'

// ── small presentational helpers ──────────────────────────────────────────
const fmtSpread = (v) =>
  v == null ? '—' : (v > 0 ? `+${v}` : `${v}`)
const fmtML = (v) =>
  v == null ? '—' : (v > 0 ? `+${Math.round(v)}` : `${Math.round(v)}`)
const fmtPct = (v) =>
  v == null ? '—' : `${(v * 100).toFixed(1)}%`
const fmtNum = (v, d = 1) =>
  v == null ? '—' : Number(v).toFixed(d)

function Section({ title, children }) {
  return (
    <div className="border-t border-gray-800 pt-3 mt-3 first:border-t-0 first:pt-0 first:mt-0">
      <h4 className="text-xs font-semibold text-gray-400 uppercase tracking-wide mb-2">{title}</h4>
      {children}
    </div>
  )
}

function Row({ label, value, tone }) {
  return (
    <div className="flex items-center justify-between py-1 text-sm">
      <span className="text-gray-400">{label}</span>
      <span className={`font-mono ${tone || 'text-gray-200'}`}>{value}</span>
    </div>
  )
}

// A situational "spot" chip — only renders when the flag is meaningfully set.
function Spot({ active, children, tone = 'amber' }) {
  if (!active) return null
  const styles = {
    amber: 'bg-amber-950/40 text-amber-300 border-amber-800/50',
    red: 'bg-red-950/40 text-red-300 border-red-800/50',
    blue: 'bg-blue-950/40 text-blue-300 border-blue-800/50',
    green: 'bg-green-950/40 text-green-300 border-green-800/50',
  }
  return (
    <span className={`text-xs px-2 py-1 rounded-md border ${styles[tone]}`}>{children}</span>
  )
}

// A chip for one active situational bucket, tinted by the team's historical ATS
// cover in that spot (neutral unless the sample is large enough to be telling).
function SpotChip({ team, block }) {
  const rec = (block.team && block.team.n >= 8) ? block.team
    : (block.league && block.league.n >= 20 ? block.league : null)
  const ats = rec?.ats?.pct
  const tone = ats == null ? 'slate' : ats >= 0.55 ? 'green' : ats <= 0.45 ? 'red' : 'slate'
  const styles = {
    green: 'bg-green-950/40 text-green-300 border-green-800/50',
    red: 'bg-red-950/40 text-red-300 border-red-800/50',
    slate: 'bg-slate-800/60 text-slate-300 border-slate-700/60',
  }
  const fmtRec = (r) => r
    ? `${r.ats.w}-${r.ats.l} ATS · ${r.total.o}-${r.total.u} O/U · ${r.su.w}-${r.su.l} SU (n=${r.n})`
    : '—'
  const title = `League: ${fmtRec(block.league)}`
    + (block.team ? `\n${team}: ${fmtRec(block.team)}` : '')
  return (
    <span title={title} className={`text-xs px-2 py-1 rounded-md border ${styles[tone]}`}>
      {block.label}
    </span>
  )
}

function Unavailable({ children }) {
  return <p className="text-xs text-gray-600 italic">{children}</p>
}

// Segmented control for the historical / QB time window.
function RangeToggle({ value, onChange, ranges }) {
  return (
    <div className="flex flex-wrap gap-1">
      {ranges.map((r) => (
        <button
          key={r.key}
          onClick={() => onChange(r.key)}
          className={`text-xs px-2.5 py-1 rounded-md border transition-colors ${
            value === r.key
              ? 'bg-green-900/50 text-green-200 border-green-600'
              : 'bg-gray-800/60 text-gray-400 border-gray-700 hover:text-gray-200'
          }`}
        >
          {r.label}
        </button>
      ))}
    </div>
  )
}

const DEFAULT_RANGES = [
  { key: 'all_time', label: 'All time' },
  { key: 'last5', label: 'Last 5 yrs' },
  { key: 'last3', label: 'Last 3 yrs' },
  { key: 'this_year', label: 'This year' },
]

const STATUS_TONE = {
  IR: 'text-red-500',
  'IR-R': 'text-red-400',
  PUP: 'text-red-400',
  NFI: 'text-red-400',
  SUS: 'text-purple-400',
  EXE: 'text-purple-400',
  DNR: 'text-purple-400',
  Reserve: 'text-red-400',
  Out: 'text-red-400',
  Doubtful: 'text-orange-400',
  Questionable: 'text-yellow-400',
}

function fmtPts(x) {
  // Display from the team's point of view: negative = rating weakened.
  const v = -Number(x || 0)
  return `${v >= 0 ? '+' : '\u2212'}${Math.abs(v).toFixed(1)}`
}

function InjuryImpact({ impact }) {
  if (!impact) return null
  const players = (impact.players || []).filter((p) => Math.abs(p.pts) >= 0.05)
  const net = -Number(impact.net_pts || 0)
  const top = players.slice(0, 6)
  return (
    <div className="mb-1.5 rounded bg-gray-800/40 px-2 py-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className="text-gray-400">Injury-adj. rating</span>
        <span className={net < -0.05 ? 'text-red-400 font-medium' : net > 0.05 ? 'text-emerald-400 font-medium' : 'text-gray-400'}>
          {fmtPts(impact.net_pts)} pts
        </span>
      </div>
      <div className="text-[10px] text-gray-500 mb-1">
        off {fmtPts(impact.offense_pts)} · def {fmtPts(impact.defense_pts)}
      </div>
      {top.length > 0 && (
        <ul className="flex flex-col gap-0.5">
          {top.map((p, i) => (
            <li key={i} className="text-[10px] flex items-center justify-between gap-2">
              <span className="text-gray-400 truncate">
                {p.name} <span className="text-gray-600">({p.pos})</span>
                {p.kind === 'signing'
                  ? <span className="text-emerald-500/80"> new · {Math.round((p.ramp ?? 1) * 100)}% ramped</span>
                  : p.kind === 'return'
                  ? <span className="text-emerald-500/80"> back</span>
                  : p.decay != null ? <span className="text-gray-600"> · {Math.round((1 - p.decay) * 100)}% priced in</span> : null}
              </span>
              <span className={`flex-shrink-0 ${p.kind === 'out' ? 'text-red-400' : 'text-emerald-400'}`}>
                {fmtPts(p.pts)}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function InjuryList({ label, data }) {
  const players = data?.players || []
  return (
    <div>
      <div className="flex items-center justify-between mb-1">
        <span className="text-xs font-medium text-gray-300">{label}</span>
        {data && (
          <span className="text-xs text-gray-500">
            {data.reserve ? `${data.reserve} IR/res · ` : ''}{data.out_doubtful} out/dbt · {data.questionable} quest.
          </span>
        )}
      </div>
      <InjuryImpact impact={data?.impact} />
      {players.length === 0 ? (
        <p className="text-xs text-gray-600 italic">No injuries reported</p>
      ) : (
        <ul className="flex flex-col gap-0.5">
          {players.map((p, i) => (
            <li key={i} className="text-xs flex items-center justify-between gap-2">
              <span className="text-gray-300 truncate">
                {p.name} <span className="text-gray-500">({p.pos})</span>
                {p.injury ? <span className="text-gray-600"> — {p.injury}</span> : null}
              </span>
              <span className={`flex-shrink-0 font-medium ${STATUS_TONE[p.status] || 'text-gray-400'}`}>
                {p.status}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function playoffLabel(p) {
  if (p.clinched_bye) return { text: 'Clinched #1 seed / bye', tone: 'text-amber-400' }
  if (p.clinched_division) return { text: 'Clinched division', tone: 'text-emerald-400' }
  if (p.clinched_berth) return { text: 'Clinched berth', tone: 'text-emerald-400' }
  if (p.eliminated) return { text: 'Eliminated', tone: 'text-red-400' }
  if (p.seed_locked) return { text: 'Seed locked', tone: 'text-sky-400' }
  if (p.seed) return { text: 'In playoff position', tone: 'text-gray-300' }
  return { text: 'In the hunt', tone: 'text-gray-500' }
}

const SCENARIO_LABEL = {
  clinched_bye: '#1 seed / bye teams',
  seed_locked: 'Seed-locked teams',
  eliminated: 'Eliminated teams',
  clinched_division: 'Division-clinched teams',
  playing_for_seed: 'Teams playing for seeding',
}

function PlayoffStatus({ label, p }) {
  if (!p) return null
  const s = playoffLabel(p)
  const rec = p.scenario_record
  const showRec = rec && SCENARIO_LABEL[p.scenario]
  const span = p.scenario_span ? (p.scenario_span[0] === p.scenario_span[1]
    ? `${p.scenario_span[0]}` : `${p.scenario_span[0]}-${String(p.scenario_span[1]).slice(2)}`) : null
  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex items-center justify-between text-xs gap-2">
        <span className="text-gray-300 flex-shrink-0">{label}</span>
        <span className="flex items-center gap-2 flex-wrap justify-end">
          {p.seed ? <span className="text-gray-400 font-mono">#{p.seed}</span> : null}
          <span className={s.tone}>{s.text}</span>
          {p.motivation_reason ? (
            <span className={p.motivation_pts > 0 ? 'text-red-400' : 'text-emerald-400'} title={p.motivation_reason}>
              {fmtPts(p.motivation_pts)} pts
            </span>
          ) : null}
        </span>
      </div>
      {showRec ? (
        <div className="text-[10px] text-gray-500 text-right">
          {SCENARIO_LABEL[p.scenario]}{span ? ` (${span})` : ''}: {rec.su_pct}% SU · {rec.cover_pct}% ATS
          {rec.avg_ats_pts != null ? ` · ${rec.avg_ats_pts > 0 ? '+' : ''}${rec.avg_ats_pts} vs spread` : ''}
          {rec.games != null ? ` · n=${rec.games}` : ''}
        </div>
      ) : null}
    </div>
  )
}

// One historical-record cell: "12-8 · 60%" (pct tinted when meaningful).
function Rec({ w, l, pct }) {
  if (w == null) return <span className="text-gray-600">—</span>
  const tone = pct == null ? 'text-gray-400'
    : pct >= 0.55 ? 'text-green-400'
    : pct <= 0.45 ? 'text-red-400' : 'text-gray-300'
  return (
    <span className={tone}>
      {w}-{l}{pct != null ? ` · ${Math.round(pct * 100)}%` : ''}
    </span>
  )
}

function SplitRow({ scope, rec }) {
  if (!rec) {
    return (
      <tr className="text-gray-600">
        <td className="pr-2 py-0.5">{scope}</td>
        <td colSpan={3} className="text-center italic">no games</td>
      </tr>
    )
  }
  return (
    <tr>
      <td className="pr-2 py-0.5 text-gray-400">{scope} <span className="text-gray-600">(n={rec.n})</span></td>
      <td className="px-1 text-right font-mono"><Rec w={rec.ats.w} l={rec.ats.l} pct={rec.ats.pct} /></td>
      <td className="px-1 text-right font-mono"><Rec w={rec.total.o} l={rec.total.u} pct={rec.total.over_pct} /></td>
      <td className="px-1 text-right font-mono"><Rec w={rec.su.w} l={rec.su.l} pct={rec.su.pct} /></td>
    </tr>
  )
}

function SplitBlock({ block, team }) {
  return (
    <div>
      <div className="text-xs font-medium text-gray-300 mb-0.5">{block.label}</div>
      <table className="w-full text-[11px]">
        <thead>
          <tr className="text-gray-600">
            <th className="text-left font-normal pr-2"> </th>
            <th className="font-normal px-1 text-right">ATS</th>
            <th className="font-normal px-1 text-right">O/U</th>
            <th className="font-normal px-1 text-right">SU</th>
          </tr>
        </thead>
        <tbody>
          <SplitRow scope="League" rec={block.league} />
          <SplitRow scope={team} rec={block.team} />
        </tbody>
      </table>
    </div>
  )
}

function QBStatLine({ s }) {
  // Secondary stat line shared by baseline + condition rows.
  return (
    <span className="text-gray-500">
      {s.ypa} Y/A · {Math.round(s.comp_pct * 100)}% · {s.td_pg}/{s.int_pg} TD/INT
      {s.epa_play != null ? ` · ${s.epa_play} EPA/play` : ''}
    </span>
  )
}

function QBWeather({ data }) {
  const o = data.overall
  return (
    <div className="flex flex-col gap-2 text-xs">
      {o && (
        <div>
          <div className="flex items-center justify-between">
            <span className="text-gray-400">Overall <span className="text-gray-600">({o.n} gm)</span></span>
            <span className="font-mono text-gray-200">{o.rating} rtg</span>
          </div>
          <div className="text-[11px]"><QBStatLine s={o} /></div>
        </div>
      )}
      {data.conditions.length === 0 ? (
        <p className="text-[11px] text-gray-600 italic">No notable weather expected for this game.</p>
      ) : (
        data.conditions.map((c) => {
          const s = c.split
          const delta = o && s.rating != null && o.rating != null ? s.rating - o.rating : null
          const dTone = delta == null ? 'text-gray-500' : delta >= 0 ? 'text-green-400' : 'text-red-400'
          return (
            <div key={c.key} className="pt-1 border-t border-gray-800/60">
              <div className="flex items-center justify-between">
                <span className="text-gray-300">{c.label} <span className="text-gray-600">({s.n} gm)</span></span>
                <span className="font-mono">
                  <span className="text-gray-200">{s.rating} rtg</span>
                  {delta != null && (
                    <span className={`ml-1 ${dTone}`}>({delta >= 0 ? '+' : ''}{delta.toFixed(1)})</span>
                  )}
                </span>
              </div>
              <div className="text-[11px]"><QBStatLine s={s} /></div>
            </div>
          )
        })
      )}
    </div>
  )
}

// One game's detail card (header + all sections). Reused for side-by-side.
function GameDetailPanel({ team, week, year, contest, onOpenOpponent, onClose, closeTitle }) {
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState(null)
  const [range, setRange] = useState('all_time')   // historical / QB time window

  useEffect(() => {
    let alive = true
    setDetail(null); setError(null)
    fetchGameDetail(team, week, year, contest)
      .then(d => { if (alive) setDetail(d) })
      .catch(() => { if (alive) setError('Could not load game detail.') })
    return () => { alive = false }
  }, [team, week, year, contest])

  const d = detail
  const s = d?.situational
  const rec = d?.recommendation

  // Describe a bet recommendation line in plain words.
  const recText = (market, r) => {
    if (!r) return '—'
    if (r.side === 'No bet') return 'No bet'
    // Spread/total edges are in points; the moneyline edge is a probability/EV
    // fraction, so show it as a percent (otherwise a real 0.2% edge reads 0.00).
    const edge = r.edge == null ? ''
      : market === 'moneyline'
        ? ` (edge ${(r.edge * 100).toFixed(1)}%)`
        : ` (edge ${fmtNum(r.edge, 2)})`
    if (market === 'total') return `${r.side}${edge}`
    if (r.side === 'This team') return `Bet ${d.team}${edge}`
    if (r.side === 'Opponent') return `Bet ${d.opponent}${edge}`
    return `${r.side}${edge}`
  }

  return (
    <div
      className="bg-gray-900 border border-gray-700 rounded-2xl w-full md:w-[30rem] flex-shrink-0 max-h-[85vh] overflow-y-auto shadow-2xl"
      onClick={(e) => e.stopPropagation()}
    >
      {/* Header */}
      <div className="sticky top-0 bg-gray-900/95 backdrop-blur border-b border-gray-800 px-5 py-4 flex items-start justify-between z-10">
        <div>
          <h3 className="text-lg font-bold text-white">
            {team}
            {d && (
              onOpenOpponent ? (
                <button
                  onClick={() => onOpenOpponent(d.opponent)}
                  className="ml-1 text-gray-400 hover:text-white font-normal text-sm underline decoration-dotted underline-offset-2"
                  title={`Compare with ${d.opponent} side-by-side`}
                >
                  {d.home_or_away === 'Home' ? 'vs' : '@'} {d.opponent} ⇄
                </button>
              ) : (
                <span className="text-gray-500 font-normal text-sm"> {d.home_or_away === 'Home' ? 'vs' : '@'} {d.opponent}</span>
              )
            )}
          </h3>
          <p className="text-xs text-gray-500 mt-0.5">
            {d ? `${d.circa_week ? `Circa Wk ${d.circa_week}` : `Week ${d.week}`}${d.nfl_week ? ` · NFL Wk ${d.nfl_week}` : ''} · ${d.year}` : `Week ${week}`}
            {d && !d.completed && <span className="ml-1 text-blue-400">· upcoming</span>}
          </p>
        </div>
        <button onClick={onClose} title={closeTitle || 'Close'} className="text-gray-500 hover:text-white text-xl leading-none px-2">×</button>
      </div>

      <div className="px-5 py-4">
          {error && <p className="text-red-400 text-sm">{error}</p>}
          {!d && !error && (
            <div className="flex items-center justify-center py-10">
              <div className="w-6 h-6 border-2 border-green-600 border-t-transparent rounded-full animate-spin" />
            </div>
          )}

          {d && (
            <>
              {/* Time-window toggle for the situational + QB historical data */}
              {(d.historical_splits || d.qb_weather) && (
                <div className="flex items-center justify-between gap-2 mb-3 pb-3 border-b border-gray-800">
                  <span className="text-xs text-gray-500">Historical window</span>
                  <RangeToggle
                    value={range}
                    onChange={setRange}
                    ranges={d.historical_meta?.ranges || DEFAULT_RANGES}
                  />
                </div>
              )}

              {/* Matchup basics */}
              <Section title="Matchup">
                <Row label="Day" value={s.day || '—'} />
                <Row label={`${team} QB`} value={d.qb || '—'} />
                <Row label={`${d.opponent} QB`} value={d.opponent_qb || '—'} />
                <Row label="Stadium" value={d.stadium || '—'} />
                {s.divisional && <Row label="Divisional" value="Yes" tone="text-amber-300" />}
              </Section>

              {/* Current lines */}
              <Section title="Current Lines">
                <Row label="Spread" value={fmtSpread(d.lines.spread)}
                  tone={d.lines.spread < 0 ? 'text-green-400' : 'text-gray-200'} />
                <Row label="Total (O/U)" value={fmtNum(d.lines.total)} />
                <Row label="Moneyline" value={fmtML(d.lines.moneyline)} />
                <Row label="Implied odds"
                  value={d.lines.implied_prob == null ? '—' : fmtPct(d.lines.implied_prob)} />
                <Row label="Fair odds (no-vig)"
                  value={d.lines.fair_moneyline == null ? '—'
                    : `${fmtML(d.lines.fair_moneyline)} · ${fmtPct(d.lines.fair_prob)}`} />
                <Row label="Vig" value={d.lines.vig == null ? '—' : fmtPct(d.lines.vig)} />
                <Row label="Favorite" value={d.lines.favorite || '—'} />
                {d.lines.opening_spread != null || d.lines.opening_total != null ? (
                  <div className="mt-1 pt-1 border-t border-gray-800/60">
                    <Row label="Opening spread" value={fmtSpread(d.lines.opening_spread)} />
                    <Row label="Opening total" value={fmtNum(d.lines.opening_total)} />
                    <Row label="Opening ML" value={fmtML(d.lines.opening_moneyline)} />
                  </div>
                ) : (
                  <Unavailable>Opening lines not yet available</Unavailable>
                )}
              </Section>

              {/* Model + projected game script */}
              <Section title="Model Projection">
                <Row label="Projected win%" value={fmtPct(d.model.sim_win_pct)} />
                <Row label="Projected margin"
                  value={d.model.projected_margin == null ? '—'
                    : `${d.model.projected_margin > 0 ? '+' : ''}${d.model.projected_margin}`}
                  tone={d.model.projected_margin > 0 ? 'text-green-400' : 'text-red-400'} />
                <Row label="Projected score"
                  value={d.model.projected_team_score == null ? '—'
                    : `${d.model.projected_team_score} – ${d.model.projected_opp_score}`} />
                <Row label="Projected total" value={fmtNum(d.model.projected_total)} />
                <Row label="MP spread" value={fmtSpread(d.model.mp_spread)} />
                <Row label="GSF spread" value={fmtSpread(d.model.gsf_spread)} />
              </Section>

              {/* Betting recommendation */}
              <Section title="Bet Recommendation">
                <Row label="Spread" value={recText('spread', rec.spread)} />
                <Row label="Moneyline" value={recText('moneyline', rec.moneyline)} />
                <Row label="Total" value={recText('total', rec.total)} />
              </Section>

              {/* Situational spots */}
              <Section title="Situational Spots">
                <div className="flex flex-wrap gap-1.5 mb-2">
                  {/* One chip per active bucket, driven off the same list as the
                      records below so they never drift. Tinted by this team's
                      historical SU in the spot; hover shows the record. */}
                  {d.historical_splits?.[range]
                    ? d.historical_splits[range].map((b) => (
                        <SpotChip key={b.key} team={d.team} block={b} />
                      ))
                    : (
                      <>
                        <Spot active={s.off_bye} tone="green">Off bye</Spot>
                        <Spot active={s.short_rest} tone="red">Short rest</Spot>
                        <Spot active={s.back_to_back_road} tone="amber">Back-to-back road</Spot>
                      </>
                    )}
                  {/* Display-only flags (no historical record attached) */}
                  <Spot active={s.opponent_coming_off?.close_loss} tone="red">Opp off close loss</Spot>
                  <Spot active={s.opponent_coming_off?.lost && !s.opponent_coming_off?.close_loss} tone="red">Opp off a loss</Spot>
                  <Spot active={s.look_ahead?.big_game} tone="amber">
                    Look-ahead: {s.look_ahead?.next_opponent}
                  </Spot>
                </div>
                <Row label="Rest (days)" value={fmtNum(s.rest_days, 0)} />
                <Row label="Rest advantage"
                  value={s.rest_advantage == null ? '—' : `${s.rest_advantage > 0 ? '+' : ''}${s.rest_advantage}`}
                  tone={s.rest_advantage > 0 ? 'text-green-400' : s.rest_advantage < 0 ? 'text-red-400' : 'text-gray-200'} />
                <Row label="Cumulative rest adv."
                  value={s.cumulative_rest_advantage == null ? '—' : `${s.cumulative_rest_advantage > 0 ? '+' : ''}${s.cumulative_rest_advantage}`}
                  tone={s.cumulative_rest_advantage > 0 ? 'text-green-400' : s.cumulative_rest_advantage < 0 ? 'text-red-400' : 'text-gray-200'} />
                {s.look_ahead && (
                  <Row label="Next week"
                    value={`${s.look_ahead.next_opponent}${s.look_ahead.divisional ? ' (div)' : ''}`} />
                )}
              </Section>

              {/* Weather */}
              <Section title={`Weather${d.weather.is_forecast ? ' (forecast)' : ''}`}>
                {d.weather.dome ? (
                  <Row label="Conditions" value="🏟️ Dome / indoors" />
                ) : (
                  <>
                    <Row label="Temperature" value={d.weather.temperature == null ? '—' : `${fmtNum(d.weather.temperature, 0)}°F`} />
                    <Row label="Wind" value={d.weather.wind == null ? '—' : `${fmtNum(d.weather.wind, 0)} mph`} />
                    <Row label="Precipitation" value={d.weather.precipitation == null ? '—' : fmtNum(d.weather.precipitation, 2)} />
                  </>
                )}
              </Section>

              {/* QB weather splits */}
              {d.qb_weather?.[range] && (
                <Section title="QB in These Conditions">
                  <QBWeather data={d.qb_weather[range]} />
                </Section>
              )}

              {/* Injuries */}
              <Section title="Injuries">
                {!d.injuries ? (
                  <Unavailable>Injury data not available for this game.</Unavailable>
                ) : (
                  <div className="flex flex-col gap-3">
                    <InjuryList label={d.team} data={d.injuries.team} />
                    <InjuryList label={d.opponent} data={d.injuries.opponent} />
                  </div>
                )}
              </Section>

              {/* Playoff picture + late-season motivation */}
              {d.playoff && (
                <Section title="Playoff Picture">
                  <div className="flex flex-col gap-1.5">
                    <PlayoffStatus label={d.team} p={d.playoff.team} />
                    <PlayoffStatus label={d.opponent} p={d.playoff.opponent} />
                  </div>
                </Section>
              )}

              {/* Historical situational splits */}
              <Section title="Historical Situational Record">
                {!d.historical_splits ? (
                  <Unavailable>Historical splits not available for this game.</Unavailable>
                ) : (d.historical_splits[range] || []).length === 0 ? (
                  <Unavailable>No qualifying games in this window.</Unavailable>
                ) : (
                  <div className="flex flex-col gap-3">
                    {d.historical_splits[range].map((b) => (
                      <SplitBlock key={b.key} block={b} team={d.team} />
                    ))}
                    {d.historical_meta && (
                      <p className="text-[10px] text-gray-600 italic">
                        {d.historical_meta.ranges?.find((r) => r.key === range)?.label || 'All time'}
                        {' · '}data through {d.historical_meta.through}.
                        ATS/SU shown as W-L; O/U as Over-Under.
                      </p>
                    )}
                  </div>
                )}
              </Section>

              {/* Inverse: this team's record vs an opponent in its spot */}
              {d.historical_vs && (d.historical_vs[range] || []).length > 0 && (
                <Section title={`${d.team} vs Opponent's Spot`}>
                  <div className="flex flex-col gap-3">
                    {d.historical_vs[range].map((b) => (
                      <SplitBlock key={b.key} block={b} team={d.team} />
                    ))}
                    <p className="text-[10px] text-gray-600 italic">
                      How {d.team} has fared when the opponent was in each spot.
                    </p>
                  </div>
                </Section>
              )}
            </>
          )}
      </div>
    </div>
  )
}

// Container: one panel by default; opens the opponent beside it for comparison.
// Desktop shows panels side-by-side; mobile stacks them. Each panel closes
// independently — close one of two to return to a single view, or close the
// last one to dismiss the modal.
export default function GameDetailModal({ team, week, year, contest, onClose }) {
  const [panels, setPanels] = useState([team])

  // Keep the initial panel in sync if the opened game changes.
  useEffect(() => { setPanels([team]) }, [team, week, year, contest])

  // Close everything on Escape.
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const openOpponent = (opp) =>
    setPanels((p) => (p.length >= 2 || p.includes(opp) ? p : [...p, opp]))

  const closePanel = (name) =>
    setPanels((p) => {
      if (p.length <= 1) { onClose(); return p }
      return p.filter((t) => t !== name)
    })

  return (
    <div
      className="fixed inset-0 z-50 flex items-start md:items-center justify-center bg-black/70 p-4 overflow-auto"
      onClick={onClose}
    >
      <div className="flex flex-col md:flex-row gap-3 items-start my-auto" onClick={(e) => e.stopPropagation()}>
        {panels.map((t) => (
          <GameDetailPanel
            key={t}
            team={t}
            week={week}
            year={year}
            contest={contest}
            onOpenOpponent={panels.length < 2 ? openOpponent : null}
            onClose={() => closePanel(t)}
            closeTitle={panels.length > 1 ? 'Close this panel' : 'Close'}
          />
        ))}
      </div>
    </div>
  )
}
