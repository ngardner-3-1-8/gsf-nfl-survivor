import { useState, useEffect, useMemo } from 'react'
import { fetchBettingHistory, fetchBetEdgePerformance, fetchBettingHistoryDetail } from '../../api/client'

const TIER_CONFIG = {
  S: { bg: 'bg-green-900/40', text: 'text-green-300', border: 'border-green-700' },
  A: { bg: 'bg-blue-900/40', text: 'text-blue-300', border: 'border-blue-700' },
  B: { bg: 'bg-yellow-900/40', text: 'text-yellow-300', border: 'border-yellow-700' },
}

const CATEGORY_COLORS = {
  Spread: 'text-purple-300',
  Moneyline: 'text-blue-300',
  Total: 'text-amber-300',
}

function plColor(v) {
  if (v == null) return 'text-gray-500'
  return v >= 0 ? 'text-green-400' : 'text-red-400'
}

function fmtPL(v) {
  if (v == null) return '—'
  const sign = v >= 0 ? '+' : ''
  return `${sign}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

function fmtPct(v) {
  return v == null ? '—' : `${Number(v).toFixed(2)}%`
}

// ── Record cell ──────────────────────────────────────────────
function RecordCell({ data }) {
  if (!data || (data.wins === 0 && data.losses === 0 && data.pushes === 0)) {
    return <span className="text-gray-600 text-xs">—</span>
  }
  return (
    <div className="flex flex-col">
      <span className="font-mono text-xs text-gray-200">
        {data.wins}-{data.losses}{data.pushes > 0 ? `-${data.pushes}` : ''}
      </span>
      <span className={`font-mono text-xs ${plColor(data.total_pl)}`}>
        {fmtPL(data.total_pl)}
      </span>
    </div>
  )
}

// ── Model-agreement combos (from the edge-performance analysis) ──
function ByAgreementTable({ edgePerf, activeYear }) {
  const agr = edgePerf?.agreement
  if (!agr) return null
  const keys = Object.keys(agr)
  if (!keys.length) return null
  const recFor = k => (activeYear === 'total' ? agr[k].lifetime : agr[k].by_year?.[activeYear])
  const rows = keys.map(k => ({ k, r: recFor(k) })).filter(x => x.r && x.r.n)

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden">
      <div className="px-4 py-3 border-b border-gray-800">
        <p className="text-white font-semibold text-sm">Model-Agreement Combos</p>
        <p className="text-gray-500 text-xs mt-0.5">
          Results when the models pick the same side (from each model's own pick, not the blended
          Consensus column). MP combos are 2026+ only.
        </p>
      </div>
      {rows.length === 0 ? (
        <div className="px-4 py-6 text-center text-gray-500 text-sm">
          No agreement bets settled {activeYear === 'total' ? 'yet' : `in ${activeYear}`}.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800">
                {['Combo', 'Record', 'Win %', 'P/L', 'ROI'].map(h => (
                  <th key={h} className="text-left px-4 py-2.5 text-xs font-medium text-gray-500">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(({ k, r }) => {
                const settled = (r.wins || 0) + (r.losses || 0)
                const roi = settled ? Math.round(r.units / (settled * 110) * 1000) / 10 : null
                return (
                  <tr key={k} className="border-b border-gray-800/50 hover:bg-gray-800/20">
                    <td className="px-4 py-2.5 text-white text-xs font-medium">{k}</td>
                    <td className="px-4 py-2.5 font-mono text-xs text-gray-300">
                      {r.wins}-{r.losses}{r.pushes ? `-${r.pushes}` : ''}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-xs text-gray-200">{fmtPct(r.win_pct)}</td>
                    <td className={`px-4 py-2.5 font-mono text-xs ${plColor(r.units)}`}>{fmtPL(r.units)}</td>
                    <td className={`px-4 py-2.5 font-mono text-xs ${plColor(roi)}`}>
                      {roi != null ? `${roi >= 0 ? '+' : ''}${roi}%` : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── By bet type table ────────────────────────────────────────
function ByBetTypeTable({ summary }) {
  if (!summary?.by_bet_type) return null

  const entries = Object.entries(summary.by_bet_type)
  // Separate flat and Kelly
  const flat = entries.filter(([, d]) => !d.is_kelly)
  const kelly = entries.filter(([, d]) => d.is_kelly)

  const renderRows = (list) => list.map(([label, d]) => {
    const settled = d.wins + d.losses
    return (
      <tr key={label} className="border-b border-gray-800/50 hover:bg-gray-800/20">
        <td className="px-4 py-2.5">
          <span className="text-white text-xs font-medium">{label}</span>
        </td>
        <td className="px-4 py-2.5">
          <span className={`text-xs ${CATEGORY_COLORS[d.category] || 'text-gray-400'}`}>
            {d.category}
          </span>
        </td>
        <td className="px-4 py-2.5 text-xs font-mono text-gray-300">
          {d.wins}-{d.losses}{d.pushes > 0 ? `-${d.pushes}` : ''}
          {d.no_bets > 0 && <span className="text-gray-600 ml-1">({d.no_bets} NB)</span>}
        </td>
        <td className="px-4 py-2.5 text-xs font-mono">
          <span className={
            d.win_pct == null ? 'text-gray-500' :
            d.win_pct >= 55 ? 'text-green-400' :
            d.win_pct >= 50 ? 'text-yellow-400' : 'text-red-400'
          }>
            {fmtPct(d.win_pct)}
          </span>
        </td>
        <td className="px-4 py-2.5 text-xs font-mono">
          <span className={plColor(d.total_pl)}>{fmtPL(d.total_pl)}</span>
        </td>
        <td className="px-4 py-2.5 text-xs font-mono">
          <span className={plColor(d.roi)}>{fmtPct(d.roi)}</span>
        </td>
      </tr>
    )
  })

  return (
    <div className="flex flex-col gap-4">
      {/* Flat unit bets */}
      <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-gray-800">
          <p className="text-white font-semibold text-sm">Flat Unit Betting ($100/bet)</p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800">
                {['Bet Type', 'Category', 'Record', 'Win%', 'P/L', 'ROI'].map(h => (
                  <th key={h} className="text-left px-4 py-2.5 text-xs font-medium text-gray-500">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>{renderRows(flat)}</tbody>
          </table>
        </div>
      </div>

      {/* Kelly bets */}
      {kelly.length > 0 && (
        <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden">
          <div className="px-4 py-3 border-b border-gray-800">
            <p className="text-white font-semibold text-sm">Kelly Criterion Betting (variable stake)</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800">
                  {['Bet Type', 'Category', 'Record', 'Win%', 'P/L', 'ROI'].map(h => (
                    <th key={h} className="text-left px-4 py-2.5 text-xs font-medium text-gray-500">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>{renderRows(kelly)}</tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}

// ── By tier grid ─────────────────────────────────────────────
function ByTierGrid({ summary }) {
  if (!summary?.by_tier) return null

  // Collect all bet labels that appear in any tier
  const allLabels = new Set()
  for (const tier of ['S', 'A', 'B']) {
    Object.keys(summary.by_tier[tier] || {}).forEach(l => allLabels.add(l))
  }
  const labels = [...allLabels]

  if (labels.length === 0) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-2xl flex items-center justify-center h-40">
        <p className="text-gray-500 text-sm">No tier-classified bets for this period</p>
      </div>
    )
  }

  // Per-tier totals
  const tierTotals = {}
  for (const tier of ['S', 'A', 'B']) {
    let pl = 0, w = 0, l = 0
    for (const cell of Object.values(summary.by_tier[tier] || {})) {
      pl += cell.total_pl || 0
      w += cell.wins || 0
      l += cell.losses || 0
    }
    tierTotals[tier] = { pl, w, l }
  }

  // Overall NON-Kelly (flat) performance across every bet type.
  let fw = 0, fl = 0, fp = 0, fpl = 0
  for (const d of Object.values(summary.by_bet_type || {})) {
    if (d.is_kelly) continue
    fw += d.wins || 0; fl += d.losses || 0; fp += d.pushes || 0; fpl += d.total_pl || 0
  }
  const fSettled = fw + fl
  const fWinPct = fSettled ? (fw / fSettled) * 100 : null
  const fRoi = fSettled ? (fpl / (fSettled * 110)) * 100 : null

  return (
    <div className="flex flex-col gap-4">
      {/* Overall non-Kelly totals (flat units) */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">Record (W-L-P)</p>
          <p className="text-white font-semibold text-lg mt-1">{fw}-{fl}{fp ? `-${fp}` : ''}</p>
          <p className="text-xs text-gray-500 mt-0.5">
            {fWinPct == null ? '—' : `${fWinPct.toFixed(2)}% win`} · {fSettled} settled · non-Kelly
          </p>
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">ROI</p>
          <p className={`font-semibold text-lg mt-1 ${plColor(fRoi)}`}>
            {fRoi == null ? '—' : `${fRoi >= 0 ? '+' : ''}${fRoi.toFixed(2)}%`}
          </p>
          <p className="text-xs text-gray-500 mt-0.5">flat units · P/L ÷ risked</p>
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">Amount Won / Lost</p>
          <p className={`font-semibold text-lg mt-1 ${plColor(fpl)}`}>{fmtPL(fpl)}</p>
          <p className="text-xs text-gray-500 mt-0.5">net flat P/L</p>
        </div>
      </div>

      {/* Tier summary cards */}
      <div className="grid grid-cols-3 gap-3">
        {['S', 'A', 'B'].map(tier => {
          const t = tierTotals[tier]
          const settled = t.w + t.l
          const cfg = TIER_CONFIG[tier]
          return (
            <div key={tier} className={`rounded-xl border p-4 ${cfg.bg} ${cfg.border}`}>
              <div className="flex items-center justify-between">
                <span className={`text-lg font-bold ${cfg.text}`}>Tier {tier}</span>
                <span className={`font-mono text-sm ${plColor(t.pl)}`}>{fmtPL(t.pl)}</span>
              </div>
              <p className="text-xs text-gray-400 mt-1 font-mono">
                {t.w}-{t.l} · {settled > 0 ? `${(t.w / settled * 100).toFixed(2)}%` : '—'}
              </p>
            </div>
          )
        })}
      </div>

      {/* Grid: bet types × tiers */}
      <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800">
                <th className="text-left px-4 py-2.5 text-xs font-medium text-gray-500">Bet Type</th>
                {['S', 'A', 'B'].map(tier => (
                  <th key={tier} className={`text-left px-4 py-2.5 text-xs font-medium ${TIER_CONFIG[tier].text}`}>
                    Tier {tier}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {labels.map(label => (
                <tr key={label} className="border-b border-gray-800/50 hover:bg-gray-800/20">
                  <td className="px-4 py-2.5">
                    <span className="text-white text-xs font-medium">{label}</span>
                  </td>
                  {['S', 'A', 'B'].map(tier => (
                    <td key={tier} className="px-4 py-2.5">
                      <RecordCell data={summary.by_tier[tier]?.[label]} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* How tiers are defined */}
      <div className="bg-gray-900/50 border border-gray-800 rounded-xl p-4 text-xs text-gray-500">
        <p className="font-medium text-gray-400 mb-1">How tiers are calculated</p>
        <p>
          Each bet is graded by its model's edge (the gap between the model and the market). Higher
          tier = bigger edge. Thresholds vary by bet type:
        </p>
        <ul className="mt-1.5 space-y-0.5 list-disc list-inside">
          <li><span className="text-gray-400">Sim (MC) Spread</span> — S: ≥4.0 pts · A: 1.0–2.0 pts · B: other ≥0 (excludes the 2–3 "dead zone")</li>
          <li><span className="text-gray-400">Sim (MC) Moneyline</span> — S: ≥15% · A: ≥10% · B: ≥5%</li>
          <li><span className="text-gray-400">Sim (MC) Total</span> — S: ≥5.0 pts · A: ≥3.0 pts · B: 1.0–2.0 pts</li>
          <li><span className="text-gray-400">GSF Spread</span> — A only, 2.0–3.0 pts (other edges are unprofitable historically)</li>
          <li><span className="text-gray-400">MP / Consensus</span> — S: ≥4.0 pts/% · A: ≥2.0 · B: ≥0</li>
        </ul>
        <p className="mt-1.5">
          For finer, by-season win rate and unit/Kelly profit at each exact edge size, see
          “Profitability by edge size” on the Recommended Bets tab.
        </p>
      </div>
    </div>
  )
}

// ── Main component ───────────────────────────────────────────
// ─── All Bets: row-level log with filters + CSV export ──────────────────────
const MODEL_FILTERS = ['All', 'MC', 'GSF', 'MP', 'Consensus', 'MC+GSF', 'MC+MP', 'MP+GSF', 'MC+MP+GSF']
const MARKET_FILTERS = ['All', 'Spread', 'Moneyline', 'Total']
const TIER_FILTERS = ['All', 'S', 'A', 'B', 'Untiered']
const COMBO_FILTERS = new Set(['MC+GSF', 'MC+MP', 'MP+GSF', 'MC+MP+GSF'])
// A combo keeps ONE row per game/market (the anchor model's bet the others
// agreed with) so counts aren't doubled: MC when it's in the combo, else MP.
const COMBO_ANCHOR = { 'MC+GSF': 'MC', 'MC+MP': 'MC', 'MC+MP+GSF': 'MC', 'MP+GSF': 'MP' }

// CSV columns in the order the user asked for.
const CSV_COLS = [
  ['year', 'Year'], ['week', 'Week'], ['game', 'Game'], ['market', 'Market'],
  ['model', 'Model'], ['bet', 'Bet'], ['line', 'Line'],
  ['wager', 'Wager'], ['kelly_wager', 'Kelly Wager'],
  ['pl', 'Won/Lost'], ['kelly_pl', 'Kelly Won/Lost'],
  ['edge', 'Edge'], ['tier', 'Tier'],
  ['MC', 'MC'], ['GSF', 'GSF'], ['MP', 'MP'],
  ['MC+GSF', 'MC+GSF'], ['MC+MP', 'MC+MP'], ['MP+GSF', 'MP+GSF'], ['MC+MP+GSF', 'MC+MP+GSF'],
]

function fmtMoney(v) {
  if (v === null || v === undefined || isNaN(v)) return '—'
  const n = Number(v)
  return (n < 0 ? '-$' : '$') + Math.abs(n).toLocaleString(undefined, { maximumFractionDigits: 0 })
}

function toCsvCell(v) {
  if (v === null || v === undefined) return ''
  if (v === true) return 'Y'
  if (v === false) return ''
  const s = String(v)
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
}

function downloadCsv(rows, filename) {
  const header = CSV_COLS.map(([, label]) => label).join(',')
  const body = rows.map(r => CSV_COLS.map(([k]) => toCsvCell(r[k])).join(',')).join('\n')
  const blob = new Blob([header + '\n' + body], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}

function AllBetsView({ activeYear, activeWeek }) {
  const [rows, setRows] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [model, setModel] = useState('All')
  const [market, setMarket] = useState('All')
  const [tier, setTier] = useState('All')
  const [minEdge, setMinEdge] = useState('')

  useEffect(() => {
    setLoading(true)
    fetchBettingHistoryDetail()
      .then(d => setRows(d.bets || []))
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const filtered = useMemo(() => {
    if (!rows) return []
    const edgeMin = minEdge === '' ? null : Number(minEdge)
    return rows.filter(r => {
      if (activeYear !== 'total' && String(r.year) !== String(activeYear)) return false
      if (activeWeek && activeWeek !== 'all' && String(r.week) !== String(activeWeek)) return false
      if (market !== 'All' && r.market !== market) return false
      if (tier !== 'All' && (tier === 'Untiered' ? r.tier != null : r.tier !== tier)) return false
      if (edgeMin != null && !(Number(r.edge) >= edgeMin)) return false
      if (model !== 'All') {
        // A combo keeps ONE row per game/market — the anchor model's bet the
        // others agreed with — so counts/tiles aren't doubled. A single model
        // keeps that model's own bets.
        if (COMBO_FILTERS.has(model)) {
          if (r.model !== COMBO_ANCHOR[model] || !r[model]) return false
        } else if (r.model !== model) {
          return false
        }
      }
      return true
    })
  }, [rows, activeYear, activeWeek, model, market, tier, minEdge])

  // Aggregate performance for the current filter selection.
  const stats = useMemo(() => {
    let w = 0, l = 0, p = 0, wager = 0, pl = 0
    let kw = 0, kl = 0, kp = 0, kWager = 0, kPl = 0
    for (const r of filtered) {
      if (r.result === 'Win') w++
      else if (r.result === 'Loss') l++
      else if (r.result === 'Push') p++
      if (r.result === 'Win' || r.result === 'Loss') {        // settled (flat)
        wager += Number(r.wager) || 0
        pl += Number(r.pl) || 0
      }
      if (r.kelly_pl != null) {                                // settled Kelly (MC only)
        if (r.result === 'Win') kw++
        else if (r.result === 'Loss') kl++
        else if (r.result === 'Push') kp++
        kPl += Number(r.kelly_pl) || 0
        if (r.result === 'Win' || r.result === 'Loss') kWager += Number(r.kelly_wager) || 0
      }
    }
    const settled = w + l
    const kSettled = kw + kl
    return {
      w, l, p, settled, wager, pl,
      winPct: settled > 0 ? (w / settled) * 100 : null,
      roi: wager > 0 ? (pl / wager) * 100 : null,
      kw, kl, kp, kSettled, kWager, kPl,
      kWinPct: kSettled > 0 ? (kw / kSettled) * 100 : null,
      kRoi: kWager > 0 ? (kPl / kWager) * 100 : null,
    }
  }, [filtered])

  if (loading) return (
    <div className="flex items-center justify-center h-40 gap-3">
      <div className="w-5 h-5 border-2 border-green-600 border-t-transparent rounded-full animate-spin" />
      <span className="text-gray-400 text-sm">Loading bets…</span>
    </div>
  )
  if (error) return (
    <div className="bg-red-950/50 border border-red-800 rounded-xl p-4 text-sm text-red-300">
      Couldn’t load the bet log: {error}
    </div>
  )

  const pill = (val, cur, set) => (
    <button
      key={val}
      onClick={() => set(val)}
      className={`text-xs px-2.5 py-1 rounded-lg border transition-colors ${
        cur === val ? 'bg-green-600 text-white border-green-600'
                    : 'border-gray-700 text-gray-400 hover:text-white'}`}
    >{val}</button>
  )

  const yearLabel = activeYear === 'total' ? 'all' : activeYear
  const weekLabel = (activeWeek && activeWeek !== 'all') ? `_wk${activeWeek}` : ''
  const fname = `bets_${yearLabel}${weekLabel}${model !== 'All' ? '_' + model.replace(/\+/g, '-') : ''}` +
                `${market !== 'All' ? '_' + market : ''}${tier !== 'All' ? '_' + tier : ''}.csv`

  return (
    <div className="flex flex-col gap-3">
      {/* Filter bar */}
      <div className="bg-gray-900 border border-gray-800 rounded-2xl px-4 py-3 flex flex-col gap-2">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs text-gray-500 w-14">Model</span>
          {MODEL_FILTERS.map(v => pill(v, model, setModel))}
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs text-gray-500 w-14">Market</span>
          {MARKET_FILTERS.map(v => pill(v, market, setMarket))}
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs text-gray-500 w-14">Tier</span>
          {TIER_FILTERS.map(v => pill(v, tier, setTier))}
          <span className="text-xs text-gray-500 ml-3">Min edge</span>
          <input
            type="number" step="any" value={minEdge}
            onChange={e => setMinEdge(e.target.value)}
            placeholder="any"
            className="w-20 text-xs bg-gray-800 border border-gray-700 rounded-lg px-2 py-1 text-white"
          />
        </div>
        <div className="flex items-center justify-between pt-1">
          <span className="text-xs text-gray-500">
            {filtered.length} bet{filtered.length === 1 ? '' : 's'}
            {activeYear === 'total' ? ' (all years)' : ` · ${activeYear}`}
            {activeWeek && activeWeek !== 'all' ? ` · Wk ${activeWeek}` : ''}
          </span>
          <button
            onClick={() => downloadCsv(filtered, fname)}
            disabled={!filtered.length}
            className="text-xs px-3 py-1.5 rounded-lg bg-green-600 text-white font-medium hover:bg-green-500 disabled:opacity-40 disabled:cursor-not-allowed"
          >Download CSV</button>
        </div>
        <p className="text-[11px] text-gray-600">
          Combo filters show one row per game — the agreed bet (MC when present, else MP) the other
          model(s) also picked. Wager/Kelly are recorded only for MC; GSF/MP/Consensus are flat units.
        </p>
      </div>

      {/* Summary tiles — reflect the active filters */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">Record (W-L-P)</p>
          <p className="text-white font-semibold text-lg mt-1">
            {stats.w}-{stats.l}{stats.p ? `-${stats.p}` : ''}
          </p>
          <p className="text-xs text-gray-500 mt-0.5">
            {stats.winPct == null ? '—' : `${fmtPct(stats.winPct)} win`} · {stats.settled} settled
          </p>
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">Wagered</p>
          <p className="text-white font-semibold text-lg mt-1">{fmtMoney(stats.wager)}</p>
          <p className="text-xs text-gray-500 mt-0.5">flat units, settled bets</p>
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">Won / Lost</p>
          <p className={`font-semibold text-lg mt-1 ${plColor(stats.pl)}`}>{fmtMoney(stats.pl)}</p>
          <p className="text-xs text-gray-500 mt-0.5">net P/L</p>
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
          <p className="text-[11px] text-gray-500 uppercase tracking-wide">ROI</p>
          <p className={`font-semibold text-lg mt-1 ${plColor(stats.roi)}`}>
            {stats.roi == null ? '—' : fmtPct(stats.roi)}
          </p>
          <p className="text-xs text-gray-500 mt-0.5">P/L ÷ wagered</p>
        </div>
      </div>

      {/* Kelly tiles — reflect the active filters (Kelly exists on MC bets only) */}
      {(stats.kSettled > 0 || stats.kp > 0) && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
            <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly Record (W-L-P)</p>
            <p className="text-white font-semibold text-lg mt-1">
              {stats.kw}-{stats.kl}{stats.kp ? `-${stats.kp}` : ''}
            </p>
            <p className="text-xs text-gray-500 mt-0.5">
              {stats.kWinPct == null ? '—' : `${fmtPct(stats.kWinPct)} win`} · {stats.kSettled} settled
            </p>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
            <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly Wagered</p>
            <p className="text-white font-semibold text-lg mt-1">{fmtMoney(stats.kWager)}</p>
            <p className="text-xs text-gray-500 mt-0.5">Kelly stake, settled bets</p>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
            <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly Won / Lost</p>
            <p className={`font-semibold text-lg mt-1 ${plColor(stats.kPl)}`}>{fmtMoney(stats.kPl)}</p>
            <p className="text-xs text-gray-500 mt-0.5">net Kelly P/L</p>
          </div>
          <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
            <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly ROI</p>
            <p className={`font-semibold text-lg mt-1 ${plColor(stats.kRoi)}`}>
              {stats.kRoi == null ? '—' : fmtPct(stats.kRoi)}
            </p>
            <p className="text-xs text-gray-500 mt-0.5">P/L ÷ Kelly staked</p>
          </div>
        </div>
      )}

      {/* Table */}
      <div className="bg-gray-900 border border-gray-800 rounded-2xl overflow-hidden">
        <div className="overflow-x-auto max-h-[60vh]">
          <table className="w-full text-xs whitespace-nowrap">
            <thead className="sticky top-0 bg-gray-900 text-gray-400">
              <tr className="border-b border-gray-800">
                {['Wk', 'Game', 'Mkt', 'Model', 'Bet', 'Line', 'Wager', 'Kelly W.',
                  'W/L', 'Kelly W/L', 'Edge', 'Tier', 'MC', 'GSF', 'MP', 'MC+GSF', 'MC+MP', 'MP+GSF', 'MC+MP+GSF']
                  .map(h => <th key={h} className="px-2 py-2 text-left font-medium">{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr><td colSpan={19} className="px-4 py-8 text-center text-gray-500">No bets match these filters</td></tr>
              ) : filtered.map((r, i) => (
                <tr key={i} className="border-b border-gray-800/60 hover:bg-gray-800/40">
                  <td className="px-2 py-1.5 text-gray-400">{r.week}</td>
                  <td className="px-2 py-1.5 text-white">{r.game}</td>
                  <td className="px-2 py-1.5 text-gray-400">{r.market}</td>
                  <td className="px-2 py-1.5 text-gray-300">{r.model}</td>
                  <td className="px-2 py-1.5 text-white">{r.bet}</td>
                  <td className="px-2 py-1.5 text-gray-400">{r.line}</td>
                  <td className="px-2 py-1.5 text-gray-400">{r.wager ?? ''}</td>
                  <td className="px-2 py-1.5 text-gray-400">{r.kelly_wager ?? ''}</td>
                  <td className={`px-2 py-1.5 ${plColor(r.pl)}`}>{r.pl == null ? '' : fmtPL(r.pl)}</td>
                  <td className={`px-2 py-1.5 ${plColor(r.kelly_pl)}`}>{r.kelly_pl == null ? '' : fmtPL(r.kelly_pl)}</td>
                  <td className="px-2 py-1.5 text-gray-400">{r.edge ?? ''}</td>
                  <td className="px-2 py-1.5 text-gray-300">{r.tier ?? '—'}</td>
                  {['MC', 'GSF', 'MP', 'MC+GSF', 'MC+MP', 'MP+GSF', 'MC+MP+GSF'].map(k => (
                    <td key={k} className="px-2 py-1.5 text-center">{r[k] ? <span className="text-green-500">✓</span> : ''}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

export default function BetHistoryView() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [activeYear, setActiveYear] = useState('total')
  const [activeWeek, setActiveWeek] = useState('all')
  const [view, setView] = useState('by_tier') // 'by_tier' | 'by_bet_type'
  const [edgePerf, setEdgePerf] = useState(null)
  const [detail, setDetail] = useState(null)

  useEffect(() => {
    fetchBettingHistory()
      .then(d => {
        setData(d)
        // Default to total tab
        setActiveYear('total')
      })
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
    // Agreement combos come from the weekly edge-performance analysis; best-effort.
    fetchBetEdgePerformance().then(setEdgePerf).catch(() => setEdgePerf(null))
    // Row-level bets power the Kelly headline tiles (the summary has no Kelly
    // wagered, which a correct Kelly ROI needs); best-effort.
    fetchBettingHistoryDetail().then(d => setDetail(d.bets || [])).catch(() => setDetail([]))
  }, [])

  // Week filter only applies within a specific season; reset it when the year changes.
  useEffect(() => { setActiveWeek('all') }, [activeYear])

  // Kelly performance for the headline tiles, from the actual Kelly stakes.
  const kellyStats = useMemo(() => {
    if (!detail) return null
    let w = 0, l = 0, p = 0, wager = 0, pl = 0
    for (const r of detail) {
      if (activeYear !== 'total' && String(r.year) !== String(activeYear)) continue
      if (activeWeek !== 'all' && String(r.week) !== String(activeWeek)) continue
      if (r.kelly_pl == null) continue   // only settled Kelly (MC) bets carry this
      if (r.result === 'Win') w++
      else if (r.result === 'Loss') l++
      else if (r.result === 'Push') p++
      pl += Number(r.kelly_pl) || 0
      if (r.result === 'Win' || r.result === 'Loss') wager += Number(r.kelly_wager) || 0
    }
    const settled = w + l
    return {
      w, l, p, settled,
      winPct: settled ? (w / settled) * 100 : null,
      pl, wager, roi: wager > 0 ? (pl / wager) * 100 : null,
    }
  }, [detail, activeYear, activeWeek])

  if (loading) return (
    <div className="flex items-center justify-center h-64 gap-3">
      <div className="w-6 h-6 border-2 border-green-600 border-t-transparent rounded-full animate-spin" />
      <span className="text-gray-400 text-sm">Loading betting history...</span>
    </div>
  )

  if (error) return (
    <div className="bg-red-950/50 border border-red-800 rounded-xl p-4">
      <p className="text-red-400 text-sm font-medium">Error loading betting history</p>
      <p className="text-red-300 text-sm mt-1">{error}</p>
    </div>
  )

  const years = data?.available_years || []
  const weeksForYear = (activeYear !== 'total' && data?.weeks_by_year?.[activeYear]) || []
  const currentSummary = activeYear === 'total'
    ? data?.total
    : (activeWeek !== 'all' && data?.by_year_week?.[activeYear]?.[activeWeek])
      ? data.by_year_week[activeYear][activeWeek]
      : data?.by_year?.[activeYear]

  return (
    <div className="flex flex-col gap-4">

      {/* Year tabs + view toggle */}
      <div className="bg-gray-900 border border-gray-800 rounded-2xl px-4 py-3 flex items-center gap-3 flex-wrap">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            onClick={() => setActiveYear('total')}
            className={`text-xs px-3 py-1.5 rounded-lg border transition-colors font-medium ${
              activeYear === 'total'
                ? 'bg-green-600 text-white border-green-600'
                : 'border-gray-700 text-gray-400 hover:text-white'
            }`}
          >
            All Years
          </button>
          {years.map(y => (
            <button
              key={y}
              onClick={() => setActiveYear(String(y))}
              className={`text-xs px-3 py-1.5 rounded-lg border transition-colors font-medium ${
                activeYear === String(y)
                  ? 'bg-green-600 text-white border-green-600'
                  : 'border-gray-700 text-gray-400 hover:text-white'
              }`}
            >
              {y}
            </button>
          ))}
        </div>

        {/* View toggle */}
        <div className="ml-auto flex items-center gap-1.5">
          <span className="text-xs text-gray-500">View</span>
          <button
            onClick={() => setView('by_tier')}
            className={`text-xs px-3 py-1.5 rounded-lg border transition-colors ${
              view === 'by_tier'
                ? 'bg-gray-700 text-white border-gray-600'
                : 'border-gray-700 text-gray-400 hover:text-white'
            }`}
          >
            By Tier
          </button>
          <button
            onClick={() => setView('by_bet_type')}
            className={`text-xs px-3 py-1.5 rounded-lg border transition-colors ${
              view === 'by_bet_type'
                ? 'bg-gray-700 text-white border-gray-600'
                : 'border-gray-700 text-gray-400 hover:text-white'
            }`}
          >
            By Bet Type
          </button>
          <button
            onClick={() => setView('all_bets')}
            className={`text-xs px-3 py-1.5 rounded-lg border transition-colors ${
              view === 'all_bets'
                ? 'bg-gray-700 text-white border-gray-600'
                : 'border-gray-700 text-gray-400 hover:text-white'
            }`}
          >
            All Bets
          </button>
        </div>
      </div>

      {/* Week selector — within a specific season only */}
      {activeYear !== 'total' && weeksForYear.length > 0 && (
        <div className="bg-gray-900 border border-gray-800 rounded-2xl px-4 py-3 flex items-center gap-2 flex-wrap">
          <span className="text-xs text-gray-500 w-14">Week</span>
          <button
            onClick={() => setActiveWeek('all')}
            className={`text-xs px-2.5 py-1 rounded-lg border transition-colors font-medium ${
              activeWeek === 'all' ? 'bg-green-600 text-white border-green-600'
                                   : 'border-gray-700 text-gray-400 hover:text-white'}`}
          >All Weeks</button>
          {weeksForYear.map(w => (
            <button
              key={w}
              onClick={() => setActiveWeek(String(w))}
              className={`text-xs px-2.5 py-1 rounded-lg border transition-colors font-medium ${
                activeWeek === String(w) ? 'bg-green-600 text-white border-green-600'
                                         : 'border-gray-700 text-gray-400 hover:text-white'}`}
            >{w}</button>
          ))}
        </div>
      )}

      {/* Header */}
      <div className="flex items-center justify-between flex-wrap gap-2">
        <p className="text-white font-semibold text-sm">
          {activeYear === 'total' ? 'All-Time Performance'
            : activeWeek === 'all' ? `${activeYear} Season Performance`
            : `${activeYear} · Week ${activeWeek}`}
        </p>
        <p className="text-xs text-gray-500">
          {view === 'by_tier'
            ? 'Records and P/L grouped by edge tier (S/A/B)'
            : view === 'by_bet_type'
            ? 'Records and P/L grouped by bet type'
            : 'Every individual bet — filter and export to CSV'}
        </p>
      </div>

      {/* Content */}
      {view === 'all_bets' ? (
        <AllBetsView activeYear={activeYear} activeWeek={activeWeek} />
      ) : (
        <>
          {kellyStats && (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
                <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly Record (W-L-P)</p>
                <p className="text-white font-semibold text-lg mt-1">
                  {kellyStats.w}-{kellyStats.l}{kellyStats.p ? `-${kellyStats.p}` : ''}
                </p>
                <p className="text-xs text-gray-500 mt-0.5">
                  {kellyStats.winPct == null ? '—' : `${kellyStats.winPct.toFixed(2)}% win`} · {kellyStats.settled} settled
                </p>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
                <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly ROI</p>
                <p className={`font-semibold text-lg mt-1 ${plColor(kellyStats.roi)}`}>
                  {kellyStats.roi == null ? '—' : `${kellyStats.roi >= 0 ? '+' : ''}${kellyStats.roi.toFixed(2)}%`}
                </p>
                <p className="text-xs text-gray-500 mt-0.5">P/L ÷ Kelly staked ({fmtPL(kellyStats.wager).replace('+', '')})</p>
              </div>
              <div className="bg-gray-900 border border-gray-800 rounded-2xl p-4">
                <p className="text-[11px] text-gray-500 uppercase tracking-wide">Kelly Won / Lost</p>
                <p className={`font-semibold text-lg mt-1 ${plColor(kellyStats.pl)}`}>{fmtPL(kellyStats.pl)}</p>
                <p className="text-xs text-gray-500 mt-0.5">net Kelly P/L</p>
              </div>
            </div>
          )}

          {!currentSummary ? (
            <div className="bg-gray-900 border border-gray-800 rounded-2xl flex items-center justify-center h-40">
              <p className="text-gray-500 text-sm">No data available for this period</p>
            </div>
          ) : view === 'by_tier' ? (
            <ByTierGrid summary={currentSummary} />
          ) : (
            <ByBetTypeTable summary={currentSummary} />
          )}

          {/* Model-agreement combos — season-level only (no per-week source) */}
          {activeWeek === 'all'
            ? <ByAgreementTable edgePerf={edgePerf} activeYear={activeYear} />
            : (
              <p className="text-[11px] text-gray-600 italic px-1">
                Model-agreement combos are season-level and aren’t split by week.
              </p>
            )}
        </>
      )}

      {/* Methodology note */}
      <div className="bg-gray-900/50 border border-gray-800 rounded-xl p-4 text-xs text-gray-500">
        <p className="font-medium text-gray-400 mb-1">About this data</p>
        <p>
          Performance is calculated from actual closing sportsbook lines and final scores.
          Tiers are assigned using the same edge thresholds as the Recommended Bets tab.
          Flat unit assumes $100 per bet (−110 juice on spreads/totals); Kelly uses the
          fractional Kelly stake computed at bet time. ROI = total P/L ÷ total amount risked.
        </p>
      </div>
    </div>
  )
}
