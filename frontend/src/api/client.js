const raw = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const API_URL = raw.startsWith('http') ? raw : `https://${raw}`

export async function fetchWeeks(year = null) {
  const url = year != null
    ? `${API_URL}/api/weeks?year=${year}`
    : `${API_URL}/api/weeks`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch weeks')
  return res.json()
}

export async function runOptimizer(constraints) {
  const res = await fetch(`${API_URL}/api/optimize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(constraints),
  })
  if (!res.ok) throw new Error('Optimizer request failed')
  return res.json()
}

export async function fetchGameDetail(team, week, year = null, contest = 'circa') {
  const p = new URLSearchParams({ team, week })
  if (year != null) p.set('year', year)
  if (contest) p.set('contest', contest)
  const res = await fetch(`${API_URL}/api/game-detail?${p.toString()}`)
  if (!res.ok) throw new Error('Failed to fetch game detail')
  return res.json()
}

export async function fetchPickPercentages() {
  const res = await fetch(`${API_URL}/api/pick-percentages`)
  if (!res.ok) throw new Error('Failed to fetch pick percentages')
  return res.json()
}

export async function fetchLastUpdated() {
  const res = await fetch(`${API_URL}/api/last-updated`)
  if (!res.ok) throw new Error('Failed to fetch last updated')
  return res.json()
}

export async function fetchSchedule(week = null, year = null, contest = null) {
  const params = new URLSearchParams()
  if (week != null) params.set('week', week)
  if (year != null) params.set('year', year)
  if (contest != null) params.set('contest', contest)
  const query = params.toString()
  const url = `${API_URL}/api/schedule${query ? '?' + query : ''}`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch schedule')
  return res.json()
}

export async function fetchRankings(year = null, week = null) {
  const p = new URLSearchParams()
  if (year != null) p.set('year', year)
  if (week != null) p.set('week', week)
  const qs = p.toString()
  const res = await fetch(`${API_URL}/api/rankings${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error('Failed to fetch rankings')
  return res.json()
}

export async function fetchRecommendedBets(year = null) {
  const url = year != null
    ? `${API_URL}/api/recommended-bets?year=${year}`
    : `${API_URL}/api/recommended-bets`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch recommended bets')
  return res.json()
}

export async function getBets(username) {
  const res = await fetch(`${API_URL}/api/bets/${encodeURIComponent(username)}`)
  if (!res.ok) throw new Error('Failed to fetch bets')
  return res.json()
}

export async function addBet(username, bet) {
  const res = await fetch(`${API_URL}/api/bets/${encodeURIComponent(username)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(bet),
  })
  if (!res.ok) throw new Error('Failed to add bet')
  return res.json()
}

export async function updateBet(username, betId, updates) {
  const res = await fetch(`${API_URL}/api/bets/${encodeURIComponent(username)}/${betId}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(updates),
  })
  if (!res.ok) throw new Error('Failed to update bet')
  return res.json()
}

export async function deleteBet(username, betId) {
  const res = await fetch(`${API_URL}/api/bets/${encodeURIComponent(username)}/${betId}`, {
    method: 'DELETE',
  })
  if (!res.ok) throw new Error('Failed to delete bet')
  return res.json()
}

export async function fetchScheduleForWeek(week) {
  const res = await fetch(`${API_URL}/api/schedule?week=${week}`)
  if (!res.ok) throw new Error('Failed to fetch schedule')
  return res.json()
}

export async function fetchContestYears(contest = null) {
  const qs = contest != null ? `?contest=${contest}` : ''
  const res = await fetch(`${API_URL}/api/contest/years/available${qs}`)
  if (!res.ok) throw new Error('Failed to fetch contest years')
  return res.json()
}

export async function fetchAvailableYears() {
  const res = await fetch(`${API_URL}/api/available-years`)
  if (!res.ok) throw new Error('Failed to fetch available years')
  return res.json()
}

export async function fetchContestData(year, asOfWeek = null, contest = null) {
  const p = new URLSearchParams()
  if (asOfWeek != null) p.set('as_of_week', asOfWeek)
  if (contest != null) p.set('contest', contest)
  const qs = p.toString()
  const res = await fetch(`${API_URL}/api/contest/${year}${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error(`Failed to fetch contest data for ${year}`)
  return res.json()
}

export async function fetchBetWeekRange() {
  const res = await fetch(`${API_URL}/api/bets/week-range`)
  if (!res.ok) throw new Error('Failed to fetch bet week-range analysis')
  return res.json()
}

export async function fetchBetEdgePerformance() {
  const res = await fetch(`${API_URL}/api/bets/edge-performance`)
  if (!res.ok) throw new Error('Failed to fetch bet edge-performance analysis')
  return res.json()
}

export async function fetchBettingHistory(year = null) {
  const url = year != null
    ? `${API_URL}/api/betting-history?year=${year}`
    : `${API_URL}/api/betting-history`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch betting history')
  return res.json()
}

// Row-level bet log (one row per game/market/model) for the All Bets view +
// CSV export. Omit year for every season; pass a year for just that season.
export async function fetchBettingHistoryDetail(year = null) {
  const url = year != null
    ? `${API_URL}/api/betting-history/detail?year=${year}`
    : `${API_URL}/api/betting-history/detail`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch bet detail')
  return res.json()
}

export async function fetchTransactionYears() {
  const res = await fetch(`${API_URL}/api/transactions/years/available`)
  if (!res.ok) throw new Error('Failed to fetch transaction years')
  return res.json()
}
 
export async function fetchTransactions(year) {
  const res = await fetch(`${API_URL}/api/transactions/${year}`)
  if (!res.ok) throw new Error(`Failed to fetch transactions for ${year}`)
  return res.json()
}

export async function fetchEntryAnalyticsAvailable(contest = null) {
  const params = new URLSearchParams()
  if (contest != null) params.set('contest', contest)
  const qs = params.toString()
  const res = await fetch(`${API_URL}/api/entry-analytics/available${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error('Failed to fetch analytics availability')
  return res.json()
}

export async function fetchEntryAnalytics(year = null, week = null, contest = null) {
  const params = new URLSearchParams()
  if (year != null) params.set('year', year)
  if (week != null) params.set('week', week)
  if (contest != null) params.set('contest', contest)
  const qs = params.toString()
  const res = await fetch(`${API_URL}/api/entry-analytics${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error('Failed to fetch entry analytics')
  return res.json()
}

export async function fetchFinalResults(year, contest = null) {
  const params = new URLSearchParams()
  params.set('year', year)
  if (contest != null) params.set('contest', contest)
  const res = await fetch(`${API_URL}/api/entry-analytics/final?${params.toString()}`)
  if (!res.ok) throw new Error('Failed to fetch final results')
  return res.json()
}

export async function fetchContestCharts(year = null, throughWeek = null, contest = null) {
  const p = new URLSearchParams()
  if (year != null) p.set('year', year)
  if (throughWeek != null) p.set('through_week', throughWeek)
  if (contest != null) p.set('contest', contest)
  const qs = p.toString()
  const res = await fetch(`${API_URL}/api/contest/charts${qs ? '?' + qs : ''}`)
  if (!res.ok) throw new Error('Failed to fetch contest charts')
  return res.json()
}

export async function fetchRankingsWeeks(year) {
  const res = await fetch(`${API_URL}/api/rankings/weeks/available?year=${year}`)
  if (!res.ok) throw new Error('Failed to fetch rankings weeks')
  return res.json()
}

export async function fetchSplashContests() {
  const res = await fetch(`${API_URL}/api/splash/contests`)
  if (!res.ok) throw new Error('Failed to fetch Splash contests')
  return res.json()
}

export async function fetchCircaContestStats() {
  const res = await fetch(`${API_URL}/api/circa/contest-stats`)
  if (!res.ok) throw new Error('Failed to fetch Circa contest stats')
  return res.json()
}
