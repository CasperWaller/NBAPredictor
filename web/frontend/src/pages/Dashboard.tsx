import { useState, useEffect, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  getTeams,
  predictGame,
  getMe,
  logout,
  getTodaysGames,
  getSchedule,
  formatApiError,
  type Team,
  type PredictResponse,
  type RecentPrediction,
  type TodayGame,
  type InjuryReport,
} from '../api/client'
import TeamSelector from '../components/TeamSelector'
import PredictionResult from '../components/PredictionResult'
import RecentPredictions from '../components/RecentPredictions'
import TodaysGames from '../components/TodaysGames'
import AlertBanner from '../components/AlertBanner'
import TeamProfilePanel from '../components/TeamProfilePanel'
import PlayerSearchPanel from '../components/PlayerSearchPanel'

interface DashboardProps {
  onLogout: () => void
}

const HISTORY_KEY = 'nba_predictions'

function formatScheduleHeading(iso: string): string {
  const parts = iso.split('-').map(Number)
  const y = parts[0]
  const m = parts[1]
  const d = parts[2]
  if (!y || !m || !d) return iso
  const dt = new Date(y, m - 1, d)
  return dt.toLocaleDateString(undefined, {
    weekday: 'long',
    month: 'long',
    day: 'numeric',
    year: 'numeric',
  })
}

export default function Dashboard({ onLogout }: DashboardProps) {
  const [teams, setTeams] = useState<Team[]>([])
  const [homeTeam, setHomeTeam] = useState('')
  const [awayTeam, setAwayTeam] = useState('')
  const [isPlayoff, setIsPlayoff] = useState(false)
  const [spread, setSpread] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [history, setHistory] = useState<RecentPrediction[]>([])
  const [username, setUsername] = useState('admin')
  const [teamsLoading, setTeamsLoading] = useState(true)
  const [scheduleError, setScheduleError] = useState<string | null>(null)
  const [teamsLoadError, setTeamsLoadError] = useState<string | null>(null)

  const [todaysGames, setTodaysGames] = useState<TodayGame[]>([])
  const [tomorrowGames, setTomorrowGames] = useState<TodayGame[]>([])
  const [todaysInjuries, setTodaysInjuries] = useState<InjuryReport>({})
  const [gamesLoading, setGamesLoading] = useState(true)
  const [browseDate, setBrowseDate] = useState<string | null>(null)
  const [browseGames, setBrowseGames] = useState<TodayGame[]>([])
  const [scheduleBrowseLoading, setScheduleBrowseLoading] = useState(false)
  const [scheduleBrowseError, setScheduleBrowseError] = useState<string | null>(null)

  const predictionPanelRef = useRef<HTMLDivElement>(null)

  const refreshLiveSchedule = useCallback((opts?: { silent?: boolean; forceRefresh?: boolean }) => {
    const silent = opts?.silent ?? false
    const forceRefresh = opts?.forceRefresh ?? false
    if (!silent) setGamesLoading(true)
    return getTodaysGames({ refresh: forceRefresh })
      .then((data) => {
        setTodaysGames(data.games)
        setTomorrowGames(data.tomorrow_games ?? [])
        setTodaysInjuries(data.injuries)
        setScheduleError(null)
      })
      .catch((err) => {
        setScheduleError(formatApiError(err, 'Could not load today’s schedule.'))
      })
      .finally(() => {
        if (!silent) setGamesLoading(false)
      })
  }, [])

  useEffect(() => {
    getTeams()
      .then((list) => {
        setTeams(list)
        setTeamsLoadError(null)
      })
      .catch((err) => {
        setTeamsLoadError(formatApiError(err, 'Could not load team list.'))
      })
      .finally(() => setTeamsLoading(false))

    getMe()
      .then((data) => setUsername(data.username))
      .catch(() => {})

    const stored = localStorage.getItem(HISTORY_KEY)
    if (stored) {
      try {
        setHistory(JSON.parse(stored))
      } catch {
        // ignore corrupt storage
      }
    }

    void refreshLiveSchedule()
  }, [refreshLiveSchedule])

  useEffect(() => {
    if (browseDate) return
    const poll = () => {
      void refreshLiveSchedule({ silent: true, forceRefresh: false })
    }
    const id = window.setInterval(poll, 30_000)
    const onVis = () => {
      if (document.visibilityState === 'visible') poll()
    }
    document.addEventListener('visibilitychange', onVis)
    return () => {
      window.clearInterval(id)
      document.removeEventListener('visibilitychange', onVis)
    }
  }, [browseDate, refreshLiveSchedule])

  useEffect(() => {
    if (!browseDate) {
      setBrowseGames([])
      setScheduleBrowseError(null)
      return
    }
    let cancelled = false
    setScheduleBrowseLoading(true)
    setScheduleBrowseError(null)
    getSchedule(browseDate)
      .then((res) => {
        if (!cancelled) setBrowseGames(res.games)
      })
      .catch((err) => {
        if (!cancelled) {
          setScheduleBrowseError(formatApiError(err, 'Could not load schedule for that date.'))
          setBrowseGames([])
        }
      })
      .finally(() => {
        if (!cancelled) setScheduleBrowseLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [browseDate])

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!homeTeam || !awayTeam) {
      setError('Please select both teams')
      return
    }
    if (homeTeam === awayTeam) {
      setError('Home and away teams must be different')
      return
    }
    setError('')
    setResult(null)
    setLoading(true)
    try {
      const res = await predictGame({
        home_team: homeTeam,
        away_team: awayTeam,
        is_playoff: isPlayoff,
        spread: spread !== '' ? parseFloat(spread) : null,
        injuries: Object.keys(todaysInjuries).length > 0 ? todaysInjuries : null,
      })
      setResult(res)

      const homeName = teams.find((t) => t.abbr === homeTeam)?.name ?? homeTeam
      const awayName = teams.find((t) => t.abbr === awayTeam)?.name ?? awayTeam
      const entry: RecentPrediction = {
        id: Date.now().toString(),
        homeTeam,
        awayTeam,
        homeName,
        awayName,
        isPlayoff,
        spread: spread !== '' ? parseFloat(spread) : null,
        result: res,
        timestamp: new Date().toISOString(),
      }
      const updated = [entry, ...history].slice(0, 10)
      setHistory(updated)
      localStorage.setItem(HISTORY_KEY, JSON.stringify(updated))
    } catch (err: unknown) {
      setError(formatApiError(err, 'Prediction failed. Is the backend running?'))
    } finally {
      setLoading(false)
    }
  }

  const handlePredictFromGame = async (
    home: string,
    away: string,
    options?: { isPlayoff?: boolean; spread?: number | null },
  ) => {
    const playoff = options?.isPlayoff ?? false
    const spreadForApi =
      options?.spread !== undefined && options?.spread !== null ? options.spread : null

    setHomeTeam(home)
    setAwayTeam(away)
    setIsPlayoff(playoff)
    setSpread(
      spreadForApi !== null && !Number.isNaN(spreadForApi) ? String(spreadForApi) : '',
    )
    setError('')
    setResult(null)
    setLoading(true)
    predictionPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    try {
      const res = await predictGame({
        home_team: home,
        away_team: away,
        is_playoff: playoff,
        spread: spreadForApi,
        injuries: Object.keys(todaysInjuries).length > 0 ? todaysInjuries : null,
      })
      setResult(res)

      const homeName = teams.find((t) => t.abbr === home)?.name ?? home
      const awayName = teams.find((t) => t.abbr === away)?.name ?? away
      const entry: RecentPrediction = {
        id: Date.now().toString(),
        homeTeam: home,
        awayTeam: away,
        homeName,
        awayName,
        isPlayoff: playoff,
        spread: spreadForApi,
        result: res,
        timestamp: new Date().toISOString(),
      }
      const updated = [entry, ...history].slice(0, 10)
      setHistory(updated)
      localStorage.setItem(HISTORY_KEY, JSON.stringify(updated))
    } catch (err: unknown) {
      setError(formatApiError(err, 'Prediction failed. Is the backend running?'))
    } finally {
      setLoading(false)
    }
  }

  const handleLogout = () => {
    logout()
    onLogout()
  }

  const clearHistory = () => {
    setHistory([])
    localStorage.removeItem(HISTORY_KEY)
  }

  const exitBrowseSchedule = () => {
    setBrowseDate(null)
    setBrowseGames([])
    setScheduleBrowseError(null)
    void refreshLiveSchedule()
  }

  const homeName = teams.find((t) => t.abbr === homeTeam)?.name ?? homeTeam
  const awayName = teams.find((t) => t.abbr === awayTeam)?.name ?? awayTeam

  const formDisabled = loading || teamsLoading
  const canPredict = !!(homeTeam && awayTeam && homeTeam !== awayTeam && !formDisabled)

  return (
    <div className="min-h-screen bg-[var(--color-bg)] text-slate-100">
      <div className="fixed inset-0 bg-grid-pattern pointer-events-none opacity-100" aria-hidden />
      <div
        className="fixed pointer-events-none"
        style={{
          width: 720,
          height: 720,
          top: -280,
          right: -280,
          background: 'radial-gradient(circle at center, rgba(59,130,246,0.07), transparent 72%)',
          borderRadius: '50%',
        }}
        aria-hidden
      />
      <div
        className="fixed pointer-events-none"
        style={{
          width: 560,
          height: 560,
          bottom: -220,
          left: -200,
          background: 'radial-gradient(circle at center, rgba(99,102,241,0.06), transparent 72%)',
          borderRadius: '50%',
        }}
        aria-hidden
      />

      <header className="relative z-40 border-b border-white/[0.07] bg-[var(--color-bg)]/88 backdrop-blur-xl sticky top-0 shadow-sm shadow-black/20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 sm:py-3.5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <span className="text-2xl select-none shrink-0" aria-hidden>
              🏀
            </span>
            <div className="min-w-0">
              <p className="sr-only">NBA Predictor application</p>
              <h1 className="text-base sm:text-lg font-bold text-white tracking-tight leading-tight truncate">
                NBA Predictor
              </h1>
              <p className="text-[11px] text-slate-500 truncate hidden sm:block">
                Calibrated win probabilities
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/[0.05] border border-white/[0.08]">
              <span className="w-2 h-2 rounded-full bg-emerald-400/90" aria-hidden />
              <span className="text-slate-400 text-xs font-medium truncate max-w-[120px]">
                {username}
              </span>
            </div>
            <button
              type="button"
              onClick={handleLogout}
              aria-label="Log out"
              className="focus-ring flex items-center gap-1.5 px-3 py-1.5 text-xs sm:text-sm text-slate-400
                         hover:text-white border border-white/[0.10] hover:border-white/22
                         rounded-lg transition-colors"
            >
              <svg className="w-4 h-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={1.5}
                  d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1"
                />
              </svg>
              <span className="hidden sm:inline">Logout</span>
            </button>
          </div>
        </div>
      </header>

      <main className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 py-8 sm:py-10">
        <div className="space-y-4 mb-8">
          <AnimatePresence>
            {scheduleError && (
              <AlertBanner key="sched" onDismiss={() => setScheduleError(null)}>
                {scheduleError}
              </AlertBanner>
            )}
          </AnimatePresence>
          <AnimatePresence>
            {scheduleBrowseError && (
              <AlertBanner key="sched-browse" onDismiss={() => setScheduleBrowseError(null)}>
                {scheduleBrowseError}
              </AlertBanner>
            )}
          </AnimatePresence>
          <AnimatePresence>
            {teamsLoadError && (
              <AlertBanner key="teams" variant="warning" onDismiss={() => setTeamsLoadError(null)}>
                {teamsLoadError} Manual team selection may be unavailable until you refresh.
              </AlertBanner>
            )}
          </AnimatePresence>
        </div>

        <section aria-labelledby="schedule-heading" className="mb-2">
          <div className="mb-5 flex flex-col sm:flex-row sm:flex-wrap sm:items-end gap-3">
            <div>
              <label htmlFor="schedule-date" className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider block mb-1.5">
                Browse by date
              </label>
              <input
                id="schedule-date"
                type="date"
                min="2019-10-01"
                max="2030-07-01"
                value={browseDate ?? ''}
                onChange={(e) => {
                  const v = e.target.value
                  if (!v) exitBrowseSchedule()
                  else setBrowseDate(v)
                }}
                className="focus-ring rounded-xl bg-white/[0.05] border border-white/[0.1] px-3 py-2 text-sm text-white tabular-nums [color-scheme:dark]"
              />
            </div>
            {browseDate && (
              <button
                type="button"
                onClick={() => exitBrowseSchedule()}
                className="focus-ring text-xs font-semibold px-3 py-2 rounded-xl border border-white/12 text-slate-300 hover:text-white hover:border-white/22 transition-colors self-start sm:self-end"
              >
                Back to live schedule
              </button>
            )}
            {!browseDate && (
              <button
                type="button"
                onClick={() => void refreshLiveSchedule({ silent: false, forceRefresh: true })}
                disabled={gamesLoading}
                className="focus-ring text-xs font-semibold px-3 py-2 rounded-xl border border-sky-500/35 bg-sky-500/15 text-sky-200 hover:bg-sky-500/25 hover:border-sky-400/45 transition-colors self-start sm:self-end disabled:opacity-45 disabled:cursor-not-allowed"
              >
                {gamesLoading ? 'Refreshing…' : 'Refresh live data'}
              </button>
            )}
          </div>
          <TodaysGames
            games={browseDate ? browseGames : todaysGames}
            tomorrowGames={browseDate ? [] : tomorrowGames}
            injuries={todaysInjuries}
            onPredict={handlePredictFromGame}
            isLoading={browseDate ? scheduleBrowseLoading : gamesLoading}
            isPredicting={loading}
            isBrowseMode={!!browseDate}
            showTomorrowSection={!browseDate}
            scheduleEyebrow={browseDate ? 'Browse' : undefined}
            scheduleTitle={browseDate ? `Games on ${formatScheduleHeading(browseDate)}` : undefined}
            scheduleDescription={
              browseDate
                ? 'ESPN scoreboard for this date. Injury badges still reflect the latest report from the live feed.'
                : undefined
            }
          />
        </section>

        <div className="flex flex-col lg:flex-row gap-8 lg:gap-10 items-start">
          <section
            className="relative z-30 flex-1 min-w-0 w-full"
            ref={predictionPanelRef}
            aria-labelledby="prediction-heading"
          >
            <div
              className={`glass-card rounded-[var(--radius-card)] p-6 sm:p-8 border border-white/[0.08] overflow-visible ${
                teamsLoading ? 'animate-pulse' : ''
              }`}
            >
              <header className="mb-8">
                <p className="eyebrow mb-1">Prediction</p>
                <div className="flex items-start gap-3">
                  <div className="w-10 h-10 rounded-xl bg-sky-500/12 border border-sky-500/25 flex items-center justify-center shrink-0">
                    <svg className="w-5 h-5 text-sky-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M13 10V3L4 14h7v7l9-11h-7z"
                      />
                    </svg>
                  </div>
                  <div>
                    <h2 id="prediction-heading" className="text-xl font-bold text-white tracking-tight">
                      Run the model
                    </h2>
                    <p className="text-sm text-slate-500 mt-1 max-w-lg">
                      Choose home and away, set playoff mode and optional spread, then predict. Results
                      show calibrated P(home), P(away), threshold <span className="text-slate-400">T</span>, and
                      which model file was used.
                    </p>
                  </div>
                </div>
              </header>

              <form onSubmit={handlePredict} aria-busy={loading}>
                <div className="grid grid-cols-1 md:grid-cols-[1fr,52px,1fr] gap-3 md:gap-4 items-end mb-6">
                  <TeamSelector
                    teams={teams}
                    selected={homeTeam}
                    onChange={(abbr) => {
                      setHomeTeam(abbr)
                      setResult(null)
                    }}
                    label="Home team"
                    disabled={formDisabled}
                  />

                  <div className="flex items-center justify-center pb-1 md:pb-0">
                    <div className="flex items-center justify-center w-11 h-11 rounded-full bg-white/[0.05] border border-white/[0.1]">
                      <span className="text-slate-500 font-bold text-[10px] tracking-widest">VS</span>
                    </div>
                  </div>

                  <TeamSelector
                    teams={teams}
                    selected={awayTeam}
                    onChange={(abbr) => {
                      setAwayTeam(abbr)
                      setResult(null)
                    }}
                    label="Away team"
                    disabled={formDisabled}
                  />
                </div>

                <TeamProfilePanel homeTeam={homeTeam} awayTeam={awayTeam} />

                <div className="flex flex-col sm:flex-row flex-wrap gap-3 mb-6">
                  <button
                    type="button"
                    onClick={() => setIsPlayoff(!isPlayoff)}
                    disabled={formDisabled}
                    aria-pressed={isPlayoff}
                    aria-label={isPlayoff ? 'Playoff mode on' : 'Playoff mode off'}
                    className={`focus-ring flex items-center gap-2.5 px-4 py-3 rounded-[var(--radius-control)] border text-sm
                                transition-all select-none text-left flex-1 min-w-[200px]
                                ${
                                  isPlayoff
                                    ? 'bg-amber-500/10 border-amber-500/30 text-amber-200'
                                    : 'bg-white/[0.04] border-white/[0.1] text-slate-400 hover:border-white/18'
                                }
                                disabled:opacity-45 disabled:cursor-not-allowed`}
                  >
                    <span className="text-base" aria-hidden>
                      🏆
                    </span>
                    <span className="font-medium">Playoff game</span>
                    <span
                      className={`ml-auto relative w-9 h-5 rounded-full shrink-0 transition-colors ${
                        isPlayoff ? 'bg-amber-500' : 'bg-white/10'
                      }`}
                      aria-hidden
                    >
                      <span
                        className="absolute top-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform"
                        style={{ left: isPlayoff ? '17px' : '2px' }}
                      />
                    </span>
                  </button>

                  <div className="flex items-center gap-2 px-4 py-3 rounded-[var(--radius-control)] bg-white/[0.04] border border-white/[0.1] hover:border-white/16 transition-colors flex-1 min-w-[200px]">
                    <svg
                      className="w-4 h-4 text-slate-500 shrink-0"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      aria-hidden
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"
                      />
                    </svg>
                    <label htmlFor="spread-input" className="text-xs text-slate-500 whitespace-nowrap shrink-0">
                      Spread (home)
                    </label>
                    <input
                      id="spread-input"
                      type="number"
                      step="0.5"
                      value={spread}
                      onChange={(e) => setSpread(e.target.value)}
                      placeholder="optional"
                      disabled={formDisabled}
                      className="flex-1 bg-transparent text-white text-sm outline-none placeholder-slate-600 min-w-0 focus:ring-0 disabled:opacity-45"
                    />
                    {spread !== '' && (
                      <button
                        type="button"
                        onClick={() => setSpread('')}
                        className="focus-ring text-slate-600 hover:text-slate-400 transition-colors ml-1 p-0.5 rounded"
                        aria-label="Clear spread"
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    )}
                  </div>
                </div>

                <AnimatePresence>
                  {error && (
                    <motion.div
                      role="alert"
                      initial={{ opacity: 0, y: -4, height: 0 }}
                      animate={{ opacity: 1, y: 0, height: 'auto' }}
                      exit={{ opacity: 0, y: -4, height: 0 }}
                      className="mb-5 flex items-start gap-2 px-4 py-3 bg-[var(--color-danger-soft)] border border-[var(--color-danger-border)] rounded-xl text-[var(--color-danger-fg)] text-sm overflow-hidden"
                    >
                      <svg className="w-4 h-4 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
                        />
                      </svg>
                      {error}
                    </motion.div>
                  )}
                </AnimatePresence>

                <motion.button
                  type="submit"
                  disabled={!canPredict}
                  aria-busy={loading}
                  aria-label={loading ? 'Running prediction' : 'Predict game'}
                  whileHover={{ scale: canPredict ? 1.005 : 1 }}
                  whileTap={{ scale: canPredict ? 0.995 : 1 }}
                  className="focus-ring w-full py-4 bg-gradient-to-r from-sky-600 to-violet-600
                             hover:from-sky-500 hover:to-violet-500
                             text-white font-semibold rounded-[var(--radius-control)] transition-all
                             shadow-lg shadow-sky-900/30 border border-white/10
                             disabled:opacity-40 disabled:cursor-not-allowed
                             flex items-center justify-center gap-2.5 text-sm"
                >
                  {loading ? (
                    <>
                      <span
                        className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin"
                        aria-hidden
                      />
                      Running model…
                    </>
                  ) : (
                    <>
                      <svg className="w-4 h-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M13 10V3L4 14h7v7l9-11h-7z"
                        />
                      </svg>
                      Predict game
                    </>
                  )}
                </motion.button>
              </form>

              <AnimatePresence mode="wait">
                {result && (
                  <PredictionResult
                    key={result.home_team + result.away_team + result.home_win_prob}
                    homeTeam={homeTeam}
                    awayTeam={awayTeam}
                    homeName={homeName}
                    awayName={awayName}
                    homeProb={result.home_win_prob}
                    awayProb={result.away_win_prob}
                    winner={result.predicted_winner}
                    confidence={result.confidence}
                    threshold={result.threshold}
                    modelUsed={result.model_used}
                    playoffModeRequested={isPlayoff}
                  />
                )}
              </AnimatePresence>

              <PlayerSearchPanel />
            </div>
          </section>

          <aside className="relative z-10 hidden lg:block w-80 shrink-0 lg:sticky lg:top-[4.5rem] self-start">
            <RecentPredictions history={history} onClear={clearHistory} />
          </aside>
        </div>

        <AnimatePresence>
          {history.length > 0 && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="lg:hidden mt-10">
              <RecentPredictions history={history} onClear={clearHistory} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  )
}
