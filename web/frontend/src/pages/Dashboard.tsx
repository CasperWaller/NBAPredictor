import { useState, useEffect, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  getTeams,
  predictGame,
  getMe,
  logout,
  getTodaysGames,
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

interface DashboardProps {
  onLogout: () => void
}

const HISTORY_KEY = 'nba_predictions'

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

  // Today's games state
  const [todaysGames, setTodaysGames] = useState<TodayGame[]>([])
  const [tomorrowGames, setTomorrowGames] = useState<TodayGame[]>([])
  const [todaysInjuries, setTodaysInjuries] = useState<InjuryReport>({})
  const [gamesLoading, setGamesLoading] = useState(true)

  // Ref to scroll prediction panel into view when triggered from game card
  const predictionPanelRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    getTeams()
      .then(setTeams)
      .catch(() => {})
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

    getTodaysGames()
      .then((data) => {
        setTodaysGames(data.games)
        setTomorrowGames(data.tomorrow_games ?? [])
        setTodaysInjuries(data.injuries)
      })
      .catch(() => {})
      .finally(() => setGamesLoading(false))
  }, [])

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
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        'Prediction failed. Is the backend running?'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  const handlePredictFromGame = async (home: string, away: string) => {
    setHomeTeam(home)
    setAwayTeam(away)
    setIsPlayoff(false)
    setSpread('')
    setError('')
    setResult(null)
    setLoading(true)
    predictionPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    try {
      const res = await predictGame({
        home_team: home,
        away_team: away,
        is_playoff: false,
        spread: null,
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
        isPlayoff: false,
        spread: null,
        result: res,
        timestamp: new Date().toISOString(),
      }
      const updated = [entry, ...history].slice(0, 10)
      setHistory(updated)
      localStorage.setItem(HISTORY_KEY, JSON.stringify(updated))
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
        'Prediction failed. Is the backend running?'
      setError(msg)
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

  const homeName = teams.find((t) => t.abbr === homeTeam)?.name ?? homeTeam
  const awayName = teams.find((t) => t.abbr === awayTeam)?.name ?? awayTeam

  const canPredict = homeTeam && awayTeam && homeTeam !== awayTeam && !loading

  return (
    <div className="min-h-screen bg-[#0a0e1a]">
      {/* Subtle background decoration */}
      <div className="fixed inset-0 bg-grid-pattern pointer-events-none opacity-100" />
      <div
        className="fixed pointer-events-none"
        style={{
          width: 800,
          height: 800,
          top: -300,
          right: -300,
          background: 'radial-gradient(circle at center, rgba(59,130,246,0.06), transparent 70%)',
          borderRadius: '50%',
        }}
      />
      <div
        className="fixed pointer-events-none"
        style={{
          width: 600,
          height: 600,
          bottom: -200,
          left: -200,
          background: 'radial-gradient(circle at center, rgba(139,92,246,0.06), transparent 70%)',
          borderRadius: '50%',
        }}
      />

      {/* Header */}
      <header className="relative z-40 border-b border-white/5 bg-[#0a0e1a]/80 backdrop-blur-xl sticky top-0">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <span className="text-2xl select-none">🏀</span>
            <div>
              <h1 className="text-lg font-bold text-white tracking-tight leading-none">
                NBA Predictor
              </h1>
              <p className="text-xs text-gray-600 mt-0.5">ML-powered game predictions</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/5 border border-white/8">
              <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span className="text-gray-400 text-sm font-medium">{username}</span>
            </div>
            <button
              onClick={handleLogout}
              className="flex items-center gap-1.5 px-3 py-1.5 text-sm text-gray-400
                         hover:text-white border border-white/10 hover:border-white/25
                         rounded-lg transition-all"
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                  d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1"
                />
              </svg>
              <span className="hidden sm:inline">Logout</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 py-8">

        {/* Today's Games */}
        <TodaysGames
          games={todaysGames}
          tomorrowGames={tomorrowGames}
          injuries={todaysInjuries}
          onPredict={handlePredictFromGame}
          isLoading={gamesLoading}
        />

        <div className="flex gap-6 items-start">
          {/* Prediction panel */}
          <div className="flex-1 min-w-0" ref={predictionPanelRef}>
            <div className="glass-card rounded-2xl p-6 sm:p-8">
              {/* Card header */}
              <div className="flex items-center gap-3 mb-7">
                <div className="w-8 h-8 rounded-lg bg-blue-500/15 border border-blue-500/25 flex items-center justify-center">
                  <svg className="w-4 h-4 text-blue-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M13 10V3L4 14h7v7l9-11h-7z"
                    />
                  </svg>
                </div>
                <div>
                  <h2 className="text-base font-semibold text-white">Predict a Game</h2>
                  <p className="text-xs text-gray-500">Select teams and run the ML model</p>
                </div>
              </div>

              <form onSubmit={handlePredict}>
                {/* Team selectors */}
                <div className="grid grid-cols-1 md:grid-cols-[1fr,56px,1fr] gap-3 items-end mb-5">
                  <TeamSelector
                    teams={teams}
                    selected={homeTeam}
                    onChange={(abbr) => {
                      setHomeTeam(abbr)
                      setResult(null)
                    }}
                    label="Home Team"
                    disabled={loading || teamsLoading}
                  />

                  {/* VS divider */}
                  <div className="flex items-center justify-center pb-1 md:pb-0">
                    <div className="flex items-center justify-center w-10 h-10 rounded-full bg-white/5 border border-white/10">
                      <span className="text-gray-500 font-bold text-xs tracking-widest">VS</span>
                    </div>
                  </div>

                  <TeamSelector
                    teams={teams}
                    selected={awayTeam}
                    onChange={(abbr) => {
                      setAwayTeam(abbr)
                      setResult(null)
                    }}
                    label="Away Team"
                    disabled={loading || teamsLoading}
                  />
                </div>

                {/* Options row */}
                <div className="flex flex-wrap gap-3 mb-5">
                  {/* Playoff toggle */}
                  <button
                    type="button"
                    onClick={() => setIsPlayoff(!isPlayoff)}
                    className={`flex items-center gap-2.5 px-4 py-2.5 rounded-xl border text-sm
                                transition-all select-none ${
                                  isPlayoff
                                    ? 'bg-amber-500/10 border-amber-500/30 text-amber-400'
                                    : 'bg-white/5 border-white/10 text-gray-400 hover:border-white/20'
                                }`}
                  >
                    <span className="text-base">🏆</span>
                    Playoff Game
                    <div
                      className={`relative w-9 h-5 rounded-full transition-colors ${
                        isPlayoff ? 'bg-amber-500' : 'bg-white/10'
                      }`}
                    >
                      <span
                        className={`absolute top-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform ${
                          isPlayoff ? 'translate-x-4.5 left-0' : 'left-0.5'
                        }`}
                        style={{ left: isPlayoff ? '17px' : '2px' }}
                      />
                    </div>
                  </button>

                  {/* Spread input */}
                  <div className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/5 border border-white/10 hover:border-white/20 transition-colors flex-1 min-w-[180px]">
                    <svg className="w-4 h-4 text-gray-500 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                        d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z"
                      />
                    </svg>
                    <label className="text-sm text-gray-400 whitespace-nowrap">Spread (Home)</label>
                    <input
                      type="number"
                      step="0.5"
                      value={spread}
                      onChange={(e) => setSpread(e.target.value)}
                      placeholder="e.g. −3.5"
                      className="flex-1 bg-transparent text-white text-sm outline-none placeholder-gray-600 min-w-0"
                    />
                    {spread && (
                      <button
                        type="button"
                        onClick={() => setSpread('')}
                        className="text-gray-600 hover:text-gray-400 transition-colors ml-1"
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    )}
                  </div>
                </div>

                {/* Error */}
                <AnimatePresence>
                  {error && (
                    <motion.div
                      initial={{ opacity: 0, y: -4, height: 0 }}
                      animate={{ opacity: 1, y: 0, height: 'auto' }}
                      exit={{ opacity: 0, y: -4, height: 0 }}
                      className="mb-4 flex items-start gap-2 px-4 py-3 bg-red-500/8 border border-red-500/20 rounded-xl text-red-400 text-sm overflow-hidden"
                    >
                      <svg className="w-4 h-4 shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                          d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
                        />
                      </svg>
                      {error}
                    </motion.div>
                  )}
                </AnimatePresence>

                {/* Predict button */}
                <motion.button
                  type="submit"
                  disabled={!canPredict}
                  whileHover={{ scale: canPredict ? 1.01 : 1 }}
                  whileTap={{ scale: canPredict ? 0.99 : 1 }}
                  className="w-full py-4 bg-gradient-to-r from-blue-600 to-violet-600
                             hover:from-blue-500 hover:to-violet-500
                             text-white font-semibold rounded-xl transition-all
                             shadow-lg shadow-blue-500/20
                             disabled:opacity-40 disabled:cursor-not-allowed
                             flex items-center justify-center gap-2.5 text-sm"
                >
                  {loading ? (
                    <>
                      <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                      Running model...
                    </>
                  ) : (
                    <>
                      <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                          d="M13 10V3L4 14h7v7l9-11h-7z"
                        />
                      </svg>
                      Predict Game
                    </>
                  )}
                </motion.button>
              </form>

              {/* Result */}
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
                  />
                )}
              </AnimatePresence>
            </div>
          </div>

          {/* Recent predictions sidebar — desktop */}
          <div className="hidden lg:block w-80 shrink-0">
            <RecentPredictions history={history} onClear={clearHistory} />
          </div>
        </div>

        {/* Recent predictions — mobile */}
        <AnimatePresence>
          {history.length > 0 && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="lg:hidden mt-6"
            >
              <RecentPredictions history={history} onClear={clearHistory} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  )
}
