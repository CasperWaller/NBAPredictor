import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  searchPlayers,
  getPlayerGamelog,
  formatApiError,
  defaultNbaSeason,
  type PlayerSearchHit,
  type PlayerGameLogResponse,
} from '../api/client'

export default function PlayerSearchPanel() {
  const [q, setQ] = useState('')
  const [results, setResults] = useState<PlayerSearchHit[]>([])
  const [searching, setSearching] = useState(false)
  const [searchErr, setSearchErr] = useState<string | null>(null)
  const [selected, setSelected] = useState<PlayerSearchHit | null>(null)
  const [season, setSeason] = useState(defaultNbaSeason)
  const [log, setLog] = useState<PlayerGameLogResponse | null>(null)
  const [logLoading, setLogLoading] = useState(false)
  const [logErr, setLogErr] = useState<string | null>(null)

  const runSearch = async () => {
    const term = q.trim()
    if (term.length < 2) {
      setSearchErr('Type at least 2 characters.')
      return
    }
    setSearching(true)
    setSearchErr(null)
    try {
      const res = await searchPlayers(term)
      setResults(res.results)
      if (res.results.length === 0) setSearchErr('No players matched.')
    } catch (e) {
      setResults([])
      setSearchErr(formatApiError(e, 'Search failed.'))
    } finally {
      setSearching(false)
    }
  }

  const loadGamelog = async (hit: PlayerSearchHit) => {
    setSelected(hit)
    setLog(null)
    setLogErr(null)
    setLogLoading(true)
    try {
      const data = await getPlayerGamelog(hit.id, { season, last_n: 10 })
      setLog(data)
    } catch (e) {
      setLogErr(formatApiError(e, 'Could not load game log.'))
    } finally {
      setLogLoading(false)
    }
  }

  const cols = log?.games[0] ? Object.keys(log.games[0]) : []

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="mt-8 pt-8 border-t border-white/[0.08]"
    >
      <p className="eyebrow mb-1">Player stats</p>
      <h3 className="text-lg font-bold text-white tracking-tight mb-1">Search & last games</h3>
      <p className="text-xs text-slate-500 mb-4 max-w-xl">
        Uses stats.nba.com via the backend (cached ~10 minutes). Regular season game log for the season
        you pick.
      </p>

      <div className="flex flex-col sm:flex-row gap-2 mb-4">
        <input
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && (e.preventDefault(), runSearch())}
          placeholder="Player name…"
          className="flex-1 min-w-0 rounded-xl bg-white/[0.05] border border-white/[0.1] px-3 py-2.5 text-sm text-white placeholder:text-slate-600 focus:outline-none focus:ring-2 focus:ring-sky-500/40"
          aria-label="Search players"
        />
        <button
          type="button"
          onClick={() => void runSearch()}
          disabled={searching}
          className="focus-ring shrink-0 px-4 py-2.5 rounded-xl text-sm font-semibold border border-white/12 bg-white/[0.06] hover:bg-white/[0.1] text-white disabled:opacity-45"
        >
          {searching ? 'Searching…' : 'Search'}
        </button>
      </div>

      {searchErr && <p className="text-xs text-rose-400/90 mb-3">{searchErr}</p>}

      {results.length > 0 && (
        <ul className="mb-4 max-h-40 overflow-y-auto rounded-xl border border-white/[0.08] divide-y divide-white/[0.06]">
          {results.map((hit) => (
            <li key={hit.id}>
              <button
                type="button"
                onClick={() => void loadGamelog(hit)}
                className={`w-full text-left px-3 py-2 text-sm transition-colors ${
                  selected?.id === hit.id ? 'bg-sky-500/15 text-white' : 'text-slate-300 hover:bg-white/[0.04]'
                }`}
              >
                {hit.full_name}
                {!hit.is_active && <span className="text-slate-600 text-xs ml-2">inactive</span>}
              </button>
            </li>
          ))}
        </ul>
      )}

      {selected && (
        <div className="flex flex-wrap items-end gap-3 mb-4">
          <div>
            <label htmlFor="player-season" className="text-[10px] text-slate-500 uppercase tracking-wider block mb-1">
              Season
            </label>
            <input
              id="player-season"
              value={season}
              onChange={(e) => setSeason(e.target.value)}
              placeholder="2025-26"
              className="w-28 rounded-lg bg-white/[0.05] border border-white/[0.1] px-2 py-1.5 text-sm text-white tabular-nums"
            />
          </div>
          <button
            type="button"
            onClick={() => void loadGamelog(selected)}
            disabled={logLoading}
            className="focus-ring text-xs font-semibold px-3 py-2 rounded-lg border border-white/12 bg-violet-600/80 hover:bg-violet-500/90 text-white disabled:opacity-45"
          >
            {logLoading ? 'Loading…' : 'Load last 10'}
          </button>
        </div>
      )}

      <AnimatePresence>
        {logErr && (
          <motion.p
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="text-xs text-rose-400/90 mb-2"
          >
            {logErr}
          </motion.p>
        )}
      </AnimatePresence>

      {log && (
        <div className="overflow-x-auto rounded-xl border border-white/[0.08]">
          {log.message && log.games.length === 0 ? (
            <p className="p-4 text-sm text-slate-500">{log.message}</p>
          ) : (
            <table className="w-full text-left text-[11px] text-slate-300">
              <thead>
                <tr className="border-b border-white/[0.08] bg-white/[0.04]">
                  {cols.map((c) => (
                    <th key={c} className="px-2 py-2 font-semibold text-slate-400 whitespace-nowrap">
                      {c.replace(/_/g, ' ')}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {log.games.map((row, i) => (
                  <tr key={i} className="border-b border-white/[0.04] hover:bg-white/[0.02]">
                    {cols.map((c) => (
                      <td key={c} className="px-2 py-1.5 tabular-nums whitespace-nowrap">
                        {row[c] === null || row[c] === undefined ? '—' : String(row[c])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </motion.div>
  )
}
