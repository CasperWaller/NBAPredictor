import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import type { RecentPrediction } from '../api/client'

const LOGO_BASE = 'https://cdn.ssref.net/req/202505151/tlogo/br'

interface RecentPredictionsProps {
  history: RecentPrediction[]
  onClear: () => void
}

function MiniLogo({ abbr }: { abbr: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <div className="w-5 h-5 rounded-full bg-white/10 flex items-center justify-center shrink-0">
        <span className="text-gray-500 font-bold" style={{ fontSize: 7 }}>{abbr.slice(0, 2)}</span>
      </div>
    )
  }
  return (
    <img
      src={`${LOGO_BASE}/${abbr}.png`}
      alt={abbr}
      className="w-5 h-5 object-contain shrink-0"
      onError={() => setFailed(true)}
    />
  )
}

function timeAgo(isoString: string): string {
  const diff = Date.now() - new Date(isoString).getTime()
  const minutes = Math.floor(diff / 60000)
  if (minutes < 1) return 'just now'
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`
  return `${Math.floor(hours / 24)}d ago`
}

const CONFIDENCE_DOT: Record<string, string> = {
  High: 'bg-emerald-400',
  Medium: 'bg-amber-400',
  Low: 'bg-orange-400',
}

export default function RecentPredictions({ history, onClear }: RecentPredictionsProps) {
  return (
    <div className="glass-card rounded-2xl overflow-hidden">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3.5 border-b border-white/5">
        <div className="flex items-center gap-2">
          <svg className="w-4 h-4 text-gray-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
            />
          </svg>
          <h3 className="text-sm font-semibold text-white">Recent Predictions</h3>
          {history.length > 0 && (
            <span className="text-xs text-gray-600 bg-white/5 px-1.5 py-0.5 rounded-full">
              {history.length}
            </span>
          )}
        </div>
        {history.length > 0 && (
          <button
            onClick={onClear}
            className="text-xs text-gray-600 hover:text-gray-400 transition-colors"
          >
            Clear
          </button>
        )}
      </div>

      {/* List */}
      {history.length === 0 ? (
        <div className="px-4 py-8 text-center">
          <div className="text-3xl mb-2 opacity-30 select-none">🏀</div>
          <p className="text-sm text-gray-600">No predictions yet</p>
          <p className="text-xs text-gray-700 mt-1">Your history will appear here</p>
        </div>
      ) : (
        <div className="divide-y divide-white/5 max-h-[520px] overflow-y-auto">
          <AnimatePresence initial={false}>
            {history.map((item, i) => (
              <motion.div
                key={item.id}
                initial={{ opacity: 0, x: 10 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -10 }}
                transition={{ delay: i * 0.03, duration: 0.25 }}
                className="px-4 py-3 hover:bg-white/3 transition-colors"
              >
                {/* Matchup row */}
                <div className="flex items-center gap-2 mb-1.5">
                  <MiniLogo abbr={item.homeTeam} />
                  <span
                    className={`text-xs font-medium truncate max-w-[70px] ${
                      item.result.predicted_winner === item.homeTeam
                        ? 'text-white'
                        : 'text-gray-500'
                    }`}
                  >
                    {item.homeTeam}
                  </span>
                  <span className="text-gray-700 text-xs">vs</span>
                  <MiniLogo abbr={item.awayTeam} />
                  <span
                    className={`text-xs font-medium truncate max-w-[70px] ${
                      item.result.predicted_winner === item.awayTeam
                        ? 'text-white'
                        : 'text-gray-500'
                    }`}
                  >
                    {item.awayTeam}
                  </span>
                  {item.isPlayoff && (
                    <span className="text-xs ml-auto shrink-0">🏆</span>
                  )}
                </div>

                {/* Result row */}
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    <div
                      className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                        CONFIDENCE_DOT[item.result.confidence] ?? 'bg-gray-500'
                      }`}
                    />
                    <span className="text-xs text-gray-400">
                      <span className="text-white font-medium">{item.result.predicted_winner}</span>
                      {' '}wins —{' '}
                      {(
                        (item.result.predicted_winner === item.homeTeam
                          ? item.result.home_win_prob
                          : item.result.away_win_prob) * 100
                      ).toFixed(1)}
                      %
                    </span>
                  </div>
                  <span className="text-xs text-gray-700 shrink-0 ml-2">
                    {timeAgo(item.timestamp)}
                  </span>
                </div>

                {/* Spread if present */}
                {item.spread != null && (
                  <p className="text-xs text-gray-700 mt-0.5">
                    Spread: {item.homeTeam} {item.spread > 0 ? '+' : ''}{item.spread}
                  </p>
                )}
              </motion.div>
            ))}
          </AnimatePresence>
        </div>
      )}
    </div>
  )
}
