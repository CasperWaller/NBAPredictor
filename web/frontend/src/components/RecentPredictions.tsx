import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import type { RecentPrediction } from '../api/client'
import { isThresholdOverride, modelLabel, rawFavoriteAbbr } from '../lib/predictionMeta'
import { getNbaTeamLogoUrl } from '../lib/teamLogos'

interface RecentPredictionsProps {
  history: RecentPrediction[]
  onClear: () => void
}

function MiniLogo({ abbr }: { abbr: string }) {
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    setFailed(false)
  }, [abbr])
  const src = getNbaTeamLogoUrl(abbr)
  if (!src || failed) {
    return (
      <div className="w-7 h-7 rounded-full bg-white/10 flex items-center justify-center shrink-0 border border-white/[0.06]">
        <span className="text-gray-500 font-bold" style={{ fontSize: 9 }}>{abbr.slice(0, 2)}</span>
      </div>
    )
  }
  return (
    <img
      src={src}
      alt=""
      className="w-7 h-7 object-contain shrink-0"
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
    <div className="glass-card rounded-[var(--radius-card)] overflow-hidden">
      <div className="px-5 py-4 border-b border-white/[0.06] bg-white/[0.02]">
        <p className="eyebrow mb-1">History</p>
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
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
                d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
              />
            </svg>
            <h2 id="history-heading" className="text-sm font-semibold text-white tracking-tight truncate">
              Recent predictions
            </h2>
            {history.length > 0 && (
              <span className="text-[11px] text-slate-500 bg-white/[0.06] border border-white/[0.08] px-2 py-0.5 rounded-full tabular-nums shrink-0">
                {history.length}
              </span>
            )}
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="focus-ring text-[11px] font-medium text-slate-500 hover:text-slate-300 transition-colors rounded-lg px-2 py-1 -mr-2"
              aria-label="Clear prediction history"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {history.length === 0 ? (
        <div className="px-5 py-12 text-center">
          <div className="text-3xl mb-3 opacity-25 select-none" aria-hidden>
            🏀
          </div>
          <p className="text-sm text-slate-500 font-medium">No predictions yet</p>
          <p className="text-xs text-slate-600 mt-1">Run a pick below — it will land here.</p>
        </div>
      ) : (
        <div className="divide-y divide-white/[0.05] max-h-[min(560px,70vh)] overflow-y-auto overscroll-contain">
          <AnimatePresence initial={false}>
            {history.map((item, i) => {
              const r = item.result
              const flip = isThresholdOverride(r)
              const rawFav = rawFavoriteAbbr(r)
              const model = r.model_used ?? 'regular_model'

              return (
                <motion.article
                  key={item.id}
                  initial={{ opacity: 0, x: 8 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -8 }}
                  transition={{ delay: i * 0.02, duration: 0.22 }}
                  className="px-5 py-4 hover:bg-white/[0.03] transition-colors"
                  aria-labelledby={`hist-${item.id}-title`}
                >
                  <div className="flex items-start justify-between gap-3 mb-3">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2 mb-2">
                        <MiniLogo abbr={item.homeTeam} />
                        <span
                          id={`hist-${item.id}-title`}
                          className={`text-sm font-semibold truncate ${
                            r.predicted_winner === item.homeTeam ? 'text-white' : 'text-slate-500'
                          }`}
                        >
                          {item.homeName}
                        </span>
                        <span className="text-slate-600 text-xs font-medium">vs</span>
                        <MiniLogo abbr={item.awayTeam} />
                        <span
                          className={`text-sm font-semibold truncate ${
                            r.predicted_winner === item.awayTeam ? 'text-white' : 'text-slate-500'
                          }`}
                        >
                          {item.awayName}
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <span
                          className={`text-[10px] font-semibold uppercase tracking-wide px-2 py-0.5 rounded-md border ${
                            model === 'playoff_model'
                              ? 'bg-amber-500/12 border-amber-500/30 text-amber-200'
                              : 'bg-white/[0.05] border-white/10 text-slate-400'
                          }`}
                        >
                          {modelLabel(model)}
                        </span>
                        <span className="text-[10px] font-medium px-2 py-0.5 rounded-md bg-white/[0.05] border border-white/10 text-slate-400">
                          Playoff: {item.isPlayoff ? 'On' : 'Off'}
                        </span>
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded-md bg-sky-500/10 border border-sky-500/25 text-sky-200/95 tabular-nums">
                          T = {r.threshold.toFixed(3)}
                        </span>
                      </div>
                    </div>
                    <time
                      className="text-[11px] text-slate-600 shrink-0 tabular-nums"
                      dateTime={item.timestamp}
                    >
                      {timeAgo(item.timestamp)}
                    </time>
                  </div>

                  <div className="grid grid-cols-2 gap-2 mb-2">
                    <div className="rounded-lg bg-white/[0.04] border border-white/[0.06] px-3 py-2">
                      <p className="text-[10px] text-slate-500 uppercase tracking-wide mb-0.5">Home</p>
                      <p className="text-sm font-bold text-white tabular-nums">
                        {(r.home_win_prob * 100).toFixed(1)}%
                      </p>
                    </div>
                    <div className="rounded-lg bg-white/[0.04] border border-white/[0.06] px-3 py-2">
                      <p className="text-[10px] text-slate-500 uppercase tracking-wide mb-0.5">Away</p>
                      <p className="text-sm font-bold text-white tabular-nums">
                        {(r.away_win_prob * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>

                  <div className="flex items-start gap-2 mb-1">
                    <div
                      className={`w-1.5 h-1.5 rounded-full shrink-0 mt-1.5 ${
                        CONFIDENCE_DOT[r.confidence] ?? 'bg-gray-500'
                      }`}
                      aria-hidden
                    />
                    <p className="text-xs text-slate-400 leading-snug">
                      Pick: <span className="text-white font-semibold">{r.predicted_winner}</span>
                      {' · '}
                      <span className="tabular-nums">
                        {(
                          (r.predicted_winner === item.homeTeam
                            ? r.home_win_prob
                            : r.away_win_prob) * 100
                        ).toFixed(1)}
                        %
                      </span>
                      {flip && (
                        <span className="text-amber-200/90">
                          {' '}
                          · Threshold disagrees with raw favorite ({rawFav})
                        </span>
                      )}
                    </p>
                  </div>

                  {item.spread != null && (
                    <p className="text-[11px] text-slate-600 tabular-nums">
                      Spread (home): {item.spread > 0 ? '+' : ''}
                      {item.spread}
                    </p>
                  )}
                </motion.article>
              )
            })}
          </AnimatePresence>
        </div>
      )}
    </div>
  )
}
