import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import {
  isThresholdOverride,
  modelLabel,
  rawFavoriteAbbr,
} from '../lib/predictionMeta'
import type { PredictResponse } from '../api/client'
import { getNbaTeamLogoUrl } from '../lib/teamLogos'

interface PredictionResultProps {
  homeTeam: string
  awayTeam: string
  homeName: string
  awayName: string
  homeProb: number
  awayProb: number
  winner: string
  confidence: string
  threshold: number
  modelUsed?: PredictResponse['model_used']
  /** Whether "Playoff game" was enabled for this request (drives model routing with backend). */
  playoffModeRequested: boolean
}

function TeamLogo({ abbr, size = 12 }: { abbr: string; size?: number }) {
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    setFailed(false)
  }, [abbr])
  const src = getNbaTeamLogoUrl(abbr)
  if (!src || failed) {
    return (
      <div
        className="rounded-full bg-white/10 flex items-center justify-center shrink-0"
        style={{ width: size, height: size }}
      >
        <span className="text-gray-400 font-bold" style={{ fontSize: size * 0.35 }}>
          {abbr.slice(0, 2)}
        </span>
      </div>
    )
  }
  return (
    <img
      src={src}
      alt=""
      style={{ width: size, height: size }}
      className="object-contain shrink-0"
      onError={() => setFailed(true)}
    />
  )
}

const CONFIDENCE_STYLES: Record<string, string> = {
  High: 'text-emerald-400 bg-emerald-400/10 border-emerald-400/22',
  Medium: 'text-amber-400 bg-amber-400/10 border-amber-400/25',
  Low: 'text-orange-400 bg-orange-400/10 border-orange-400/25',
}

export default function PredictionResult({
  homeTeam,
  awayTeam,
  homeName,
  awayName,
  homeProb,
  awayProb,
  winner,
  confidence,
  threshold,
  modelUsed,
  playoffModeRequested,
}: PredictionResultProps) {
  const confStyle = CONFIDENCE_STYLES[confidence] ?? CONFIDENCE_STYLES['Low']
  const winnerName = winner === homeTeam ? homeName : awayName
  const winnerProb = winner === homeTeam ? homeProb : awayProb
  const isHomeWinner = winner === homeTeam

  const res: PredictResponse = {
    home_win_prob: homeProb,
    away_win_prob: awayProb,
    predicted_winner: winner,
    confidence,
    threshold,
    home_team: homeTeam,
    away_team: awayTeam,
    model_used: modelUsed,
  }
  const thresholdFlip = isThresholdOverride(res)
  const rawFav = rawFavoriteAbbr(res)
  const rawFavName = rawFav === homeTeam ? homeName : awayName
  const model = modelUsed ?? 'regular_model'

  const teams = [
    {
      abbr: homeTeam,
      name: homeName,
      prob: homeProb,
      isWinner: winner === homeTeam,
      probLabel: 'P (home)',
    },
    {
      abbr: awayTeam,
      name: awayName,
      prob: awayProb,
      isWinner: winner === awayTeam,
      probLabel: 'P (away)',
    },
  ]

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -10 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
      className="mt-8 pt-8 border-t border-white/[0.07]"
    >
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-4 mb-6">
        <div>
          <h3 className="text-base font-semibold text-white tracking-tight flex items-center gap-2">
            <span className="text-sky-400" aria-hidden>
              ✦
            </span>
            Result
          </h3>
          <p className="text-xs text-slate-500 mt-1 max-w-xl">
            Calibrated probabilities and the threshold rule used in training (home wins if P(home) ≥
            T).
          </p>
        </div>
        <span
          className={`self-start px-3 py-1.5 rounded-full text-xs font-semibold border shrink-0 ${confStyle}`}
        >
          {confidence} confidence
        </span>
      </div>

      {/* Model & context */}
      <div className="flex flex-wrap gap-2 mb-6" role="status" aria-label="Model and rule context">
        <span
          className={`inline-flex items-center text-xs font-medium px-3 py-1.5 rounded-lg border ${
            model === 'playoff_model'
              ? 'bg-amber-500/12 border-amber-500/28 text-amber-200'
              : 'bg-white/[0.06] border-white/10 text-slate-300'
          }`}
        >
          Model: {modelLabel(model)}
        </span>
        <span className="inline-flex items-center text-xs font-medium px-3 py-1.5 rounded-lg bg-white/[0.06] border border-white/10 text-slate-300">
          Playoff mode: <span className="ml-1.5 text-white">{playoffModeRequested ? 'On' : 'Off'}</span>
        </span>
        <span className="inline-flex items-center text-xs font-medium px-3 py-1.5 rounded-lg bg-sky-500/10 border border-sky-500/25 text-sky-200 tabular-nums">
          Threshold T = {threshold.toFixed(3)}
          <span className="text-slate-500 font-normal ml-2 hidden sm:inline">({(threshold * 100).toFixed(1)}% P(home) floor)</span>
        </span>
      </div>

      {/* Probability bars */}
      <div className="space-y-4 mb-6">
        {teams.map(({ abbr, name, prob, isWinner, probLabel }) => (
          <div key={abbr}>
            <div className="flex items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2 min-w-0">
                <TeamLogo abbr={abbr} size={22} />
                <span
                  className={`text-sm font-medium truncate ${isWinner ? 'text-white' : 'text-slate-400'}`}
                >
                  {name}
                </span>
                <span className="text-[11px] text-slate-600 shrink-0 tabular-nums">{probLabel}</span>
                {thresholdFlip && abbr === winner && (
                  <motion.span
                    initial={{ opacity: 0, scale: 0.85 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ delay: 0.35 }}
                    className="text-[11px] font-medium text-sky-300 bg-sky-500/15 border border-sky-500/25 px-2 py-0.5 rounded-md shrink-0"
                  >
                    Threshold pick
                  </motion.span>
                )}
                {thresholdFlip && abbr === rawFav && (
                  <span className="text-[11px] font-medium text-slate-400 bg-white/[0.06] border border-white/10 px-2 py-0.5 rounded-md shrink-0">
                    Raw favorite
                  </span>
                )}
              </div>
              <motion.span
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.25 }}
                className={`text-sm font-bold tabular-nums shrink-0 ${isWinner ? 'text-white' : 'text-slate-500'}`}
              >
                {(prob * 100).toFixed(1)}%
              </motion.span>
            </div>

            <div
              className="h-2.5 bg-white/[0.06] rounded-full overflow-hidden border border-white/[0.04]"
              role="progressbar"
              aria-valuenow={Math.round(prob * 1000) / 10}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`${name} win probability`}
            >
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${prob * 100}%` }}
                transition={{ duration: 0.95, delay: 0.1, ease: [0.22, 1, 0.36, 1] }}
                className="h-full rounded-full"
                style={{
                  background:
                    abbr === rawFav
                      ? 'linear-gradient(90deg, #38bdf8, #6366f1)'
                      : 'rgba(255,255,255,0.12)',
                  boxShadow:
                    abbr === rawFav ? '0 0 14px rgba(56, 189, 248, 0.25)' : 'none',
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Raw favorite vs threshold — only when flip */}
      {thresholdFlip && (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-6 p-4 rounded-xl bg-amber-500/8 border border-amber-500/22 text-sm text-amber-100/95 leading-relaxed"
        >
          <p className="font-semibold text-amber-200 mb-1">Raw favorite vs threshold pick</p>
          <p className="text-amber-100/85 text-xs sm:text-sm">
            <span className="text-white font-medium">{rawFavName}</span> has the higher raw win
            probability, but the model&rsquo;s <span className="font-medium">declared winner</span>{' '}
            after the T rule is <span className="text-white font-medium">{winnerName}</span>. Compare
            both percentages above — the longer bar marks the raw favorite; &ldquo;Threshold pick&rdquo;
            marks the side that clears the home threshold rule.
          </p>
        </motion.div>
      )}

      {/* Winner highlight */}
      <motion.div
        initial={{ opacity: 0, scale: 0.98 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.25, duration: 0.35, ease: 'easeOut' }}
        className="rounded-[var(--radius-card)] p-5 flex items-start gap-4"
        style={{
          background: isHomeWinner
            ? 'linear-gradient(145deg, rgba(56,189,248,0.09), rgba(99,102,241,0.06))'
            : 'linear-gradient(145deg, rgba(139,92,246,0.1), rgba(59,130,246,0.05))',
          border: `1px solid ${
            isHomeWinner ? 'rgba(56,189,248,0.22)' : 'rgba(167,139,250,0.22)'
          }`,
        }}
      >
        <div className="relative shrink-0">
          <TeamLogo abbr={winner} size={52} />
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-[11px] text-slate-500 uppercase tracking-[0.18em] font-semibold mb-1">
            Declared winner
          </p>
          <p className="text-xl font-bold text-white tracking-tight truncate">{winnerName}</p>
          <p
            className={`text-sm font-semibold mt-1 tabular-nums ${isHomeWinner ? 'text-sky-300' : 'text-violet-300'}`}
          >
            {(winnerProb * 100).toFixed(1)}% win probability for this side
          </p>
          <p className="text-xs text-slate-500 mt-3 leading-relaxed">
            Rule: pick {homeTeam} when P(home) ≥ {(threshold * 100).toFixed(1)}%; otherwise pick{' '}
            {awayTeam}. Same logic as model training.
          </p>
        </div>
        <div className="text-2xl select-none shrink-0 opacity-90" aria-hidden>
          🏆
        </div>
      </motion.div>
    </motion.div>
  )
}
