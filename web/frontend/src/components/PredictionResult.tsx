import { useState } from 'react'
import { motion } from 'framer-motion'

const LOGO_BASE = 'https://cdn.ssref.net/req/202505151/tlogo/br'

interface PredictionResultProps {
  homeTeam: string
  awayTeam: string
  homeName: string
  awayName: string
  homeProb: number
  awayProb: number
  winner: string
  confidence: string
  /** Calibrated home-win threshold (same rule as backend). */
  threshold: number
}

function TeamLogo({ abbr, size = 12 }: { abbr: string; size?: number }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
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
      src={`${LOGO_BASE}/${abbr}.png`}
      alt={abbr}
      style={{ width: size, height: size }}
      className="object-contain shrink-0"
      onError={() => setFailed(true)}
    />
  )
}

const CONFIDENCE_STYLES: Record<string, string> = {
  High: 'text-emerald-400 bg-emerald-400/10 border-emerald-400/25',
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
}: PredictionResultProps) {
  const confStyle = CONFIDENCE_STYLES[confidence] ?? CONFIDENCE_STYLES['Low']
  const winnerName = winner === homeTeam ? homeName : awayName
  const winnerProb = winner === homeTeam ? homeProb : awayProb
  const isHomeWinner = winner === homeTeam
  const favoriteTeam = homeProb >= awayProb ? homeTeam : awayTeam
  const thresholdNotFavorite = winner !== favoriteTeam

  const teams = [
    {
      abbr: homeTeam,
      name: homeName,
      prob: homeProb,
      isWinner: winner === homeTeam,
      label: 'Home win prob.',
    },
    {
      abbr: awayTeam,
      name: awayName,
      prob: awayProb,
      isWinner: winner === awayTeam,
      label: 'Away win prob.',
    },
  ]

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -10 }}
      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
      className="mt-6 pt-6 border-t border-white/8"
    >
      {/* Header */}
      <div className="flex items-center justify-between mb-5">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <span className="text-blue-400">✦</span>
          Prediction Result
        </h3>
        <span className={`px-2.5 py-1 rounded-full text-xs font-semibold border ${confStyle}`}>
          {confidence} Confidence
        </span>
      </div>

      {/* Probability bars */}
      <div className="space-y-3 mb-5">
        {teams.map(({ abbr, name, prob, isWinner, label }) => (
          <div key={abbr}>
            <div className="flex items-center justify-between mb-1.5">
              <div className="flex items-center gap-2">
                <TeamLogo abbr={abbr} size={20} />
                <span className={`text-sm font-medium truncate max-w-[160px] ${isWinner ? 'text-white' : 'text-gray-400'}`}>
                  {name}
                </span>
                <span className="text-xs text-gray-600 hidden sm:inline">{label}</span>
                {isWinner && (
                  <motion.span
                    initial={{ opacity: 0, scale: 0.7 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ delay: 0.8 }}
                    className="text-xs font-medium text-blue-400 bg-blue-400/10 px-1.5 py-0.5 rounded-md"
                  >
                    Predicted
                  </motion.span>
                )}
              </div>
              <motion.span
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.4 }}
                className={`text-sm font-bold tabular-nums ${isWinner ? 'text-white' : 'text-gray-500'}`}
              >
                {(prob * 100).toFixed(1)}%
              </motion.span>
            </div>

            {/* Bar track */}
            <div className="h-2.5 bg-white/5 rounded-full overflow-hidden">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${prob * 100}%` }}
                transition={{ duration: 1.1, delay: 0.2, ease: [0.22, 1, 0.36, 1] }}
                className="h-full rounded-full"
                style={{
                  background: isWinner
                    ? 'linear-gradient(90deg, #3b82f6, #8b5cf6)'
                    : 'rgba(255,255,255,0.1)',
                  boxShadow: isWinner ? '0 0 10px rgba(59,130,246,0.4)' : 'none',
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Winner highlight card */}
      <motion.div
        initial={{ opacity: 0, scale: 0.96 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.5, duration: 0.4, ease: 'easeOut' }}
        className="rounded-xl p-4 flex items-center gap-4"
        style={{
          background: isHomeWinner
            ? 'linear-gradient(135deg, rgba(59,130,246,0.1), rgba(139,92,246,0.08))'
            : 'linear-gradient(135deg, rgba(139,92,246,0.1), rgba(59,130,246,0.08))',
          border: `1px solid ${isHomeWinner ? 'rgba(59,130,246,0.2)' : 'rgba(139,92,246,0.2)'}`,
          boxShadow: isHomeWinner
            ? '0 0 20px rgba(59,130,246,0.08)'
            : '0 0 20px rgba(139,92,246,0.08)',
        }}
      >
        <div className="relative">
          <TeamLogo abbr={winner} size={48} />
          <div
            className="absolute inset-0 rounded-full"
            style={{
              background: isHomeWinner
                ? 'radial-gradient(circle, rgba(59,130,246,0.2), transparent 70%)'
                : 'radial-gradient(circle, rgba(139,92,246,0.2), transparent 70%)',
              filter: 'blur(8px)',
            }}
          />
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-xs text-gray-500 uppercase tracking-wider font-medium mb-0.5">
            Predicted winner (threshold rule)
          </p>
          <p className="text-lg font-bold text-white truncate">{winnerName}</p>
          <p className={`text-sm font-semibold ${isHomeWinner ? 'text-blue-400' : 'text-violet-400'}`}>
            {(winnerProb * 100).toFixed(1)}% calibrated win chance for this side
          </p>
          <p className="text-xs text-gray-600 mt-1.5 leading-relaxed">
            Winner (T = {threshold.toFixed(3)}): {homeTeam} (home) is picked when P(home win) ≥{' '}
            {(threshold * 100).toFixed(1)}%; otherwise {awayTeam} (away) is picked.
          </p>
          {thresholdNotFavorite && (
            <p className="text-xs text-amber-400/90 mt-1.5 leading-relaxed">
              The threshold favors {winnerName} even though the other team has a higher raw win
              probability — use the two percentages above, not only the longer bar.
            </p>
          )}
        </div>
        <div className="text-2xl select-none">🏆</div>
      </motion.div>
    </motion.div>
  )
}
