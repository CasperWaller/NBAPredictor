import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import type { TodayGame, InjuryReport, InjuryPlayer } from '../api/client'
import { getNbaTeamLogoUrl } from '../lib/teamLogos'

function TeamLogo({ abbr }: { abbr: string }) {
  const [imgError, setImgError] = useState(false)
  useEffect(() => {
    setImgError(false)
  }, [abbr])
  const src = getNbaTeamLogoUrl(abbr) ?? ''

  if (!src || imgError) {
    return (
      <div className="w-12 h-12 rounded-full bg-white/[0.07] border border-white/[0.08] flex items-center justify-center">
        <span className="text-xs font-bold text-slate-300">{abbr}</span>
      </div>
    )
  }

  return (
    <img
      src={src}
      alt=""
      className="w-12 h-12 object-contain select-none"
      onError={() => setImgError(true)}
      draggable={false}
    />
  )
}

const STATUS_DOT: Record<string, string> = {
  Out: '🔴',
  Questionable: '🟡',
  Probable: '🟢',
}

function InjuryBadges({ players, max = 3 }: { players: InjuryPlayer[]; max?: number }) {
  const relevant = players.filter((p) => p.status === 'Out' || p.status === 'Questionable')
  if (relevant.length === 0) return null

  const shown = relevant.slice(0, max)
  const rest = relevant.length - max

  return (
    <div className="flex flex-wrap gap-1 mt-1.5 justify-center">
      {shown.map((p) => (
        <span
          key={p.name}
          className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md bg-white/[0.05] border border-white/[0.08] text-slate-400 leading-none"
          title={`${p.name} — ${p.status}`}
        >
          <span>{STATUS_DOT[p.status] ?? '⚪'}</span>
          <span className="truncate max-w-[72px]">{p.name.split(' ').slice(-1)[0]}</span>
        </span>
      ))}
      {rest > 0 && (
        <span className="text-[10px] text-slate-600 self-center">+{rest} more</span>
      )}
    </div>
  )
}

const containerVariants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.05 } },
}

const cardVariants = {
  hidden: { opacity: 0, y: 14, scale: 0.99 },
  show: { opacity: 1, y: 0, scale: 1, transition: { duration: 0.28, ease: 'easeOut' } },
}

interface TodaysGamesProps {
  games: TodayGame[]
  tomorrowGames?: TodayGame[]
  injuries: InjuryReport
  onPredict: (
    homeTeam: string,
    awayTeam: string,
    options?: { isPlayoff?: boolean; spread?: number | null },
  ) => void
  isLoading?: boolean
  isPredicting?: boolean
  /** When set, replaces the default "Schedule" / "Today's games" copy. */
  scheduleEyebrow?: string
  scheduleTitle?: string
  scheduleDescription?: string
  /** Hide the tomorrow row (used for single-date browse). */
  showTomorrowSection?: boolean
  /** Affects empty-state copy when there are no games. */
  isBrowseMode?: boolean
}

function SkeletonCard() {
  return (
    <div className="glass-card rounded-[var(--radius-card)] p-4 animate-pulse border border-white/[0.05]">
      <div className="flex items-center justify-center gap-2 mb-4">
        <div className="h-5 w-16 rounded-full bg-white/[0.08]" />
      </div>
      <div className="flex items-center justify-between mb-4">
        <div className="w-12 h-12 rounded-full bg-white/[0.08]" />
        <div className="w-10 h-4 rounded bg-white/[0.08]" />
        <div className="w-12 h-12 rounded-full bg-white/[0.08]" />
      </div>
      <div className="h-9 rounded-lg bg-white/[0.08]" />
    </div>
  )
}

function GameCard({
  game,
  injuries,
  onPredict,
  dimmed = false,
  predictDisabled,
}: {
  game: TodayGame
  injuries: InjuryReport
  onPredict: (
    homeTeam: string,
    awayTeam: string,
    options?: { isPlayoff?: boolean; spread?: number | null },
  ) => void
  dimmed?: boolean
  predictDisabled: boolean
}) {
  const homeInjuries = injuries[game.home_team] ?? []
  const awayInjuries = injuries[game.away_team] ?? []
  const isLive = game.status === 'In Progress'
  const isFinal = game.status === 'Final'
  const hasScore = isLive || isFinal

  const predictLabel = `Run prediction for ${game.away_team} at ${game.home_team}`

  return (
    <motion.div
      variants={cardVariants}
      className={`glass-card rounded-[var(--radius-card)] p-4 flex flex-col gap-3
                 border transition-colors w-full min-w-0
                 ${
                   dimmed
                     ? 'border-white/[0.05] opacity-[0.88] hover:opacity-95 hover:border-white/10'
                     : 'border-white/[0.08] hover:border-white/14'
                 }`}
    >
      <div className="flex flex-col items-center gap-1.5">
        <div className="flex justify-center flex-wrap gap-1.5">
          {game.is_playoff && (
            <span className="inline-flex items-center text-[10px] px-2 py-0.5 rounded-full font-semibold bg-amber-500/14 border border-amber-500/28 text-amber-300 leading-none">
              Playoff
            </span>
          )}
          {isLive ? (
            <span className="inline-flex items-center gap-1.5 text-[11px] px-2.5 py-1 rounded-full bg-emerald-500/12 border border-emerald-500/26 text-emerald-400 font-medium leading-none">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              Live
            </span>
          ) : isFinal ? (
            <span className="text-[11px] px-2.5 py-1 rounded-full bg-white/[0.05] border border-white/10 text-slate-500 font-medium leading-none">
              Final
            </span>
          ) : (
            <span
              className={`text-[11px] px-2.5 py-1 rounded-full font-medium leading-none ${
                dimmed
                  ? 'bg-slate-500/10 border border-slate-500/22 text-slate-400'
                  : 'bg-sky-500/12 border border-sky-500/26 text-sky-300'
              }`}
            >
              {game.game_time}
            </span>
          )}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 sm:gap-3">
        <div className="flex flex-col items-center gap-1 min-w-0 flex-1">
          <TeamLogo abbr={game.away_team} />
          <span className={`text-xs font-bold truncate max-w-full ${dimmed ? 'text-slate-300' : 'text-white'}`}>
            {game.away_team}
          </span>
          {hasScore && (
            <span
              className={`text-lg font-bold tabular-nums leading-none ${
                isFinal && game.away_score !== null && game.home_score !== null
                  ? game.away_score > game.home_score
                    ? 'text-white'
                    : 'text-slate-500'
                  : 'text-white'
              }`}
            >
              {game.away_score ?? '—'}
            </span>
          )}
          <InjuryBadges players={awayInjuries} />
        </div>

        <div className="flex flex-col items-center gap-0.5 shrink-0 px-1">
          {hasScore ? (
            <span className="text-slate-600 font-bold text-xs">–</span>
          ) : (
            <span className="text-[10px] text-slate-500 font-bold tracking-widest">VS</span>
          )}
          <span className="text-[9px] text-slate-600 font-medium">@</span>
        </div>

        <div className="flex flex-col items-center gap-1 min-w-0 flex-1">
          <TeamLogo abbr={game.home_team} />
          <div className="flex items-center gap-1.5 max-w-full">
            <span className={`text-xs font-bold truncate ${dimmed ? 'text-slate-300' : 'text-white'}`}>
              {game.home_team}
            </span>
            {game.home_spread != null && !hasScore && (
              <span className="text-[10px] font-medium text-slate-400 tabular-nums shrink-0">
                {game.home_spread > 0 ? '+' : ''}{game.home_spread}
              </span>
            )}
          </div>
          {hasScore && (
            <span
              className={`text-lg font-bold tabular-nums leading-none ${
                isFinal && game.away_score !== null && game.home_score !== null
                  ? game.home_score > game.away_score
                    ? 'text-white'
                    : 'text-slate-500'
                  : 'text-white'
              }`}
            >
              {game.home_score ?? '—'}
            </span>
          )}
          <InjuryBadges players={homeInjuries} />
        </div>
      </div>

      {!hasScore && (
        <motion.button
          whileHover={{ scale: predictDisabled ? 1 : 1.02 }}
          whileTap={{ scale: predictDisabled ? 1 : 0.98 }}
          onClick={() =>
            onPredict(game.home_team, game.away_team, {
              isPlayoff: game.is_playoff ?? false,
              spread: game.home_spread ?? null,
            })
          }
          disabled={predictDisabled}
          aria-label={predictLabel}
          aria-busy={predictDisabled}
          className={`focus-ring w-full py-2.5 text-xs font-semibold rounded-xl text-white border transition-all flex items-center justify-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed disabled:pointer-events-none ${
            dimmed
              ? 'border-white/10 bg-gradient-to-r from-slate-600/55 to-slate-700/55 hover:from-slate-500/65 hover:to-slate-600/65'
              : 'border-white/12 bg-gradient-to-r from-sky-600/85 to-violet-600/85 hover:from-sky-500/95 hover:to-violet-500/95 shadow-md shadow-sky-900/20'
          }`}
        >
          {predictDisabled ? (
            <>
              <span
                className="w-3.5 h-3.5 border-2 border-white/25 border-t-white rounded-full animate-spin"
                aria-hidden
              />
              Working…
            </>
          ) : (
            <>
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
              </svg>
              Predict
            </>
          )}
        </motion.button>
      )}
    </motion.div>
  )
}

export default function TodaysGames({
  games,
  tomorrowGames = [],
  injuries,
  onPredict,
  isLoading = false,
  isPredicting = false,
  scheduleEyebrow,
  scheduleTitle,
  scheduleDescription,
  showTomorrowSection = true,
  isBrowseMode = false,
}: TodaysGamesProps) {
  const hasTomorrow = tomorrowGames.length > 0 && showTomorrowSection
  const eyebrow = scheduleEyebrow ?? 'Schedule'
  const title = scheduleTitle ?? "Today's games"
  const description =
    scheduleDescription ??
    "Use a card to jump straight into the predictor with this matchup's playoff flag and spread when available."

  const gridClass =
    'grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4 gap-4'

  return (
    <div className="mb-[var(--space-section)]">
      {(isLoading || games.length > 0 || isBrowseMode) && (
        <>
          <header className="mb-5 flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">{eyebrow}</p>
              <h2 id="schedule-heading" className="text-xl font-bold text-white tracking-tight">
                {title}
              </h2>
              <p className="text-sm text-slate-500 mt-1 max-w-xl">{description}</p>
            </div>
            {!isLoading && (
              <span className="text-xs text-slate-600 font-medium tabular-nums sm:mb-0.5">
                {games.length} game{games.length !== 1 ? 's' : ''}
              </span>
            )}
          </header>

          {isLoading && (
            <div className={gridClass}>
              {[1, 2, 3, 4].map((i) => (
                <SkeletonCard key={i} />
              ))}
            </div>
          )}

          {!isLoading && games.length > 0 && (
            <motion.div
              variants={containerVariants}
              initial="hidden"
              animate="show"
              className={gridClass}
              aria-busy={isPredicting}
            >
              {games.map((game) => (
                <GameCard
                  key={game.game_id}
                  game={game}
                  injuries={injuries}
                  onPredict={onPredict}
                  predictDisabled={isPredicting}
                />
              ))}
            </motion.div>
          )}

          {!isLoading && isBrowseMode && games.length === 0 && (
            <div className="glass-card rounded-[var(--radius-card)] px-6 py-10 flex flex-col items-center gap-2 text-center border border-white/[0.06]">
              <span className="text-3xl select-none opacity-90" aria-hidden>
                📅
              </span>
              <p className="text-sm text-slate-400 font-medium">No NBA games on this date</p>
              <p className="text-xs text-slate-600">Pick another date or return to the live schedule.</p>
            </div>
          )}
        </>
      )}

      {!isLoading && games.length === 0 && !hasTomorrow && !isBrowseMode && (
        <div className="glass-card rounded-[var(--radius-card)] px-6 py-10 flex flex-col items-center gap-2 text-center border border-white/[0.06]">
          <span className="text-3xl select-none opacity-90" aria-hidden>
            🏀
          </span>
          <p className="text-sm text-slate-400 font-medium">No games scheduled today or tomorrow</p>
          <p className="text-xs text-slate-600">Use the manual predictor below, or browse another date above.</p>
        </div>
      )}

      {!isLoading && hasTomorrow && (
        <div className={games.length > 0 || isBrowseMode ? 'mt-10' : ''}>
          <div className="flex items-center gap-2 mb-4">
            <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-[0.18em]">
              Tomorrow
            </span>
            <div className="flex-1 h-px bg-white/[0.06]" />
            <span className="text-xs text-slate-600 font-medium tabular-nums">
              {tomorrowGames.length} game{tomorrowGames.length !== 1 ? 's' : ''}
            </span>
          </div>
          <motion.div
            variants={containerVariants}
            initial="hidden"
            animate="show"
            className={gridClass}
          >
            {tomorrowGames.map((game) => (
              <GameCard
                key={game.game_id}
                game={game}
                injuries={injuries}
                onPredict={onPredict}
                dimmed
                predictDisabled={isPredicting}
              />
            ))}
          </motion.div>
        </div>
      )}
    </div>
  )
}
