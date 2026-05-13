import { useState } from 'react'
import { motion } from 'framer-motion'
import type { TodayGame, InjuryReport, InjuryPlayer } from '../api/client'

// NBA CDN logo URLs use numeric team IDs.
const NBA_TEAM_IDS: Record<string, number> = {
  ATL: 1610612737, BOS: 1610612738, BKN: 1610612751, CHA: 1610612766,
  CHI: 1610612741, CLE: 1610612739, DAL: 1610612742, DEN: 1610612743,
  DET: 1610612765, GSW: 1610612744, HOU: 1610612745, IND: 1610612754,
  LAC: 1610612746, LAL: 1610612747, MEM: 1610612763, MIA: 1610612748,
  MIL: 1610612749, MIN: 1610612750, NOP: 1610612740, NYK: 1610612752,
  OKC: 1610612760, ORL: 1610612753, PHI: 1610612755, PHX: 1610612756,
  POR: 1610612757, SAC: 1610612758, SAS: 1610612759, TOR: 1610612761,
  UTA: 1610612762, WAS: 1610612764,
}

function teamLogoUrl(abbr: string): string {
  const id = NBA_TEAM_IDS[abbr]
  return id
    ? `https://cdn.nba.com/logos/nba/${id}/global/L/logo.svg`
    : ''
}

function TeamLogo({ abbr }: { abbr: string }) {
  const [imgError, setImgError] = useState(false)
  const src = teamLogoUrl(abbr)

  if (!src || imgError) {
    return (
      <div className="w-12 h-12 rounded-full bg-white/8 border border-white/10 flex items-center justify-center">
        <span className="text-xs font-bold text-gray-300">{abbr}</span>
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={abbr}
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

function InjuryBadges({
  players,
  max = 3,
}: {
  players: InjuryPlayer[]
  max?: number
}) {
  const relevant = players.filter((p) => p.status === 'Out' || p.status === 'Questionable')
  if (relevant.length === 0) return null

  const shown = relevant.slice(0, max)
  const rest = relevant.length - max

  return (
    <div className="flex flex-wrap gap-1 mt-1.5">
      {shown.map((p) => (
        <span
          key={p.name}
          className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded-md
                     bg-white/5 border border-white/8 text-gray-400 leading-none"
          title={`${p.name} — ${p.status}`}
        >
          <span>{STATUS_DOT[p.status] ?? '⚪'}</span>
          <span className="truncate max-w-[72px]">
            {p.name.split(' ').slice(-1)[0]}
          </span>
        </span>
      ))}
      {rest > 0 && (
        <span className="text-[10px] text-gray-600 self-center">+{rest} more</span>
      )}
    </div>
  )
}

const containerVariants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.07 } },
}

const cardVariants = {
  hidden: { opacity: 0, y: 18, scale: 0.97 },
  show: { opacity: 1, y: 0, scale: 1, transition: { duration: 0.3, ease: 'easeOut' } },
}

interface TodaysGamesProps {
  games: TodayGame[]
  tomorrowGames?: TodayGame[]
  injuries: InjuryReport
  onPredict: (homeTeam: string, awayTeam: string) => void
  isLoading?: boolean
}

function SkeletonCard() {
  return (
    <div className="glass-card rounded-2xl p-4 min-w-[220px] animate-pulse">
      <div className="flex items-center justify-between mb-3">
        <div className="w-10 h-10 rounded-full bg-white/8" />
        <div className="w-12 h-4 rounded bg-white/8" />
        <div className="w-10 h-10 rounded-full bg-white/8" />
      </div>
      <div className="flex justify-between mb-2">
        <div className="w-10 h-3 rounded bg-white/8" />
        <div className="w-10 h-3 rounded bg-white/8" />
      </div>
      <div className="w-full h-8 rounded-lg bg-white/8 mt-3" />
    </div>
  )
}

function GameCard({
  game,
  injuries,
  onPredict,
  dimmed = false,
}: {
  game: TodayGame
  injuries: InjuryReport
  onPredict: (homeTeam: string, awayTeam: string) => void
  dimmed?: boolean
}) {
  const homeInjuries = injuries[game.home_team] ?? []
  const awayInjuries = injuries[game.away_team] ?? []
  const isLive = game.status === 'In Progress'
  const isFinal = game.status === 'Final'
  const hasScore = isLive || isFinal

  return (
    <motion.div
      variants={cardVariants}
      className={`glass-card rounded-2xl p-4 snap-start shrink-0
                 w-[220px] sm:w-[248px] flex flex-col gap-3
                 border transition-colors ${
                   dimmed
                     ? 'border-white/4 opacity-70 hover:opacity-90 hover:border-white/10'
                     : 'border-white/6 hover:border-white/12'
                 }`}
    >
      {/* Status pill */}
      <div className="flex justify-center">
        {isLive ? (
          <span className="inline-flex items-center gap-1.5 text-[11px] px-2.5 py-1
                           rounded-full bg-emerald-500/12 border border-emerald-500/25
                           text-emerald-400 font-medium leading-none">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
            Live
          </span>
        ) : isFinal ? (
          <span className="text-[11px] px-2.5 py-1 rounded-full
                           bg-white/5 border border-white/10 text-gray-500 font-medium leading-none">
            Final
          </span>
        ) : (
          <span className={`text-[11px] px-2.5 py-1 rounded-full font-medium leading-none ${
            dimmed
              ? 'bg-slate-500/10 border border-slate-500/20 text-slate-400'
              : 'bg-blue-500/10 border border-blue-500/20 text-blue-400'
          }`}>
            {game.game_time}
          </span>
        )}
      </div>

      {/* Teams row */}
      <div className="flex items-center justify-between gap-2">
        {/* Away team */}
        <div className="flex flex-col items-center gap-1 min-w-0 flex-1">
          <TeamLogo abbr={game.away_team} />
          <span className={`text-xs font-bold ${dimmed ? 'text-gray-300' : 'text-white'}`}>
            {game.away_team}
          </span>
          {hasScore && (
            <span className={`text-lg font-bold tabular-nums leading-none ${
              isFinal && game.away_score !== null && game.home_score !== null
                ? game.away_score > game.home_score ? 'text-white' : 'text-gray-500'
                : 'text-white'
            }`}>
              {game.away_score ?? '—'}
            </span>
          )}
          <InjuryBadges players={awayInjuries} />
        </div>

        {/* Divider */}
        <div className="flex flex-col items-center gap-0.5 shrink-0">
          {hasScore ? (
            <span className="text-gray-600 font-bold text-xs">–</span>
          ) : (
            <span className="text-[10px] text-gray-600 font-bold tracking-widest">VS</span>
          )}
          <span className="text-[9px] text-gray-700 font-medium">@</span>
        </div>

        {/* Home team */}
        <div className="flex flex-col items-center gap-1 min-w-0 flex-1">
          <TeamLogo abbr={game.home_team} />
          <div className="flex items-center gap-1.5">
            <span className={`text-xs font-bold ${dimmed ? 'text-gray-300' : 'text-white'}`}>
              {game.home_team}
            </span>
            {game.home_spread != null && !hasScore && (
              <span className="text-[10px] font-medium text-slate-400 tabular-nums">
                {game.home_spread > 0 ? '+' : ''}{game.home_spread}
              </span>
            )}
          </div>
          {hasScore && (
            <span className={`text-lg font-bold tabular-nums leading-none ${
              isFinal && game.away_score !== null && game.home_score !== null
                ? game.home_score > game.away_score ? 'text-white' : 'text-gray-500'
                : 'text-white'
            }`}>
              {game.home_score ?? '—'}
            </span>
          )}
          <InjuryBadges players={homeInjuries} />
        </div>
      </div>

      {/* Predict button (only for scheduled games) */}
      {!hasScore && (
        <motion.button
          whileHover={{ scale: 1.02 }}
          whileTap={{ scale: 0.97 }}
          onClick={() => onPredict(game.home_team, game.away_team)}
          className={`w-full py-2 text-xs font-semibold rounded-xl
                     text-white border border-white/10
                     transition-all flex items-center justify-center gap-1.5 ${
                       dimmed
                         ? 'bg-gradient-to-r from-slate-600/60 to-slate-700/60 hover:from-slate-500/70 hover:to-slate-600/70'
                         : 'bg-gradient-to-r from-blue-600/80 to-violet-600/80 hover:from-blue-500/90 hover:to-violet-500/90'
                     }`}
        >
          <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M13 10V3L4 14h7v7l9-11h-7z"
            />
          </svg>
          Predict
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
}: TodaysGamesProps) {
  const hasTomorrow = tomorrowGames.length > 0

  return (
    <div className="mb-7">
      {/* Section header + today's games — hidden when today is empty but tomorrow has games */}
      {(isLoading || games.length > 0) && (
        <>
          <div className="flex items-center gap-3 mb-4">
            <div className="w-8 h-8 rounded-lg bg-emerald-500/15 border border-emerald-500/25 flex items-center justify-center">
              <svg className="w-4 h-4 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z"
                />
              </svg>
            </div>
            <div>
              <h2 className="text-base font-semibold text-white">Today's NBA Games</h2>
              <p className="text-xs text-gray-500">Click Predict to instantly run the model with live lineup data</p>
            </div>
            {!isLoading && (
              <span className="ml-auto text-xs text-gray-600 font-medium tabular-nums">
                {games.length} game{games.length !== 1 ? 's' : ''}
              </span>
            )}
          </div>

          {/* Loading skeletons */}
          {isLoading && (
            <div className="flex gap-3 overflow-x-auto pb-1 snap-x snap-mandatory">
              {[1, 2, 3].map((i) => (
                <div key={i} className="snap-start shrink-0 w-[220px] sm:w-[240px]">
                  <SkeletonCard />
                </div>
              ))}
            </div>
          )}

          {/* Today's game cards */}
          {!isLoading && games.length > 0 && (
            <motion.div
              variants={containerVariants}
              initial="hidden"
              animate="show"
              className="flex gap-3 overflow-x-auto pb-2 snap-x snap-mandatory
                         scrollbar-thin scrollbar-track-transparent scrollbar-thumb-white/10"
            >
              {games.map((game) => (
                <GameCard
                  key={game.game_id}
                  game={game}
                  injuries={injuries}
                  onPredict={onPredict}
                />
              ))}
            </motion.div>
          )}
        </>
      )}

      {/* No games today or tomorrow */}
      {!isLoading && games.length === 0 && !hasTomorrow && (
        <div className="glass-card rounded-2xl px-6 py-8 flex flex-col items-center gap-2 text-center">
          <span className="text-3xl select-none">🏀</span>
          <p className="text-sm text-gray-400 font-medium">No games scheduled today or tomorrow</p>
          <p className="text-xs text-gray-600">Use the manual predictor below</p>
        </div>
      )}

      {/* Tomorrow section */}
      {!isLoading && hasTomorrow && (
        <div className={games.length > 0 ? 'mt-5' : ''}>
          <div className="flex items-center gap-2 mb-3">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Tomorrow</span>
            <div className="flex-1 h-px bg-white/5" />
            <span className="text-xs text-gray-600 font-medium tabular-nums">
              {tomorrowGames.length} game{tomorrowGames.length !== 1 ? 's' : ''}
            </span>
          </div>
          <motion.div
            variants={containerVariants}
            initial="hidden"
            animate="show"
            className="flex gap-3 overflow-x-auto pb-2 snap-x snap-mandatory
                       scrollbar-thin scrollbar-track-transparent scrollbar-thumb-white/10"
          >
            {tomorrowGames.map((game) => (
              <GameCard
                key={game.game_id}
                game={game}
                injuries={injuries}
                onPredict={onPredict}
                dimmed
              />
            ))}
          </motion.div>
        </div>
      )}
    </div>
  )
}
