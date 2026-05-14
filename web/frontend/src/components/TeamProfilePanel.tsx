import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { getTeamProfile, formatApiError, type TeamProfileResponse } from '../api/client'

function formatStatValue(v: number | string | boolean): string {
  if (typeof v === 'boolean') return v ? 'Yes' : 'No'
  if (typeof v === 'string') return v
  if (Number.isInteger(v)) return String(v)
  if (Math.abs(v) >= 100) return v.toFixed(1)
  return v.toFixed(3)
}

function ProfileCard({
  label,
  profile,
  error,
  loading,
}: {
  label: string
  profile: TeamProfileResponse | null
  error: string | null
  loading: boolean
}) {
  return (
    <div className="rounded-xl border border-white/[0.08] bg-white/[0.03] p-4 min-h-[120px] min-w-0 flex-1">
      <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-2">{label}</p>
      {loading && (
        <div className="space-y-2 animate-pulse">
          <div className="h-4 bg-white/[0.06] rounded w-3/4" />
          <div className="h-3 bg-white/[0.05] rounded w-full" />
          <div className="h-3 bg-white/[0.05] rounded w-5/6" />
        </div>
      )}
      {!loading && error && <p className="text-xs text-rose-400/90">{error}</p>}
      {!loading && !error && profile && (
        <div className="space-y-2">
          <p className="text-xs text-slate-400">
            Last in data: <span className="text-slate-200 tabular-nums">{profile.as_of}</span> vs{' '}
            <span className="text-white font-medium">{profile.opponent}</span>
            <span className="text-slate-600"> ({profile.last_role})</span>
          </p>
          <div className="max-h-36 overflow-y-auto pr-1 space-y-1 text-[11px] leading-snug">
            {Object.keys(profile.snapshot)
              .sort()
              .slice(0, 24)
              .map((k) => (
                <div key={k} className="flex justify-between gap-2 border-b border-white/[0.04] pb-1">
                  <span className="text-slate-500 truncate" title={k}>
                    {k.replace(/_/g, ' ')}
                  </span>
                  <span className="text-slate-200 tabular-nums shrink-0">
                    {formatStatValue(profile.snapshot[k])}
                  </span>
                </div>
              ))}
            {Object.keys(profile.snapshot).length > 24 && (
              <p className="text-[10px] text-slate-600 pt-1">
                +{Object.keys(profile.snapshot).length - 24} more in the model
              </p>
            )}
          </div>
        </div>
      )}
      {!loading && !error && !profile && (
        <p className="text-xs text-slate-600">Select a team to load its latest feature snapshot.</p>
      )}
    </div>
  )
}

export default function TeamProfilePanel({
  homeTeam,
  awayTeam,
}: {
  homeTeam: string
  awayTeam: string
}) {
  const [homeProfile, setHomeProfile] = useState<TeamProfileResponse | null>(null)
  const [awayProfile, setAwayProfile] = useState<TeamProfileResponse | null>(null)
  const [homeErr, setHomeErr] = useState<string | null>(null)
  const [awayErr, setAwayErr] = useState<string | null>(null)
  const [homeLoading, setHomeLoading] = useState(false)
  const [awayLoading, setAwayLoading] = useState(false)

  useEffect(() => {
    if (!homeTeam) {
      setHomeProfile(null)
      setHomeErr(null)
      setHomeLoading(false)
      return
    }
    let cancel = false
    setHomeLoading(true)
    setHomeErr(null)
    getTeamProfile(homeTeam)
      .then((p) => {
        if (!cancel) setHomeProfile(p)
      })
      .catch((e) => {
        if (!cancel) setHomeErr(formatApiError(e, 'Could not load team profile.'))
      })
      .finally(() => {
        if (!cancel) setHomeLoading(false)
      })
    return () => {
      cancel = true
    }
  }, [homeTeam])

  useEffect(() => {
    if (!awayTeam) {
      setAwayProfile(null)
      setAwayErr(null)
      setAwayLoading(false)
      return
    }
    let cancel = false
    setAwayLoading(true)
    setAwayErr(null)
    getTeamProfile(awayTeam)
      .then((p) => {
        if (!cancel) setAwayProfile(p)
      })
      .catch((e) => {
        if (!cancel) setAwayErr(formatApiError(e, 'Could not load team profile.'))
      })
      .finally(() => {
        if (!cancel) setAwayLoading(false)
      })
    return () => {
      cancel = true
    }
  }, [awayTeam])

  if (!homeTeam && !awayTeam) return null

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="mb-6"
    >
      <p className="eyebrow mb-2">Model inputs</p>
      <p className="text-xs text-slate-500 mb-3 max-w-2xl">
        Latest rows from your processed <span className="text-slate-400">features.csv</span> (what the
        model last saw for each side). Not live box scores.
      </p>
      <div className="flex flex-col md:flex-row gap-3">
        <ProfileCard
          key={`h-${homeTeam}`}
          label="Home"
          profile={homeProfile}
          error={homeErr}
          loading={homeLoading}
        />
        <ProfileCard
          key={`a-${awayTeam}`}
          label="Away"
          profile={awayProfile}
          error={awayErr}
          loading={awayLoading}
        />
      </div>
    </motion.div>
  )
}
