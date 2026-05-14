import axios from 'axios'

const API_BASE = 'http://localhost:8000'

export const api = axios.create({ baseURL: API_BASE })

// Attach auth token to every request
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('nba_token')
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

// Auto-logout on 401
api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      localStorage.removeItem('nba_token')
      window.location.reload()
    }
    return Promise.reject(err)
  },
)

// ── Types ──────────────────────────────────────────────────────────────────────

export interface Team {
  abbr: string
  name: string
}

export interface InjuryPlayer {
  name: string
  status: string
}

export type InjuryReport = Record<string, InjuryPlayer[]>

export interface TodayGame {
  game_id: string
  home_team: string
  away_team: string
  game_time: string
  status: 'Scheduled' | 'In Progress' | 'Final'
  home_score: number | null
  away_score: number | null
  home_spread?: number | null
  /** From ESPN season / slate heuristic; drives card Predict payload. */
  is_playoff?: boolean
}

export interface TodaysGamesResponse {
  games: TodayGame[]
  tomorrow_games: TodayGame[]
  injuries: InjuryReport
}

export interface ScheduleResponse {
  date: string
  games: TodayGame[]
}

export interface TeamProfileResponse {
  team: string
  team_name: string
  as_of: string
  last_role: string
  opponent: string
  snapshot: Record<string, number | string | boolean>
}

export interface PlayerSearchHit {
  id: number
  full_name: string
  is_active: boolean
}

export interface PlayerGameLogResponse {
  player_id: number
  season: string
  games: Record<string, string | number | null>[]
  message?: string
}

export interface PredictRequest {
  home_team: string
  away_team: string
  is_playoff: boolean
  spread?: number | null
  injuries?: InjuryReport | null
}

export interface PredictResponse {
  home_win_prob: number
  away_win_prob: number
  predicted_winner: string
  confidence: string
  threshold: number
  home_team: string
  away_team: string
  /** Which artifact was used (`playoff_model` only when playoff path was taken and loaded). */
  model_used?: 'regular_model' | 'playoff_model'
}

export interface RecentPrediction {
  id: string
  homeTeam: string
  awayTeam: string
  homeName: string
  awayName: string
  isPlayoff: boolean
  spread?: number | null
  result: PredictResponse
  timestamp: string
}

/** Readable message from FastAPI / axios errors. */
export function formatApiError(err: unknown, fallback: string): string {
  const data = (err as { response?: { data?: { detail?: unknown } } })?.response?.data?.detail
  if (typeof data === 'string') return data
  if (Array.isArray(data) && data.length > 0 && typeof data[0] === 'object' && data[0] !== null) {
    const msg = (data[0] as { msg?: string }).msg
    if (typeof msg === 'string') return msg
  }
  return fallback
}

export async function login(username: string, password: string) {
  const res = await api.post('/auth/login', { username, password })
  localStorage.setItem('nba_token', res.data.access_token)
  return res.data
}

export function logout() {
  localStorage.removeItem('nba_token')
}

export async function getMe(): Promise<{ username: string }> {
  const res = await api.get('/auth/me')
  return res.data
}

export async function getTeams(): Promise<Team[]> {
  const res = await api.get('/teams')
  return res.data
}

export async function predictGame(data: PredictRequest): Promise<PredictResponse> {
  const res = await api.post('/predict', data)
  return res.data
}

export async function getTodaysGames(opts?: { refresh?: boolean }): Promise<TodaysGamesResponse> {
  const res = await api.get('/today', {
    params: opts?.refresh ? { refresh: true } : {},
  })
  return res.data
}

export async function getSchedule(
  date: string,
  team?: string,
  opts?: { refresh?: boolean },
): Promise<ScheduleResponse> {
  const res = await api.get('/schedule', {
    params: {
      date,
      ...(team ? { team } : {}),
      ...(opts?.refresh ? { refresh: true } : {}),
    },
  })
  return res.data
}

export async function getTeamProfile(teamAbbr: string): Promise<TeamProfileResponse> {
  const res = await api.get(`/teams/${encodeURIComponent(teamAbbr)}/profile`)
  return res.data
}

export async function searchPlayers(q: string, limit = 25): Promise<{ results: PlayerSearchHit[] }> {
  const res = await api.get('/players/search', { params: { q, limit } })
  return res.data
}

export async function getPlayerGamelog(
  playerId: number,
  opts?: { season?: string; last_n?: number },
): Promise<PlayerGameLogResponse> {
  const res = await api.get(`/players/${playerId}/gamelog`, {
    params: { ...(opts?.season ? { season: opts.season } : {}), ...(opts?.last_n != null ? { last_n: opts.last_n } : {}) },
  })
  return res.data
}

/** Current NBA season string (approximate, matches backend heuristic). */
export function defaultNbaSeason(): string {
  const d = new Date()
  const y = d.getFullYear()
  const m = d.getMonth() + 1
  if (m >= 7) return `${y}-${String(y + 1).slice(-2)}`
  return `${y - 1}-${String(y).slice(-2)}`
}
