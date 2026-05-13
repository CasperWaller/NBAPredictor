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
}

export interface TodaysGamesResponse {
  games: TodayGame[]
  tomorrow_games: TodayGame[]
  injuries: InjuryReport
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

// ── API calls ──────────────────────────────────────────────────────────────────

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

export async function getTodaysGames(): Promise<TodaysGamesResponse> {
  const res = await api.get('/today')
  return res.data
}
