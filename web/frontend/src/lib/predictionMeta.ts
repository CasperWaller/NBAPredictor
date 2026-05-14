import type { PredictResponse } from '../api/client'

/** Team with higher raw calibrated win probability (before threshold rule). */
export function rawFavoriteAbbr(res: PredictResponse): string {
  return res.home_win_prob >= res.away_win_prob ? res.home_team : res.away_team
}

/** True when the declared winner differs from the raw favorite (threshold flipped the pick). */
export function isThresholdOverride(res: PredictResponse): boolean {
  return res.predicted_winner !== rawFavoriteAbbr(res)
}

export function modelLabel(modelUsed?: PredictResponse['model_used']): string {
  return modelUsed === 'playoff_model' ? 'Playoff model' : 'Regular-season model'
}
