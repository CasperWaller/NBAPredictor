import { useState } from 'react'
import { motion } from 'framer-motion'
import { login, formatApiError } from '../api/client'

interface LoginProps {
  onLogin: () => void
}

export default function Login({ onLogin }: LoginProps) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    try {
      await login(username, password)
      onLogin()
    } catch (err: unknown) {
      setError(formatApiError(err, 'Login failed. Please try again.'))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-[var(--color-bg)] flex items-center justify-center overflow-hidden relative">
      {/* Background grid */}
      <div className="absolute inset-0 bg-grid-pattern opacity-100 pointer-events-none" />

      {/* Animated gradient orbs */}
      <div
        className="orb animate-float"
        style={{
          width: 700,
          height: 700,
          background: 'radial-gradient(circle at center, rgba(59,130,246,0.18), transparent 70%)',
          top: -250,
          left: -250,
        }}
      />
      <div
        className="orb animate-float-delayed"
        style={{
          width: 600,
          height: 600,
          background: 'radial-gradient(circle at center, rgba(139,92,246,0.15), transparent 70%)',
          bottom: -200,
          right: -200,
        }}
      />
      <div
        className="orb animate-float-slow"
        style={{
          width: 400,
          height: 400,
          background: 'radial-gradient(circle at center, rgba(99,102,241,0.12), transparent 70%)',
          top: '40%',
          left: '50%',
          transform: 'translate(-50%, -50%)',
        }}
      />

      {/* Login card */}
      <motion.div
        initial={{ opacity: 0, y: 32, scale: 0.97 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
        className="relative z-10 w-full max-w-md mx-4"
      >
        <div className="glass-card rounded-[var(--radius-card)] p-8 shadow-card border border-white/[0.08] glow-blue">
          {/* Logo / branding */}
          <div className="text-center mb-8">
            <motion.div
              initial={{ scale: 0.5, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ delay: 0.2, duration: 0.5, type: 'spring', stiffness: 200 }}
              className="text-6xl mb-4 select-none"
            >
              🏀
            </motion.div>
            <h1 className="text-3xl font-bold tracking-tight">
              <span className="gradient-text">NBA Predictor</span>
            </h1>
            <p className="text-gray-500 mt-2 text-sm font-medium tracking-wide uppercase">
              Powered by Machine Learning
            </p>
          </div>

          {/* Form */}
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-gray-400 mb-1.5">
                Username
              </label>
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="Enter username"
                className="input-field w-full px-4 py-3 text-sm"
                autoComplete="username"
                required
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-400 mb-1.5">
                Password
              </label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter password"
                className="input-field w-full px-4 py-3 text-sm"
                autoComplete="current-password"
                required
              />
            </div>

            {/* Error message */}
            {error && (
              <motion.div
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                className="flex items-center gap-2 px-4 py-3 bg-red-500/10 border border-red-500/25 rounded-xl text-red-400 text-sm"
              >
                <svg className="w-4 h-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
                  />
                </svg>
                {error}
              </motion.div>
            )}

            {/* Submit button */}
            <motion.button
              type="submit"
              disabled={loading}
              aria-busy={loading}
              aria-label={loading ? 'Signing in' : 'Sign in'}
              whileHover={{ scale: loading ? 1 : 1.02 }}
              whileTap={{ scale: loading ? 1 : 0.98 }}
              className="focus-ring w-full mt-2 py-3.5 bg-gradient-to-r from-sky-600 to-violet-600
                         hover:from-sky-500 hover:to-violet-500 text-white font-semibold
                         rounded-[var(--radius-control)] transition-all shadow-lg shadow-sky-900/25
                         border border-white/10
                         disabled:opacity-50 disabled:cursor-not-allowed
                         flex items-center justify-center gap-2 text-sm"
            >
              {loading ? (
                <>
                  <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Signing in...
                </>
              ) : (
                'Sign In'
              )}
            </motion.button>
          </form>

          {/* Hint */}
          <p className="text-center text-gray-600 text-xs mt-6 select-none">
            Default credentials: <span className="text-gray-500">admin</span> /{' '}
            <span className="text-gray-500">nba2026</span>
          </p>
        </div>
      </motion.div>
    </div>
  )
}
