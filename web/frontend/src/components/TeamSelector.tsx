import { useState, useRef, useEffect, useId } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import type { Team } from '../api/client'
import { getNbaTeamLogoUrl } from '../lib/teamLogos'

interface TeamSelectorProps {
  teams: Team[]
  selected: string
  onChange: (abbr: string) => void
  label: string
  disabled?: boolean
}

function TeamLogo({ abbr, size = 'md' }: { abbr: string; size?: 'sm' | 'md' | 'lg' }) {
  const [failed, setFailed] = useState(false)
  const sizes = { sm: 'w-5 h-5', md: 'w-8 h-8', lg: 'w-10 h-10' }

  useEffect(() => {
    setFailed(false)
  }, [abbr])

  const src = getNbaTeamLogoUrl(abbr)

  if (!src || failed) {
    return (
      <div
        className={`${sizes[size]} rounded-full bg-white/10 flex items-center justify-center shrink-0`}
      >
        <span className="text-gray-400 font-bold" style={{ fontSize: size === 'sm' ? 8 : 10 }}>
          {abbr.slice(0, 2)}
        </span>
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={abbr}
      className={`${sizes[size]} object-contain shrink-0`}
      onError={() => setFailed(true)}
    />
  )
}

export default function TeamSelector({
  teams,
  selected,
  onChange,
  label,
  disabled = false,
}: TeamSelectorProps) {
  const baseId = useId()
  const listboxId = `${baseId}-listbox`
  const [isOpen, setIsOpen] = useState(false)
  const [search, setSearch] = useState('')
  const containerRef = useRef<HTMLDivElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)

  const selectedTeam = teams.find((t) => t.abbr === selected)
  const filtered = search
    ? teams.filter(
        (t) =>
          t.name.toLowerCase().includes(search.toLowerCase()) ||
          t.abbr.toLowerCase().includes(search.toLowerCase()),
      )
    : teams

  // Close on outside click
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false)
        setSearch('')
      }
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  // Focus search when opening
  useEffect(() => {
    if (isOpen) {
      setTimeout(() => searchRef.current?.focus(), 50)
    }
  }, [isOpen])

  const handleSelect = (abbr: string) => {
    onChange(abbr)
    setIsOpen(false)
    setSearch('')
  }

  const handleToggle = () => {
    if (!disabled) {
      setIsOpen(!isOpen)
      if (isOpen) setSearch('')
    }
  }

  return (
    <div ref={containerRef} className="relative">
      <label
        className="block text-xs font-medium text-slate-500 mb-1.5 uppercase tracking-wider"
        htmlFor={baseId}
      >
        {label}
      </label>

      {/* Trigger button */}
      <button
        id={baseId}
        type="button"
        onClick={handleToggle}
        aria-expanded={isOpen}
        aria-haspopup="listbox"
        aria-controls={listboxId}
        disabled={disabled}
        aria-label={`${label}: ${
          selectedTeam ? `${selectedTeam.name}, ${selectedTeam.abbr}` : 'choose team'
        }`}
        className={`focus-ring w-full flex items-center gap-3 px-4 py-3 rounded-[var(--radius-control)]
                   bg-white/[0.04] border transition-all text-left
                   ${isOpen ? 'border-sky-500/45 bg-white/[0.06]' : 'border-white/[0.10] hover:border-white/18'}
                   ${disabled ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'}`}
      >
        {selectedTeam ? (
          <>
            <TeamLogo abbr={selectedTeam.abbr} size="md" />
            <div className="flex-1 min-w-0">
              <span className="block text-white font-medium text-sm truncate">
                {selectedTeam.name}
              </span>
              <span className="block text-gray-500 text-xs">{selectedTeam.abbr}</span>
            </div>
          </>
        ) : (
          <span className="text-gray-500 text-sm flex-1">
            {disabled && teams.length === 0 ? 'Loading teams...' : 'Select a team...'}
          </span>
        )}

        <motion.svg
          animate={{ rotate: isOpen ? 180 : 0 }}
          transition={{ duration: 0.2 }}
          className="w-4 h-4 text-gray-500 shrink-0"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </motion.svg>
      </button>

      {/* Dropdown */}
      <AnimatePresence>
        {isOpen && (
          <motion.div
            id={listboxId}
            role="listbox"
            aria-label={`${label} options`}
            initial={{ opacity: 0, y: -8, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.97 }}
            transition={{ duration: 0.15, ease: 'easeOut' }}
            className="absolute z-[200] w-full mt-1.5 rounded-[var(--radius-control)] overflow-hidden shadow-lift"
            style={{
              background: 'rgba(10, 14, 26, 0.97)',
              backdropFilter: 'blur(20px)',
              border: '1px solid rgba(255,255,255,0.1)',
            }}
          >
            {/* Search */}
            <div className="p-2 border-b border-white/5">
              <div className="flex items-center gap-2 px-3 py-2 bg-white/5 rounded-lg">
                <svg className="w-3.5 h-3.5 text-gray-500 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
                  />
                </svg>
                <input
                  id={`${baseId}-search`}
                  ref={searchRef}
                  type="text"
                  placeholder="Search teams..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="flex-1 bg-transparent text-white text-sm outline-none focus:ring-0 placeholder-slate-600 min-w-0"
                  onClick={(e) => e.stopPropagation()}
                />
                {search && (
                  <button
                    type="button"
                    onClick={() => setSearch('')}
                    className="text-gray-600 hover:text-gray-400 transition-colors"
                  >
                    <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                    </svg>
                  </button>
                )}
              </div>
            </div>

            {/* Team list */}
            <div className="max-h-64 overflow-y-auto py-1">
              {filtered.length === 0 ? (
                <p className="px-4 py-3 text-sm text-gray-600 text-center">No teams found</p>
              ) : (
                filtered.map((team) => (
                  <button
                    key={team.abbr}
                    type="button"
                    role="option"
                    aria-selected={selected === team.abbr}
                    onClick={() => handleSelect(team.abbr)}
                    className={`focus-ring w-full flex items-center gap-3 px-4 py-2.5 text-left transition-colors
                               ${
                                 selected === team.abbr
                                   ? 'bg-sky-500/16 text-sky-200'
                                   : 'text-slate-300 hover:bg-white/[0.06] hover:text-white'
                               }`}
                  >
                    <TeamLogo abbr={team.abbr} size="sm" />
                    <span className="flex-1 text-sm truncate">{team.name}</span>
                    <span className="text-xs text-gray-600 shrink-0">{team.abbr}</span>
                    {selected === team.abbr && (
                      <svg className="w-3.5 h-3.5 text-sky-400 shrink-0" fill="currentColor" viewBox="0 0 20 20">
                        <path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd" />
                      </svg>
                    )}
                  </button>
                ))
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
