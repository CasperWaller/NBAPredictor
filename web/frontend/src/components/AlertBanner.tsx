import { motion } from 'framer-motion'

type Variant = 'error' | 'warning'

const styles: Record<Variant, string> = {
  error:
    'bg-[var(--color-danger-soft)] border-[var(--color-danger-border)] text-[var(--color-danger-fg)]',
  warning:
    'bg-amber-500/10 border-amber-500/25 text-amber-300',
}

interface AlertBannerProps {
  variant?: Variant
  children: React.ReactNode
  onDismiss?: () => void
}

export default function AlertBanner({
  variant = 'error',
  children,
  onDismiss,
}: AlertBannerProps) {
  return (
    <motion.div
      role="alert"
      initial={{ opacity: 0, y: -6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.2 }}
      className={`flex items-start gap-3 px-4 py-3 rounded-xl border text-sm leading-relaxed ${styles[variant]}`}
    >
      <svg
        className="w-5 h-5 shrink-0 mt-0.5 opacity-90"
        fill="none"
        viewBox="0 0 24 24"
        stroke="currentColor"
        aria-hidden
      >
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth={2}
          d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
        />
      </svg>
      <div className="flex-1 min-w-0">{children}</div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="focus-visible:ring-2 focus-visible:ring-[var(--color-ring)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--color-bg)] rounded-lg p-1 text-current opacity-70 hover:opacity-100 transition-opacity"
          aria-label="Dismiss alert"
        >
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      )}
    </motion.div>
  )
}
