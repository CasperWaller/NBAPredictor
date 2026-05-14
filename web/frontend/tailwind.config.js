/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      opacity: {
        3: '0.03',
        7: '0.07',
        8: '0.08',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      colors: {
        navy: {
          DEFAULT: '#070b14',
          950: '#070b14',
          900: '#0a0e1a',
          800: '#0d1221',
          700: '#111827',
        },
        surface: {
          DEFAULT: 'rgba(255,255,255,0.04)',
          strong: 'rgba(255,255,255,0.06)',
        },
      },
      boxShadow: {
        card: '0 1px 0 rgba(255,255,255,0.04) inset, 0 18px 48px -20px rgba(0,0,0,0.7)',
        lift: '0 24px 60px -28px rgba(0,0,0,0.55)',
      },
      spacing: {
        18: '4.5rem',
      },
      animation: {
        'spin-slow': 'spin 3s linear infinite',
        'pulse-slow': 'pulse 3s ease-in-out infinite',
        float: 'float 8s ease-in-out infinite',
        'float-delayed': 'float 8s ease-in-out infinite -3s',
        'float-slow': 'float 12s ease-in-out infinite -6s',
        shimmer: 'shimmer 1.4s ease-in-out infinite',
      },
      keyframes: {
        float: {
          '0%, 100%': { transform: 'translate(0px, 0px)' },
          '25%': { transform: 'translate(28px, -18px)' },
          '50%': { transform: 'translate(-18px, 26px)' },
          '75%': { transform: 'translate(18px, 18px)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '200% 0' },
          '100%': { backgroundPosition: '-200% 0' },
        },
      },
    },
  },
  plugins: [],
}
