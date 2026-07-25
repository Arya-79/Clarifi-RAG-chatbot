import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Build output goes into app/static/dist so FastAPI can serve the
// compiled app directly — one deployable artifact, no separate web
// server for the frontend.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../app/static/dist',
    emptyOutDir: true,
    // Split vendor code into its own chunk so a change to application
    // code doesn't invalidate the cached React bundle for returning users.
    rollupOptions: {
      output: {
        manualChunks: {
          react: ['react', 'react-dom'],
        },
      },
    },
  },
  server: {
    port: 5173,
    // During `npm run dev` the React dev server proxies API calls to
    // FastAPI, so the browser sees a single origin and there are no
    // CORS preflights in development.
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
