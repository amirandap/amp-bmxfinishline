import { defineConfig } from 'vite';

// Dev:   npm run dev serves the UI with HMR and proxies the API to FastAPI.
// Build: npm run build emits dist/, which FastAPI mounts at /static and serves at /.
// Set VITE_API_BASE to point the UI at a backend on another host.
const backend = process.env.FINISHLINE_BACKEND || 'http://localhost:8000';

export default defineConfig(({ command }) => ({
  // In dev the app lives at "/", so the /static prefix only applies to the build.
  base: command === 'build' ? '/static/' : '/',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      '/races': { target: backend, ws: true },
      '/health': backend,
    },
  },
}));
