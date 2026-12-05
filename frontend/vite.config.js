import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In dev, proxy API + uploads to the FastAPI server on :8000
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/uploads': 'http://127.0.0.1:8000',
    },
  },
})
