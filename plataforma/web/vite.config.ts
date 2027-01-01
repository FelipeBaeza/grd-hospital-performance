import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vitest/config'

// En desarrollo, /api se reenvía al backend local. En producción lo hace el proxy (Caddy).
export default defineConfig({
  plugins: [vue(), tailwindcss()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { port: 5173, proxy: { '/api': process.env.VITE_API ?? 'http://127.0.0.1:8000' } },
  preview: { port: 4173, proxy: { '/api': process.env.VITE_API ?? 'http://127.0.0.1:8000' } },
  build: { target: 'es2022', sourcemap: false, chunkSizeWarningLimit: 700 },
  test: { environment: 'happy-dom', include: ['tests/unit/**/*.spec.ts'], globals: false },
})
