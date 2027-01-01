import { defineConfig, devices } from '@playwright/test'

// Requiere la plataforma en marcha. E2E_USUARIO y E2E_CLAVE: cuenta recién creada, con su clave temporal.
export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 30_000,
  retries: 0,
  workers: 1,
  reporter: [['list']],
  use: { baseURL: process.env.E2E_URL ?? 'http://127.0.0.1:8080', locale: 'es-CL', channel: process.env.E2E_CANAL, trace: 'retain-on-failure' },
  projects: [
    { name: 'escritorio', use: { ...devices['Desktop Chrome'] }, grepInvert: /@movil/ },
    { name: 'movil', use: { ...devices['Pixel 7'] }, grep: /@movil/ },
  ],
})
