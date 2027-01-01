import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'

const usuario = process.env.E2E_USUARIO ?? ''
const temporal = process.env.E2E_CLAVE ?? ''
const nueva = 'clave-de-prueba-definitiva'

async function accesible(pagina: Page) {
  const r = await new AxeBuilder({ page: pagina as never }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
  expect(r.violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([])
}

test('consulta sin cuenta, en claro y oscuro @movil', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await accesible(page)
  await page.getByRole('button', { name: 'Usar colores oscuros' }).click()
  await accesible(page)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('primer ingreso, cambio de clave y creación de un administrador', async ({ page }) => {
  await page.goto('/administracion')
  await accesible(page)
  await page.getByLabel('Usuario').fill(usuario)
  await page.getByLabel('Clave').fill(temporal)
  await page.getByRole('button', { name: 'Entrar' }).click()
  await expect(page.getByRole('heading', { name: 'Cambiar clave' })).toBeVisible()
  await accesible(page)
  await page.getByLabel('Clave actual').fill(temporal)
  await page.getByLabel('Clave nueva', { exact: true }).fill(nueva)
  await page.getByLabel('Repita la clave nueva').fill(nueva)
  await page.getByRole('button', { name: 'Guardar clave' }).click()
  await expect(page.getByRole('heading', { name: 'Crear administrador' })).toBeVisible()
  await page.getByLabel('Usuario').fill('segunda.cuenta')
  await page.getByRole('button', { name: 'Crear', exact: true }).click()
  await expect(page.getByText('no se volverá a mostrar')).toBeVisible()
  await accesible(page)
  await page.screenshot({ path: 'test-results/administracion.png', fullPage: true })
  await page.getByRole('button', { name: 'Desactivar a segunda.cuenta' }).click()
  await expect(page.getByRole('button', { name: 'Activar a segunda.cuenta' })).toBeVisible()
  await expect(page.getByText('desactivó un administrador: segunda.cuenta')).toBeVisible()
  await page.reload() // la sesión sigue, sin mostrar otra vez la clave
  await expect(page.getByText('no se volverá a mostrar')).toHaveCount(0)
  await page.getByRole('button', { name: 'Cerrar sesión' }).click()
  await page.goto('/administracion')
  await expect(page.getByRole('heading', { name: 'Iniciar sesión' })).toBeVisible()
})
