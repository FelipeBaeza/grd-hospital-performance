import { VueQueryPlugin } from '@tanstack/vue-query'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from '@/App.vue'
import { enrutador } from '@/enrutador'
import { useSesion } from '@/stores/sesion'

const SESION = { usuario: 'ana', vence_en: '2027-01-01T00:00:00Z', csrf: 'c'.repeat(64), debe_cambiar_clave: false }
let pedidos: { metodo: string; ruta: string; csrf: string | null }[] = []
let respuestas: Record<string, [number, unknown]> = {}

beforeEach(() => {
  setActivePinia(createPinia())
  pedidos = []
  respuestas = {}
  vi.stubGlobal('fetch', async (r: Request) => {
    const ruta = new URL(r.url).pathname.replace('/api/v1', '')
    pedidos.push({ metodo: r.method, ruta, csrf: r.headers.get('X-CSRF-Token') })
    const [estado, cuerpo] = respuestas[`${r.method} ${ruta}`] ?? [401, { codigo: 'no_autenticado', mensaje: 'Inicie sesión.' }]
    return new Response(estado === 204 ? null : JSON.stringify(cuerpo), { status: estado, headers: { 'Content-Type': 'application/json' } })
  })
})
afterEach(() => vi.unstubAllGlobals())

async function abrir(ruta: string) {
  await enrutador.push(ruta)
  await enrutador.isReady()
  const app = mount(App, { global: { plugins: [enrutador, VueQueryPlugin] } })
  await flushPromises()
  await vi.waitFor(() => expect(app.find('h1').exists()).toBe(true))
  return app
}

describe('roles', () => {
  it('quien consulta no inicia sesión ni se pregunta por ella', async () => {
    const app = await abrir('/')
    expect(app.text()).toContain('no son un ranking')
    expect(pedidos).toEqual([])
  })
  it('la administración sin sesión lleva al ingreso', async () => {
    await abrir('/administracion')
    expect(enrutador.currentRoute.value.name).toBe('ingreso')
  })
  it('con clave temporal solo se puede cambiar la clave', async () => {
    respuestas['GET /sesion'] = [200, { ...SESION, debe_cambiar_clave: true }]
    const app = await abrir('/administracion')
    expect(enrutador.currentRoute.value.name).toBe('clave')
    expect(app.text()).toContain('Su clave es temporal')
  })
})

describe('administración', () => {
  it('crea una cuenta con el token CSRF y muestra la clave una vez', async () => {
    respuestas['GET /sesion'] = [200, SESION]
    respuestas['GET /administracion/administradores'] = [200, []]
    respuestas['GET /administracion/registro'] = [200, []]
    respuestas['POST /administracion/administradores'] = [201, { administrador: { id: 'x', usuario: 'beto', activo: true, creado_en: '2027-01-01T00:00:00Z', creado_por: 'ana' }, clave_temporal: 'clave-temporal-1' }]
    const app = await abrir('/administracion')
    await app.find('#n-usuario').setValue('beto')
    await app.find('form').trigger('submit')
    await vi.waitFor(() => expect(app.text()).toContain('clave-temporal-1'))
    expect(pedidos.find((p) => p.metodo === 'POST')?.csrf).toBe(SESION.csrf)
    await app.findAll('button').find((b) => b.text() === 'Ya la copié')!.trigger('click')
    expect(app.text()).not.toContain('clave-temporal-1')
  })
  it('si la sesión venció, vuelve al ingreso', async () => {
    useSesion().actual = SESION
    await enrutador.push('/')
    await abrir('/administracion')
    await vi.waitFor(() => expect(enrutador.currentRoute.value.name).toBe('ingreso'))
  })
})
