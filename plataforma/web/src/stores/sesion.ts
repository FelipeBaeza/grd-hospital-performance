import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { api, ErrorApi, type Esquemas, resolver } from '@/api/cliente'

/** Sesión de administrador. Quien solo consulta nunca la necesita. */
export const useSesion = defineStore('sesion', () => {
  const actual = ref<Esquemas['Sesion'] | null>(null)
  const usuario = computed(() => actual.value?.usuario ?? null)

  /** Cabecera que exige toda acción que cambia algo. */
  const csrf = () => ({ header: { 'X-CSRF-Token': actual.value?.csrf ?? '' } })

  async function cargar() {
    try {
      actual.value = await resolver(api.GET('/sesion'))
    } catch (e) {
      if (!(e instanceof ErrorApi && e.estado === 401)) throw e
      actual.value = null
    }
  }

  async function iniciar(nombre: string, clave: string) {
    actual.value = await resolver(api.POST('/sesion', { body: { usuario: nombre, clave } }))
  }

  async function cambiarClave(clave_actual: string, clave_nueva: string) {
    await resolver(api.PUT('/cuenta/clave', { params: csrf(), body: { clave_actual, clave_nueva } }))
    if (actual.value) actual.value = { ...actual.value, debe_cambiar_clave: false }
  }

  async function cerrar() {
    try {
      await resolver(api.DELETE('/sesion', { params: csrf() }))
    } catch (e) {
      if (!(e instanceof ErrorApi && e.estado === 401)) throw e // ya estaba cerrada
    }
    actual.value = null
  }

  return { actual, usuario, csrf, cargar, iniciar, cambiarClave, cerrar }
})
