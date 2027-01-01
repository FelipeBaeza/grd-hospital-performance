import { createRouter, createWebHistory } from 'vue-router'
import { useSesion } from './stores/sesion'

declare module 'vue-router' {
  interface RouteMeta {
    titulo: string
    conSesion?: boolean
  }
}

export const enrutador = createRouter({
  history: createWebHistory(),
  scrollBehavior: (_a, _de, guardada) => guardada ?? { top: 0 },
  routes: [
    { path: '/', name: 'inicio', component: () => import('./vistas/Inicio.vue'), meta: { titulo: 'Inicio' } },
    { path: '/administracion', name: 'administracion', component: () => import('./vistas/Administracion.vue'), meta: { titulo: 'Administración', conSesion: true } },
    { path: '/administracion/clave', name: 'clave', component: () => import('./vistas/CambiarClave.vue'), meta: { titulo: 'Cambiar clave', conSesion: true } },
    { path: '/administracion/ingreso', name: 'ingreso', component: () => import('./vistas/Ingreso.vue'), meta: { titulo: 'Iniciar sesión' } },
    { path: '/:resto(.*)*', name: 'no-encontrada', component: () => import('./vistas/NoEncontrada.vue'), meta: { titulo: 'Página no encontrada' } },
  ],
})

// Solo la administración pregunta por la sesión. El permiso real lo revisa siempre el servidor.
enrutador.beforeEach(async (a) => {
  if (!a.meta.conSesion) return true
  const sesion = useSesion()
  if (!sesion.actual) {
    try {
      await sesion.cargar()
    } catch {
      return { name: 'ingreso' } // sin conexión: el ingreso mostrará el error
    }
  }
  if (!sesion.actual) return { name: 'ingreso' }
  if (sesion.actual.debe_cambiar_clave && a.name !== 'clave') return { name: 'clave' }
  return true
})

enrutador.afterEach((a) => {
  document.title = `${a.meta.titulo} · Indicadores hospitalarios`
})
