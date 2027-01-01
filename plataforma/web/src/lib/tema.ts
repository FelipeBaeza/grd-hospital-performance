import { ref } from 'vue'

export type Tema = 'claro' | 'oscuro'

/** Tema activo. Los gráficos lo leen para volver a tomar los colores cuando cambia. */
export const tema = ref<Tema>('claro')

export function aplicarTema(nuevo: Tema) {
  tema.value = nuevo
  document.documentElement.dataset.tema = nuevo
  try {
    localStorage.setItem('tema', nuevo)
  } catch {
    /* el almacenamiento puede no estar disponible */
  }
}

export function temaInicial(): Tema {
  let guardado: string | null = null
  try {
    guardado = localStorage.getItem('tema')
  } catch {
    /* sin almacenamiento */
  }
  if (guardado === 'oscuro' || guardado === 'claro') return guardado
  return typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches ? 'oscuro' : 'claro'
}
