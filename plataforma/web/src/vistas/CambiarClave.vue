<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { ErrorApi, mensajeDe } from '@/api/cliente'
import { useSesion } from '@/stores/sesion'

const sesion = useSesion()
const enrutador = useRouter()
const actual = ref('')
const nueva = ref('')
const repetida = ref('')
const error = ref<string | null>(null)
const enviando = ref(false)

async function guardar() {
  error.value = null
  if (!actual.value) error.value = 'Escriba su clave actual.'
  else if (nueva.value.length < 12) error.value = 'La clave nueva debe tener al menos 12 caracteres.'
  else if (nueva.value !== repetida.value) error.value = 'Las dos claves nuevas no son iguales.'
  if (error.value) return
  enviando.value = true
  try {
    await sesion.cambiarClave(actual.value, nueva.value)
    await enrutador.replace({ name: 'administracion' })
  } catch (e) {
    if (e instanceof ErrorApi && e.estado === 401) {
      sesion.actual = null
      await enrutador.replace({ name: 'ingreso' })
    }
    error.value = e instanceof ErrorApi && e.campos.includes('clave_actual') ? 'La clave actual no es correcta.' : mensajeDe(e)
  } finally {
    enviando.value = false
  }
}
</script>

<template>
  <div class="mx-auto max-w-md">
    <h1 class="text-3xl">Cambiar clave</h1>
    <p v-if="sesion.actual?.debe_cambiar_clave" class="mt-2 text-suave">Su clave es temporal. Elija una propia para continuar.</p>
    <form class="panel mt-6 space-y-4 p-5" novalidate @submit.prevent="guardar">
      <div>
        <label class="etiqueta" for="c-actual">Clave actual</label>
        <input id="c-actual" v-model="actual" type="password" class="campo" autocomplete="current-password" required />
      </div>
      <div>
        <label class="etiqueta" for="c-nueva">Clave nueva</label>
        <input id="c-nueva" v-model="nueva" type="password" class="campo" autocomplete="new-password" aria-describedby="c-ayuda" required />
        <p id="c-ayuda" class="m-0 mt-1 text-base text-suave">12 caracteres o más.</p>
      </div>
      <div>
        <label class="etiqueta" for="c-repetida">Repita la clave nueva</label>
        <input id="c-repetida" v-model="repetida" type="password" class="campo" autocomplete="new-password" required />
      </div>
      <p v-if="error" class="m-0 text-error" role="alert">{{ error }}</p>
      <button type="submit" class="boton w-full" :disabled="enviando">{{ enviando ? 'Guardando…' : 'Guardar clave' }}</button>
    </form>
  </div>
</template>
