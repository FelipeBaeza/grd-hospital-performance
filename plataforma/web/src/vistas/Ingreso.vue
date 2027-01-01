<script setup lang="ts">
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { ErrorApi, mensajeDe } from '@/api/cliente'
import { useSesion } from '@/stores/sesion'

const sesion = useSesion()
const enrutador = useRouter()
const usuario = ref('')
const clave = ref('')
const error = ref<string | null>(null)
const enviando = ref(false)

async function entrar() {
  error.value = null
  if (!usuario.value.trim() || !clave.value) {
    error.value = 'Escriba su usuario y su clave.'
    return
  }
  enviando.value = true
  try {
    await sesion.iniciar(usuario.value.trim(), clave.value)
    await enrutador.replace({ name: 'administracion' })
  } catch (e) {
    clave.value = ''
    // 422: la clave es más corta que el mínimo, así que tampoco es correcta.
    error.value = e instanceof ErrorApi && e.estado === 422 ? 'El usuario o la clave no son correctos.' : mensajeDe(e)
  } finally {
    enviando.value = false
  }
}
</script>

<template>
  <div class="mx-auto max-w-md">
    <h1 class="text-3xl">Iniciar sesión</h1>
    <p class="mt-2 text-suave">Solo para administradores. Para consultar los indicadores no necesita una cuenta.</p>
    <form class="panel mt-6 space-y-4 p-5" novalidate @submit.prevent="entrar">
      <div>
        <label class="etiqueta" for="usuario">Usuario</label>
        <input id="usuario" v-model="usuario" class="campo" autocomplete="username" autocapitalize="none" spellcheck="false" required />
      </div>
      <div>
        <label class="etiqueta" for="clave">Clave</label>
        <input id="clave" v-model="clave" type="password" class="campo" autocomplete="current-password" required />
      </div>
      <p v-if="error" class="m-0 text-error" role="alert">{{ error }}</p>
      <button type="submit" class="boton w-full" :disabled="enviando">{{ enviando ? 'Entrando…' : 'Entrar' }}</button>
    </form>
  </div>
</template>
