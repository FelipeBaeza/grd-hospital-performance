<script setup lang="ts">
// Envuelve una consulta: muestra carga, error con reintento, o el contenido.
import { computed } from 'vue'
import { ErrorApi } from '@/api/cliente'

const props = defineProps<{ cargando: boolean; error: unknown; reintentar?: () => void; que?: string }>()
const mensaje = computed(() => (props.error instanceof ErrorApi ? props.error.message : 'No se pudo cargar la información.'))
</script>

<template>
  <div>
    <div v-if="cargando" class="panel p-6 text-suave" role="status" aria-live="polite">
      <div class="flex items-center gap-3">
        <span class="inline-block h-4 w-4 animate-spin rounded-full border-2 border-linea border-t-acento" aria-hidden="true"></span>
        Cargando {{ que ?? 'datos' }}…
      </div>
    </div>
    <div v-else-if="error" class="panel border-l-4 p-5" style="border-left-color: var(--error)" role="alert">
      <p class="font-semibold">No se pudo cargar {{ que ?? 'la información' }}</p>
      <p class="mt-1 text-suave">{{ mensaje }}</p>
      <button v-if="reintentar" type="button" class="boton boton-secundario mt-3" @click="reintentar">Volver a intentar</button>
    </div>
    <slot v-else />
  </div>
</template>
