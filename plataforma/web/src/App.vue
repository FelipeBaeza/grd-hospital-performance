<script setup lang="ts">
import { onMounted } from 'vue'
import { aplicarTema, tema, temaInicial } from './lib/tema'

// Las demás secciones se agregan al construirlas: indicadores, años anteriores, filtro, metodología y demostración.
const enlaces = [
  { nombre: 'inicio', texto: 'Inicio' },
  { nombre: 'administracion', texto: 'Administración' },
]

onMounted(() => aplicarTema(temaInicial()))
</script>

<template>
  <a href="#contenido" class="solo-lector focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:bg-superficie focus:p-2">Saltar al contenido</a>
  <header class="border-b border-linea bg-superficie">
    <div class="mx-auto flex max-w-5xl flex-wrap items-center gap-x-6 gap-y-1 px-4 py-2">
      <RouterLink :to="{ name: 'inicio' }" class="mr-auto py-2 text-lg font-bold text-tinta no-underline">Indicadores hospitalarios</RouterLink>
      <nav aria-label="Principal">
        <ul class="m-0 flex list-none flex-wrap gap-x-5 p-0">
          <li v-for="e in enlaces" :key="e.nombre">
            <RouterLink :to="{ name: e.nombre }" class="block border-b-[3px] border-transparent py-2 text-suave no-underline hover:text-tinta" exact-active-class="!border-acento !font-bold !text-tinta">{{ e.texto }}</RouterLink>
          </li>
        </ul>
      </nav>
    </div>
  </header>
  <main id="contenido" tabindex="-1" class="mx-auto max-w-5xl px-4 py-8 outline-none">
    <RouterView />
  </main>
  <footer class="mx-auto max-w-5xl px-4 pb-10 text-base text-suave">
    <div class="flex flex-wrap items-center justify-between gap-x-6 border-t border-linea pt-3">
      <p class="m-0">Trabajo de titulación, Universidad de Santiago de Chile. Datos de egresos hospitalarios entregados por FONASA.</p>
      <button type="button" class="enlace-boton" @click="aplicarTema(tema === 'oscuro' ? 'claro' : 'oscuro')">{{ tema === 'oscuro' ? 'Usar colores claros' : 'Usar colores oscuros' }}</button>
    </div>
  </footer>
</template>
