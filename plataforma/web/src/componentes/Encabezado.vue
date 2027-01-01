<script setup lang="ts">
defineProps<{ titulo: string; bajada?: string }>()
</script>

<template>
  <header class="mb-6 flex flex-wrap items-end justify-between gap-4">
    <div class="max-w-3xl">
      <h1 class="text-3xl sm:text-4xl">{{ titulo }}</h1>
      <p v-if="bajada" class="mt-2 text-lg text-suave">{{ bajada }}</p>
    </div>
    <slot />
  </header>
</template>
