<script setup lang="ts">
import { useQuery, useQueryClient } from '@tanstack/vue-query'
import { ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { api, ErrorApi, type Esquemas, mensajeDe, resolver } from '@/api/cliente'
import Encabezado from '@/componentes/Encabezado.vue'
import EstadoConsulta from '@/componentes/EstadoConsulta.vue'
import { fechaHora } from '@/lib/formato'
import { useSesion } from '@/stores/sesion'

const sesion = useSesion()
const enrutador = useRouter()
const cache = useQueryClient()
const administradores = useQuery({ queryKey: ['administradores'], queryFn: () => resolver(api.GET('/administracion/administradores')), retry: false })
const registro = useQuery({ queryKey: ['registro'], queryFn: () => resolver(api.GET('/administracion/registro', { params: { query: { limite: 50 } } })), retry: false })

const usuario = ref('')
const creado = ref<Esquemas['AdministradorCreado'] | null>(null) // la clave temporal solo vive aquí
const error = ref<string | null>(null)
const ocupado = ref(false)

const salirSiVencio = async (e: unknown) => {
  if (!(e instanceof ErrorApi && e.estado === 401)) return
  sesion.actual = null
  cache.clear()
  await enrutador.replace({ name: 'ingreso' })
}
watch([administradores.error, registro.error], ([a, b]) => void salirSiVencio(a ?? b))

async function hacer(accion: () => Promise<unknown>) {
  error.value = null
  ocupado.value = true
  try {
    await accion()
    await cache.invalidateQueries()
  } catch (e) {
    error.value = mensajeDe(e)
    await salirSiVencio(e)
  } finally {
    ocupado.value = false
  }
}

async function crear() {
  creado.value = null
  if (usuario.value.trim().length < 3) {
    error.value = 'El usuario debe tener al menos 3 caracteres.'
    return
  }
  await hacer(async () => {
    creado.value = await resolver(api.POST('/administracion/administradores', { params: sesion.csrf(), body: { usuario: usuario.value.trim() } }))
    usuario.value = ''
  })
}

const cambiarEstado = (a: Esquemas['Administrador']) =>
  hacer(() => resolver(api.PATCH('/administracion/administradores/{id}', { params: { path: { id: a.id }, ...sesion.csrf() }, body: { activo: !a.activo } })))

const salir = () =>
  hacer(async () => {
    await sesion.cerrar()
    cache.clear()
    await enrutador.replace({ name: 'inicio' })
  })
</script>

<template>
  <Encabezado titulo="Administración" :bajada="`Sesión de ${sesion.usuario ?? ''}`">
    <div class="flex flex-wrap gap-x-5">
      <RouterLink class="py-2 font-bold" :to="{ name: 'clave' }">Cambiar clave</RouterLink>
      <button type="button" class="enlace-boton" :disabled="ocupado" @click="salir">Cerrar sesión</button>
    </div>
  </Encabezado>
  <p v-if="error" class="panel mb-5 p-3 text-error" role="alert">{{ error }}</p>

  <div class="grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem] lg:items-start">
    <section aria-labelledby="a-cuentas">
      <h2 id="a-cuentas" class="text-2xl">Administradores</h2>
      <EstadoConsulta class="mt-3" :cargando="administradores.isPending.value" :error="administradores.error.value" :reintentar="() => administradores.refetch()" que="los administradores">
        <div class="panel mt-3 overflow-x-auto">
          <table>
            <thead>
              <tr><th scope="col">Usuario</th><th scope="col">Estado</th><th scope="col">Creado</th><th scope="col"><span class="solo-lector">Acción</span></th></tr>
            </thead>
            <tbody>
              <tr v-for="a in administradores.data.value ?? []" :key="a.id">
                <th scope="row" class="!text-base !text-tinta">{{ a.usuario }}</th>
                <td>{{ a.activo ? 'Activo' : 'Desactivado' }}</td>
                <td class="text-suave">{{ fechaHora(a.creado_en) }}<br />por {{ a.creado_por ?? 'la consola' }}</td>
                <td class="text-right">
                  <span v-if="a.usuario === sesion.usuario" class="text-suave">Su cuenta</span>
                  <button v-else type="button" class="enlace-boton" :disabled="ocupado" @click="cambiarEstado(a)">{{ a.activo ? 'Desactivar' : 'Activar' }}<span class="solo-lector"> a {{ a.usuario }}</span></button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </EstadoConsulta>
    </section>

    <section aria-labelledby="a-crear">
      <h2 id="a-crear" class="text-2xl">Crear administrador</h2>
      <form class="panel mt-3 space-y-4 p-4" novalidate @submit.prevent="crear">
        <div>
          <label class="etiqueta" for="n-usuario">Usuario</label>
          <input id="n-usuario" v-model="usuario" class="campo" autocomplete="off" autocapitalize="none" spellcheck="false" maxlength="60" required />
        </div>
        <button type="submit" class="boton w-full" :disabled="ocupado">Crear</button>
      </form>
      <div v-if="creado" class="panel mt-4 p-4" role="status">
        <p class="m-0">Cuenta creada: <strong>{{ creado.administrador.usuario }}</strong></p>
        <p class="mt-2">Clave temporal:</p>
        <p class="my-1 select-all break-all font-mono text-lg">{{ creado.clave_temporal }}</p>
        <p class="m-0 text-base text-suave">Cópiela ahora: no se volverá a mostrar. Deberá cambiarla en su primer ingreso.</p>
        <button type="button" class="enlace-boton" @click="creado = null">Ya la copié</button>
      </div>
    </section>
  </div>

  <section class="mt-10" aria-labelledby="a-registro">
    <h2 id="a-registro" class="text-2xl">Últimas acciones</h2>
    <EstadoConsulta class="mt-3" :cargando="registro.isPending.value" :error="registro.error.value" :reintentar="() => registro.refetch()" que="el registro">
      <div class="panel mt-3 max-h-96 overflow-auto" tabindex="0" role="region" aria-labelledby="a-registro">
        <table>
          <thead>
            <tr><th scope="col">Fecha</th><th scope="col">Quién</th><th scope="col">Qué hizo</th></tr>
          </thead>
          <tbody>
            <tr v-for="(r, i) in registro.data.value ?? []" :key="i">
              <td class="whitespace-nowrap text-suave">{{ fechaHora(r.momento) }}</td>
              <td>{{ r.usuario }}</td>
              <td>{{ r.accion }}<template v-if="r.detalle">: {{ r.detalle }}</template></td>
            </tr>
          </tbody>
        </table>
      </div>
    </EstadoConsulta>
  </section>
</template>
