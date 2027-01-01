import createClient from 'openapi-fetch'
import type { components, paths } from './esquema'

export type Esquemas = components['schemas']

/** Error de la API con el mensaje que envía el servidor (nunca repite lo que se ingresó). */
export class ErrorApi extends Error {
  constructor(
    public estado: number,
    mensaje: string,
    public codigo = 'error',
    public campos: string[] = [],
  ) {
    super(mensaje)
  }
}

// fetch se busca en cada llamada, para poder reemplazarlo en las pruebas.
export const api = createClient<paths>({ baseUrl: '/api/v1', credentials: 'same-origin', fetch: (r) => globalThis.fetch(r) })

interface Respuesta<T> {
  data?: T
  error?: unknown
  response: Response
}

/** Devuelve los datos o lanza un ErrorApi legible. */
export async function resolver<T>(promesa: Promise<Respuesta<T>>): Promise<T> {
  let r: Respuesta<T>
  try {
    r = await promesa
  } catch {
    throw new ErrorApi(0, 'No hay conexión con el servidor. Revise su red y vuelva a intentar.')
  }
  if (r.response.ok) return r.data as T
  const cuerpo = (typeof r.error === 'object' && r.error !== null ? r.error : {}) as Partial<Esquemas['Error']>
  throw new ErrorApi(r.response.status, cuerpo.mensaje ?? 'El servidor no pudo responder. Vuelva a intentar.', cuerpo.codigo, cuerpo.campos)
}

export const mensajeDe = (e: unknown): string => (e instanceof ErrorApi ? e.message : 'Ocurrió un error. Vuelva a intentar.')
