// Formato numérico de Chile: coma decimal y punto de miles.
const entero = new Intl.NumberFormat('es-CL', { maximumFractionDigits: 0 })
const fecha = new Intl.DateTimeFormat('es-CL', { dateStyle: 'medium', timeStyle: 'short' })

export const SIN_DATO = '—'

export function numero(valor: number | null | undefined, decimales = 2): string {
  if (valor === null || valor === undefined || Number.isNaN(valor)) return SIN_DATO
  return new Intl.NumberFormat('es-CL', { minimumFractionDigits: decimales, maximumFractionDigits: decimales }).format(valor)
}

export function miles(valor: number | null | undefined): string {
  return valor === null || valor === undefined ? SIN_DATO : entero.format(valor)
}

export function porcentaje(proporcion: number | null | undefined, decimales = 1): string {
  if (proporcion === null || proporcion === undefined) return SIN_DATO
  return `${numero(proporcion * 100, decimales)} %`
}

export function intervalo(inferior: number | null | undefined, superior: number | null | undefined, decimales = 2): string {
  if (inferior === null || inferior === undefined || superior === null || superior === undefined) return SIN_DATO
  return `${numero(inferior, decimales)} a ${numero(superior, decimales)}`
}

export function fechaHora(iso: string): string {
  return fecha.format(new Date(iso))
}

/** Diferencia respecto de lo esperado, en palabras: «9 % sobre lo esperado». */
export function desvio(oe: number | null | undefined): string {
  if (oe === null || oe === undefined) return 'sin dato'
  const pct = Math.round(Math.abs(oe - 1) * 100)
  if (pct === 0) return 'igual a lo esperado'
  return `${pct} % ${oe > 1 ? 'sobre' : 'bajo'} lo esperado`
}
