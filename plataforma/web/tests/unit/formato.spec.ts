import { describe, expect, it } from 'vitest'
import { desvio, intervalo, miles, numero, porcentaje, SIN_DATO } from '@/lib/formato'

describe('formato numérico de Chile', () => {
  it('usa coma decimal y punto de miles', () => {
    expect(numero(1.094)).toBe('1,09')
    expect(numero(0.9621, 3)).toBe('0,962')
    expect(miles(12360)).toBe('12.360')
    expect(porcentaje(0.159)).toBe('15,9 %')
  })
  it('muestra una raya cuando no hay dato', () => {
    expect(numero(null)).toBe(SIN_DATO)
    expect(numero(undefined)).toBe(SIN_DATO)
    expect(miles(null)).toBe(SIN_DATO)
    expect(intervalo(null, 1.2)).toBe(SIN_DATO)
  })
  it('escribe el intervalo en palabras', () => {
    expect(intervalo(0.991, 1.206)).toBe('0,99 a 1,21')
  })
  it.each([
    [1.09, '9 % sobre lo esperado'],
    [0.79, '21 % bajo lo esperado'],
    [1.004, 'igual a lo esperado'],
    [null, 'sin dato'],
  ])('describe el desvío de %s', (oe, texto) => {
    expect(desvio(oe)).toBe(texto)
  })
})
