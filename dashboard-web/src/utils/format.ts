export function formatRub(val: number, signed = false): string {
  const rounded = Math.round(val);
  const abs = Math.abs(rounded).toLocaleString('ru-RU');
  if (rounded < 0) return `−${abs} ₽`;
  if (signed && rounded > 0) return `+${abs} ₽`;
  return `${abs} ₽`;
}

export function formatShortRub(val: number): string {
  const abs = Math.abs(val);
  const sign = val < 0 ? '−' : val > 0 ? '+' : '';
  if (abs >= 1_000_000) return `${sign}${(abs / 1_000_000).toFixed(2)} млн ₽`;
  if (abs >= 1_000) return `${sign}${(abs / 1_000).toFixed(1)}k ₽`;
  return `${sign}${Math.round(abs)} ₽`;
}

export function formatPct(val: number, digits = 1): string {
  return `${val.toFixed(digits)}%`;
}
