export function formatRub(val: number, signed = false): string {
  const rounded = Math.round(val);
  const abs = Math.abs(rounded).toLocaleString('ru-RU');
  if (rounded < 0) return `−${abs} ₽`;
  if (signed && rounded > 0) return `+${abs} ₽`;
  return `${abs} ₽`;
}

export function formatShortRub(val: number, signed = true): string {
  const abs = Math.abs(val);
  const sign = val < 0 ? '−' : signed && val > 0 ? '+' : '';
  if (abs >= 1_000_000) return `${sign}${(abs / 1_000_000).toLocaleString('ru-RU', { maximumFractionDigits: 2 })} млн ₽`;
  if (abs >= 1_000) return `${sign}${(abs / 1_000).toLocaleString('ru-RU', { maximumFractionDigits: 1 })} тыс. ₽`;
  return `${sign}${Math.round(abs)} ₽`;
}

export function formatPct(val: number, digits = 1): string {
  return `${val.toLocaleString('ru-RU', { minimumFractionDigits: digits, maximumFractionDigits: digits })}%`;
}
