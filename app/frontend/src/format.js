// Pure formatting and parsing helpers.

const pad = (n, width = 2) => String(n).padStart(width, '0');

/** Milliseconds -> "m:ss.mmm" (or "h:mm:ss.mmm" from one hour up). */
export function formatTime(ms) {
  if (typeof ms !== 'number' || !Number.isFinite(ms)) return '–';
  const total = Math.round(Math.abs(ms));
  const h = Math.floor(total / 3_600_000);
  const m = Math.floor(total / 60_000) % 60;
  const s = Math.floor(total / 1000) % 60;
  const clock = h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
  return `${ms < 0 ? '−' : ''}${clock}.${pad(total % 1000, 3)}`;
}

/** Gap to the winner: "+0.312", "+1:02.500", or "Winner" for the first row. */
export function formatGap(ms, winnerMs) {
  if (![ms, winnerMs].every(Number.isFinite)) return '–';
  const gap = Math.round(ms) - Math.round(winnerMs);
  const abs = Math.abs(gap);
  const body = abs >= 60_000 ? formatTime(abs) : (abs / 1000).toFixed(3);
  return `${gap < 0 ? '−' : '+'}${body}`;
}

/** "1:02.345", "62.345" or "1:01:02.345" -> milliseconds; null when it isn't a time. */
export function parseTime(text) {
  const clean = String(text ?? '').trim().replace(',', '.');
  const match = /^(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d*)?)$/.exec(clean);
  if (!match) return null;
  const [, h, m, s] = match;
  const seconds = Number(s);
  // Once a bigger unit is given, 60 and up is a typo rather than a time.
  if ((m !== undefined && seconds >= 60) || (h !== undefined && Number(m) >= 60)) return null;
  return Math.round((Number(h || 0) * 3600 + Number(m || 0) * 60 + seconds) * 1000);
}

export function formatPercent(fraction) {
  return Number.isFinite(fraction) ? `${Math.round(fraction * 100)}%` : '–';
}

export function formatBytes(bytes) {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function formatDuration(seconds) {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  return `${Math.round(seconds / 60)} min`;
}

/** The API sends naive UTC timestamps, so the missing "Z" has to be put back. */
export function parseApiDate(value) {
  if (!value) return null;
  const date = new Date(/(?:Z|[+-]\d\d:?\d\d)$/.test(value) ? value : `${value}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function formatDate(value, options = { dateStyle: 'medium' }) {
  const date = parseApiDate(value);
  return date ? new Intl.DateTimeFormat(undefined, options).format(date) : '';
}

export const baseName = (path) => String(path ?? '').split(/[\\/]/).pop();

export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export const STATUS_LABELS = {
  AUTO_OK: 'Read OK',
  MANUAL_OK: 'Confirmed',
  NEEDS_REVIEW: 'Needs review',
};
