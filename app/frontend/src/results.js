// Pure logic for the arrivals list: ordering, live updates, review queue, checks.

export const needsReview = (a) => a.status === 'NEEDS_REVIEW';

const rank = (a) => a.effective_position ?? a.manual_position ?? a.auto_position ?? a.position ?? Infinity;

export const sortArrivals = (list) =>
  [...list].sort((a, b) => rank(a) - rank(b) || a.timestamp_ms - b.timestamp_ms);

/** The contract nests the arrival; older servers only send the flat keys. */
export function arrivalFromMessage(message, raceId) {
  const { type, arrival, ...flat } = message;
  const data = arrival ?? flat;
  return data.id ? { race_id: raceId, ...data } : null;
}

/** Insert or update by id, so a repeated message never makes a second row. */
export function upsertArrival(list, arrival) {
  const existing = list.find((a) => a.id === arrival.id);
  if (existing) return sortArrivals(list.map((a) => (a === existing ? { ...a, ...arrival } : a)));
  return sortArrivals([...list, arrival]);
}

export function moveItem(list, from, to) {
  const next = [...list];
  next.splice(to, 0, ...next.splice(from, 1));
  return next;
}

/** The next arrival to review after `id`, wrapping round; null when none is left. */
export function nextToReview(list, id) {
  const start = list.findIndex((a) => a.id === id);
  const rotated = [...list.slice(start + 1), ...list.slice(0, Math.max(start, 0))];
  return rotated.find((a) => needsReview(a) && a.id !== id) ?? null;
}

export function duplicateBibs(list) {
  const positions = new Map();
  list.forEach((a, i) => {
    if (a.bib) positions.set(a.bib, [...(positions.get(a.bib) ?? []), i + 1]);
  });
  return [...positions].filter(([, at]) => at.length > 1).map(([bib, at]) => ({ bib, positions: at }));
}

/**
 * Which toast, if any, a new pipeline state deserves. `previous` is null for the first
 * status after opening a race: a race that finished yesterday is not news.
 */
export function statusNews(previous, next) {
  const wasActive = previous === 'running' || previous === 'stopping';
  if (!wasActive || previous === next) return null;
  return next === 'finished' || next === 'error' || next === 'idle' ? next : null;
}

export const STEPS = ['create', 'upload', 'calibrate', 'process', 'review', 'export'];

/** The first step that still needs work. */
export function currentStep({ race, hasSource, calibrated, status, arrivals }) {
  if (!race) return 'create';
  const active = status.state === 'running' || status.state === 'stopping';
  if (active) return 'process';
  if (arrivals.length) return arrivals.some(needsReview) || duplicateBibs(arrivals).length ? 'review' : 'export';
  if (!hasSource) return 'upload';
  if (!calibrated) return 'calibrate';
  // Finished without a single crossing: the line or the video needs another look here.
  return 'process';
}

export function reconnectDelay(attempt, random = Math.random) {
  const base = Math.min(30_000, 1000 * 2 ** attempt);
  return Math.round(base * (0.75 + random() * 0.5));
}
