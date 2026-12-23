// Small per-race facts the backend has no field for, kept in this browser.

const key = (raceId) => `finishline.race.${raceId}`;

export function recall(raceId) {
  try {
    return JSON.parse(localStorage.getItem(key(raceId))) ?? {};
  } catch {
    return {};
  }
}

export function remember(raceId, facts) {
  try {
    localStorage.setItem(key(raceId), JSON.stringify({ ...recall(raceId), ...facts }));
  } catch {
    /* private mode or full storage: the app works without it */
  }
}

export function forget(raceId) {
  try {
    localStorage.removeItem(key(raceId));
  } catch {
    /* as above */
  }
}
