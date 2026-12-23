// The one shared, mutable piece of state, plus a tiny publish/subscribe.
//
// Topics: races, race, arrivals, status, calibration, connection, select, step

const listeners = new Map();

export const store = {
  races: null,
  /** {id, abort}; replaced on every race change, so identity tells stale work apart. */
  session: null,
  race: null,
  arrivals: [],
  arrivalsLoaded: false,
  status: { state: 'idle' },
  /** Saved calibration, as the API returned it, and whether the editor differs from it. */
  calibration: null,
  calibrationDirty: false,
  selectedId: null,
  step: null,
  /** Live stream settings typed for this session (streams aren't stored on the race). */
  stream: null,
};

export function on(topics, fn) {
  for (const topic of topics.split(' ')) {
    if (!listeners.has(topic)) listeners.set(topic, new Set());
    listeners.get(topic).add(fn);
  }
}

export function emit(topic) {
  for (const fn of listeners.get(topic) ?? []) fn();
}

export const isActive = (state) => state === 'running' || state === 'stopping';
