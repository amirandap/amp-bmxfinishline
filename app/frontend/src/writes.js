// Changes to a race, tied to the race they were made on.
//
// The user may open another race while a change is still on its way. The change then
// carries on against its own race; only its effect on the screen is dropped.

import { StaleError, api, racePath } from './api.js';
import { toast } from './dom.js';
import { store } from './store.js';

/** One queue per race: quick clicks reach the server in the order they were made. */
const queues = new Map();

const queueOf = (raceId) => {
  if (!queues.has(raceId)) queues.set(raceId, { tail: Promise.resolve(), pending: 0, count: 0 });
  return queues.get(raceId);
};

export const pendingWrites = (raceId) => queueOf(raceId).pending;
/** Grows with every queued change, so a read can tell whether one came in meanwhile. */
export const writeCount = (raceId) => queueOf(raceId).count;
export const anyPending = () => [...queues.values()].some((q) => q.pending > 0);

export async function writesSettled(raceId) {
  const queue = queueOf(raceId);
  while (queue.pending) await queue.tail;
}

/**
 * Run `task(call)`, where `call(method, suffix, body)` always talks to the race that is open now.
 * If another race is open by the time it ends this rejects with StaleError, and a failure
 * is reported here, starting with `failed`, because the caller's screen is gone.
 */
export async function raceWrite(task, failed) {
  const { race } = store;
  const call = (method, suffix, body) => api(method, racePath(race.id, suffix), body);
  const open = () => store.race?.id === race.id;
  let result;
  try {
    result = await task(call);
  } catch (error) {
    if (open()) throw error;
    toast(`${race.name}: ${failed} ${error.message}`, 'error');
    throw new StaleError();
  }
  if (!open()) throw new StaleError();
  return result;
}

/** raceWrite, after the changes already queued for the same race. */
export function enqueue(task, failed) {
  const queue = queueOf(store.race.id);
  queue.pending++;
  queue.count++;
  const after = queue.tail;
  const run = raceWrite((call) => after.then(() => task(call)), failed);
  const done = () => {
    queue.pending--;
  };
  queue.tail = run.then(done, done);
  return run;
}
