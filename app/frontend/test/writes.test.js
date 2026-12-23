import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';
import { StaleError } from '../src/api.js';
import { store } from '../src/store.js';
import { enqueue, pendingWrites, writeCount, writesSettled } from '../src/writes.js';

const sent = [];
let release = [];
const realFetch = globalThis.fetch;

beforeEach(() => {
  sent.length = 0;
  release = [];
  globalThis.fetch = (path, { method }) => {
    sent.push(`${method} ${path}`);
    return new Promise((resolve) => release.push(() => resolve(new Response('{}', { status: 200 }))));
  };
});
afterEach(() => {
  globalThis.fetch = realFetch;
  store.race = null;
});

const tick = () => new Promise((resolve) => setTimeout(resolve));

test('a queued change goes to the race it was made on, even if another race is open by then', async () => {
  store.race = { id: 'one', name: 'One' };
  const first = enqueue((call) => call('PATCH', '/arrivals/a', {}), 'x');
  const second = enqueue((call) => call('PATCH', '/arrivals/b', {}), 'x');
  store.race = { id: 'two', name: 'Two' };
  await tick();
  assert.deepEqual(sent, ['PATCH /races/one/arrivals/a']); // one at a time
  release.shift()();
  await assert.rejects(first, StaleError); // done, but not to be shown on race two
  await tick();
  assert.equal(sent[1], 'PATCH /races/one/arrivals/b');
  release.shift()();
  await assert.rejects(second, StaleError);
});

test('a failed change does not block the next one', async () => {
  store.race = { id: 'three', name: 'Three' };
  await assert.rejects(enqueue(async () => {
    throw new Error('no');
  }, 'x'), /no/);
  assert.equal(await enqueue(async () => 'ok', 'x'), 'ok');
});

test('a read can wait for the changes on their way, and see that one came in meanwhile', async () => {
  store.race = { id: 'four', name: 'Four' };
  const before = writeCount('four');
  enqueue((call) => call('POST', '/arrivals/reorder', {}), 'x');
  let settled = false;
  const waiting = writesSettled('four').then(() => (settled = true));
  await tick();
  assert.equal(settled, false);
  assert.equal(pendingWrites('four'), 1);
  release.shift()();
  await waiting;
  assert.equal(pendingWrites('four'), 0);
  assert.equal(writeCount('four'), before + 1);
});
