import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  arrivalFromMessage, currentStep, duplicateBibs, moveItem, nextToReview, reconnectDelay, statusNews, upsertArrival,
} from '../src/results.js';

const a = (id, status = 'AUTO_OK', extra = {}) => ({ id, status, timestamp_ms: 0, ...extra });

test('a repeated arrival message updates the row instead of adding one', () => {
  const message = { type: 'arrival', id: 'x', bib: '7', position: 1, timestamp_ms: 5, status: 'AUTO_OK' };
  const once = upsertArrival([], arrivalFromMessage(message, 'r1'));
  const twice = upsertArrival(once, arrivalFromMessage({ ...message, arrival: { id: 'x', race_id: 'r1', bib: '8' } }, 'r1'));
  assert.equal(twice.length, 1);
  assert.equal(twice[0].bib, '8');
  assert.equal(once[0].race_id, 'r1');
});

test('only a run seen running makes news', () => {
  assert.equal(statusNews(null, 'finished'), null); // opened a race that finished earlier
  assert.equal(statusNews('finished', 'finished'), null); // heartbeat
  assert.equal(statusNews('running', 'finished'), 'finished');
  assert.equal(statusNews('stopping', 'idle'), 'idle');
  assert.equal(statusNews('running', 'stopping'), null);
});

test('review goes forward, then wraps round', () => {
  const list = [a('1', 'NEEDS_REVIEW'), a('2'), a('3', 'NEEDS_REVIEW'), a('4')];
  assert.equal(nextToReview(list, '1').id, '3');
  assert.equal(nextToReview(list, '3').id, '1');
  assert.equal(nextToReview(list, null).id, '1');
  assert.equal(nextToReview([a('1', 'NEEDS_REVIEW')], '1'), null);
});

test('moving and duplicates', () => {
  assert.deepEqual(moveItem(['a', 'b', 'c'], 0, 2), ['b', 'c', 'a']);
  assert.deepEqual(duplicateBibs([{ bib: '8' }, { bib: null }, { bib: '8' }, { bib: null }]), [{ bib: '8', positions: [1, 3] }]);
});

test('the current step follows the work', () => {
  const base = { race: {}, hasSource: true, calibrated: true, status: { state: 'idle' }, arrivals: [] };
  assert.equal(currentStep({ ...base, race: null }), 'create');
  assert.equal(currentStep({ ...base, hasSource: false }), 'upload');
  assert.equal(currentStep({ ...base, calibrated: false }), 'calibrate');
  assert.equal(currentStep(base), 'process');
  assert.equal(currentStep({ ...base, status: { state: 'stopping' }, arrivals: [a('1')] }), 'process');
  assert.equal(currentStep({ ...base, arrivals: [a('1', 'NEEDS_REVIEW')] }), 'review');
  assert.equal(currentStep({ ...base, arrivals: [a('1')] }), 'export');
  assert.equal(currentStep({ ...base, arrivals: [a('1', 'MANUAL_OK', { bib: '8' }), a('2', 'AUTO_OK', { bib: '8' })] }), 'review');
});

test('reconnects back off and stay bounded', () => {
  const mid = () => 0.5;
  assert.deepEqual([0, 1, 2, 10].map((n) => reconnectDelay(n, mid)), [1000, 2000, 4000, 30000]);
});
