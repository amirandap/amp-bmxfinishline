import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatGap, formatTime, parseTime } from '../src/format.js';

test('times read as m:ss.mmm', () => {
  assert.equal(formatTime(0), '0:00.000');
  assert.equal(formatTime(62_345.4), '1:02.345');
  assert.equal(formatTime(59_999.7), '1:00.000'); // rounds up through every unit
  assert.equal(formatTime(3_723_004), '1:02:03.004');
  assert.equal(formatTime(null), '–');
});

test('gaps are relative to the winner, and may be negative after a manual reorder', () => {
  assert.equal(formatGap(1845, 1633), '+0.212');
  assert.equal(formatGap(1500, 1633), '−0.133');
  assert.equal(formatGap(63_633, 1633), '+1:02.000');
});

test('typed times are understood, typos are refused', () => {
  assert.equal(parseTime('1:02.345'), 62_345);
  assert.equal(parseTime('62,5'), 62_500);
  assert.equal(parseTime('1:00:00'), 3_600_000);
  for (const bad of ['', 'abc', '1:75', '-3', '1:2:3:4']) assert.equal(parseTime(bad), null, bad);
  assert.equal(parseTime(formatTime(98_765)), 98_765);
});
