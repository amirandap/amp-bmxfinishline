import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  clientToSource, defaultShapes, isOtherSize, isOutside, missingShapes, nearestHandle, placeholderSize,
  sameAspect, scaleShapes, shapesFromApi, shapesFromJson, shapesToApi,
} from '../src/geometry.js';

const HD = { width: 1920, height: 1080 };

test('pointer positions map to source pixels, not to displayed or canvas pixels', () => {
  const rect = { left: 100, top: 50, width: 960, height: 540 };
  assert.deepEqual(clientToSource({ x: 580, y: 320 }, rect, HD), { x: 960, y: 540 });
  assert.deepEqual(clientToSource({ x: 5000, y: -10 }, rect, HD), { x: 1920, y: 0 });
});

test('only the untouched default counts as a placeholder', () => {
  assert.deepEqual(placeholderSize(defaultShapes(HD)), HD);
  const moved = defaultShapes(HD);
  moved.line[0].x += 5;
  assert.equal(placeholderSize(moved), null);
});

test('a calibration for a bigger video is reported as outside', () => {
  assert.equal(isOutside(defaultShapes(HD), { width: 1280, height: 720 }), true);
  assert.equal(isOutside(defaultShapes(HD), HD), false);
});

test('missing shapes are named', () => {
  assert.match(missingShapes({ line: null, roi: [], zone: [] }), /finish line and the track area/);
  assert.match(missingShapes({ ...defaultShapes(HD), roi: [] }), /track area/);
  assert.match(missingShapes({ ...defaultShapes(HD), line: null }), /finish line/);
  assert.equal(missingShapes(defaultShapes(HD)), null);
});

test('API and JSON round trip', () => {
  const api = { finish_line: [[1180, 400], [1240, 1070]], roi_polygon: [[0, 0], [9, 0], [9, 9]], reading_zone: null };
  assert.deepEqual(shapesToApi(shapesFromApi(api)), api);
  assert.deepEqual(shapesToApi(shapesFromJson(JSON.stringify(api))), api);
  assert.throws(() => shapesFromJson('{'), /valid JSON/);
  assert.throws(() => shapesFromJson('{"finish_line":[[1,2]]}'), /two \[x, y\] points/);
});

test('the finish line wins when handles overlap', () => {
  assert.deepEqual(nearestHandle(defaultShapes(HD), { x: 961, y: 1 }, 20), { shape: 'line', index: 0 });
  assert.equal(nearestHandle(defaultShapes(HD), { x: 500, y: 500 }, 20), null);
});

test('a calibration made for another size is recognised, larger or smaller', () => {
  const saved = { finish_line: [[640, 0], [640, 720]], roi_polygon: [[0, 0], [1280, 0], [1280, 720]], calibration_size: [1280, 720] };
  const shapes = shapesFromApi(saved);
  assert.equal(isOutside(shapes, HD), false); // which is why the size is needed
  assert.equal(isOtherSize(shapes, HD), true);
  assert.equal(isOtherSize(shapes, { width: 640, height: 360 }), true);
  assert.equal(isOtherSize(shapes, { width: 1280, height: 720 }), false);
  assert.equal(isOtherSize(shapesFromApi({ ...saved, calibration_size: null }), HD), false);
});

test('shapes scale to a frame with the same aspect ratio, and carry the new size', () => {
  const shapes = shapesFromApi({
    finish_line: [[640, 0], [640, 720]], roi_polygon: [[0, 0], [1280, 0], [1280, 720]],
    reading_zone: [[10, 20], [30, 40], [50, 60]], calibration_size: [1280, 720],
  });
  const scaled = scaleShapes(shapes, HD);
  assert.deepEqual(shapesToApi(scaled), {
    finish_line: [[960, 0], [960, 1080]], roi_polygon: [[0, 0], [1920, 0], [1920, 1080]],
    reading_zone: [[15, 30], [45, 60], [75, 90]],
  });
  assert.equal(isOtherSize(scaled, HD), false);
  assert.equal(sameAspect(HD, { width: 1280, height: 720 }), true);
  assert.equal(sameAspect(HD, { width: 1366, height: 768 }), true);
  assert.equal(sameAspect(HD, { width: 1440, height: 1080 }), false);
  assert.equal(sameAspect(HD, { width: 1080, height: 1920 }), false);
});
