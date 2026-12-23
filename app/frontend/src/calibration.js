// Calibrate step: loads the frame, talks to the API, tracks unsaved changes.

import { raceApi, isStale } from './api.js';
import { $, toast } from './dom.js';
import { CalibrationEditor } from './editor.js';
import { formatTime, parseTime } from './format.js';
import {
  defaultShapes, emptyShapes, fullFrame, isOutside, missingShapes, placeholderSize,
  sameShapes, shapesFromApi, shapesFromJson, shapesToApi,
} from './geometry.js';
import { recall, remember } from './memory.js';
import { goTo } from './steps.js';
import { emit, isActive, on, store } from './store.js';

const HINTS = {
  none: 'Drag the round handles to adjust, or pick a tool to draw again.',
  line: 'Drag from one end of the finish line to the other, or tap both ends.',
  lineSecond: 'Now tap the other end of the finish line.',
  roi: 'Tap each corner of the track. Tap the first corner again to close it.',
  zone: 'Tap around the area where number plates are readable. Tap the first corner to close.',
};

let editor;
let saved = emptyShapes();
let frameTime = 0;
let frameRequest = 0;
/** Set after a first upload: suggest a line as soon as the new frame is in. */
let suggestWhenReady = false;

export const isCalibrated = () => {
  if (!store.race) return false;
  return !placeholderSize(shapesFromApi(store.calibration)) && Boolean(store.calibration?.finish_line)
    || Boolean(recall(store.race.id).calibrated);
};

export function setupCalibration() {
  editor = new CalibrationEditor($('#calib-canvas'), { onChange: changed, onTool: renderTool });

  $('#calib-tools').addEventListener('click', (e) => {
    const tool = e.target.closest('[data-tool]')?.dataset.tool;
    if (tool) {
      editor.setTool(editor.tool === tool ? null : tool);
      editor.canvas.focus({ preventScroll: true });
      // Both ends of the line have to be on screen to draw it in one go.
      if (editor.canvas.getBoundingClientRect().bottom > window.innerHeight) $('#calib-head').scrollIntoView();
    }
  });
  $('#calib-finish').addEventListener('click', () => editor.finishPolygon());
  $('#calib-undo').addEventListener('click', () => editor.undo());
  $('#calib-full').addEventListener('click', () =>
    editor.apply({ ...editor.shapes, roi: fullFrame(editor.source) }));
  $('#calib-no-zone').addEventListener('click', () => editor.apply({ ...editor.shapes, zone: [] }));
  $('#calib-reset').addEventListener('click', () => editor.apply(defaultShapes(editor.source)));
  $('#calib-detect').addEventListener('click', () => autoDetect({ asked: true }));
  $('#calib-save').addEventListener('click', saveCalibration);
  $('#calib-continue').addEventListener('click', () => goTo('process', { focus: true }));
  $('#calib-revert').addEventListener('click', () => editor.apply(saved));
  $('#calib-json-apply').addEventListener('click', applyJson);

  $('#frame-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const ms = parseTime($('#frame-time').value);
    if (ms === null) toast('Enter a time such as 0:12.500', 'error');
    else loadFrame(ms);
  });
  $('#frame-form').addEventListener('click', (e) => {
    const step = Number(e.target.closest('[data-step]')?.dataset.step);
    if (step) loadFrame(Math.max(0, frameTime + step));
  });
  $('#still-input').addEventListener('change', useStill);

  document.addEventListener('keydown', (e) => {
    if (store.step !== 'calibrate' || e.target.closest('input, textarea, select, dialog')) return;
    if (e.key === 'Escape' && editor.cancel()) e.preventDefault();
    else if (e.key === 'Enter' && e.target === editor.canvas && editor.finishPolygon()) e.preventDefault();
    else if (e.key.toLowerCase() === 'z' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      editor.undo();
    }
  });
  window.addEventListener('beforeunload', (e) => {
    if (store.calibrationDirty) e.preventDefault();
  });

  on('select', () => {
    if (!store.session) return;
    resetView();
    loadCalibration();
  });
  on('step', () => editor.draw());
}

function resetView() {
  suggestWhenReady = false;
  frameTime = 0;
  $('#calib-detect').disabled = false;
  $('#frame-time').value = formatTime(0);
  // The race list already carries the calibration; the request below refreshes it.
  store.calibration = store.race;
  saved = shapesFromApi(store.race);
  editor.setFrame(null, placeholderSize(saved) ?? { width: 1280, height: 720 });
  editor.load(saved);
  changed();
}

async function loadCalibration() {
  try {
    setCalibration(await raceApi('GET', '/calibration'));
    await loadFrame(0);
  } catch (error) {
    if (!isStale(error)) toast(`Couldn’t load the calibration. ${error.message}`, 'error');
  }
}

function setCalibration(calibration) {
  store.calibration = calibration;
  saved = shapesFromApi(calibration);
  editor.load(saved);
  changed();
  emit('calibration');
}

// ── Frame ───────────────────────────────────────────────────────────

/** Called after an upload: show the new video, and suggest a line if there's none yet. */
export async function videoChanged() {
  suggestWhenReady = !isCalibrated();
  await loadFrame(0);
}

export async function loadFrame(ms) {
  const request = ++frameRequest;
  if (store.stream) {
    const { width, height } = store.stream;
    showFrame(null, { width, height });
    setNotice('A live stream has no frame to show yet. Load a still picture taken by the same camera, under “Exact coordinates and still pictures”.');
    return;
  }
  if (!store.race?.video_path) {
    editor.setFrame(null, editor.source);
    setNotice('No video yet. Upload one in the Video step and its picture appears here.');
    return;
  }
  setNotice('Loading the frame…');
  let bitmap;
  try {
    const res = await raceApi('GET', `/frame?t_ms=${Math.round(ms)}&path=${encodeURIComponent(store.race.video_path)}`, undefined, { raw: true });
    const blob = await res.blob();
    bitmap = await createImageBitmap(blob);
    // Coordinates must match the video even if a picture was ever sent scaled down.
    const size = {
      width: Number(res.headers.get('X-Frame-Width')) || bitmap.width,
      height: Number(res.headers.get('X-Frame-Height')) || bitmap.height,
    };
    if (request !== frameRequest) return;
    frameTime = ms;
    showFrame(bitmap, size);
  } catch (error) {
    if (isStale(error) || request !== frameRequest) return;
    setNotice(editor.image ? '' : `Couldn’t load a frame. ${error.message}`);
    if (editor.image) toast(`No frame at ${formatTime(ms)}. ${error.message}`, 'error');
    return;
  }
  if (suggestWhenReady) {
    suggestWhenReady = false;
    autoDetect({ asked: false });
  }
}

function showFrame(bitmap, size) {
  editor.setFrame(bitmap, size);
  setNotice('');
  $('#frame-time').value = formatTime(frameTime);
  // The placeholder calibration was made before the video size was known: fit it.
  const placeholder = placeholderSize(editor.shapes);
  if (placeholder && !isCalibrated() && (placeholder.width !== size.width || placeholder.height !== size.height)) {
    editor.load(defaultShapes(size));
    changed();
  }
  renderWarnings();
}

/** Streams have no file to take a frame from, so let the user bring a picture. */
async function useStill(e) {
  const [file] = e.target.files;
  e.target.value = '';
  if (!file) return;
  const { session } = store;
  try {
    const bitmap = await createImageBitmap(file);
    if (session !== store.session) return;
    frameRequest++;
    // The picture only stands in for the video: coordinates keep the video's own size.
    const size = store.stream ?? (editor.image ? editor.source : bitmap);
    if (Math.abs(bitmap.width / bitmap.height - size.width / size.height) > 0.02) {
      toast(`That picture is ${bitmap.width} × ${bitmap.height}, but the video is ${size.width} × ${size.height}. Use one with the same shape.`, 'error');
      return;
    }
    showFrame(bitmap, { width: size.width, height: size.height });
  } catch {
    toast('That file isn’t a picture this browser can open.', 'error');
  }
}

function setNotice(text) {
  $('#calib-notice').textContent = text;
  $('#calib-notice').hidden = !text;
}

// ── Editing ─────────────────────────────────────────────────────────

function changed() {
  const dirty = Boolean(store.calibration) && !sameShapes(editor.shapes, saved);
  if (dirty !== store.calibrationDirty) {
    store.calibrationDirty = dirty;
    emit('calibration');
  }
  $('#calib-unsaved').hidden = !dirty;
  $('#calib-revert').hidden = !dirty;
  const settled = !dirty && isCalibrated();
  $('#calib-save').hidden = settled;
  $('#calib-continue').hidden = !settled;
  $('#calib-undo').disabled = !editor.canUndo;
  $('#calib-no-zone').hidden = !editor.shapes.zone.length;
  if (document.activeElement !== $('#calib-json')) {
    const rows = Object.entries(shapesToApi(editor.shapes)).map(([k, v]) => `  "${k}": ${JSON.stringify(v)}`);
    $('#calib-json').value = `{\n${rows.join(',\n')}\n}`;
  }
  renderWarnings();
}

function renderWarnings() {
  const warning = $('#calib-warning');
  const outside = (editor.image || store.stream) && isOutside(editor.shapes, editor.source);
  warning.hidden = !outside;
  if (outside) {
    warning.textContent = `Part of this calibration lies outside the ${editor.source.width} × ${editor.source.height} frame. `
      + 'It was probably made for another video size. Draw it again before processing.';
  }
  $('#frame-size').textContent = editor.image || store.stream ? `${editor.source.width} × ${editor.source.height} px` : '';
}

function renderTool(tool, draftLength) {
  for (const button of document.querySelectorAll('#calib-tools [data-tool]')) {
    button.setAttribute('aria-pressed', String(button.dataset.tool === tool));
  }
  $('#calib-finish').hidden = !(tool && tool !== 'line' && draftLength >= 3);
  $('#calib-undo').disabled = !editor?.canUndo;
  $('#calib-hint').textContent = HINTS[tool === 'line' && draftLength ? 'lineSecond' : tool ?? 'none'];
}

function applyJson() {
  try {
    editor.apply(shapesFromJson($('#calib-json').value));
    toast('Coordinates applied. Save to keep them.');
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function autoDetect({ asked }) {
  const button = $('#calib-detect');
  button.disabled = true;
  try {
    const found = await raceApi('POST', '/calibration/auto-detect', {
      t_ms: Math.round(frameTime),
      video_path: store.race.video_path,
      orientation: $('#calib-orientation').value,
      save: false,
    });
    const { line } = shapesFromApi(found);
    if (!line) throw new Error('No line found.');
    editor.apply({ ...editor.shapes, line });
    toast('Suggested a finish line. Check it, then save.');
  } catch (error) {
    if (isStale(error)) return;
    if (asked) toast(`Couldn’t find a finish line. Draw it by hand. (${error.message})`, 'error');
  } finally {
    button.disabled = false;
  }
}

export async function saveCalibration() {
  const missing = missingShapes(editor.shapes);
  if (missing) {
    toast(missing, 'error');
    return false;
  }
  const button = $('#calib-save');
  button.disabled = true;
  const { id } = store.race;
  try {
    const result = await raceApi('POST', '/calibration', shapesToApi(editor.shapes));
    remember(id, { calibrated: true });
    store.calibration = result;
    saved = shapesFromApi(result);
    changed();
    emit('calibration');
    toast(isActive(store.status.state) ? 'Saved. It applies from the next run.' : 'Calibration saved', 'success');
    return true;
  } catch (error) {
    if (!isStale(error)) toast(`Not saved. ${error.message}`, 'error');
    return false;
  } finally {
    button.disabled = false;
  }
}
