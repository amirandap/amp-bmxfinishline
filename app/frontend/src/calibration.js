// Calibrate step: loads the frame, talks to the API, tracks unsaved changes.

import { raceApi, isStale } from './api.js';
import { $, h, toast } from './dom.js';
import { CalibrationEditor } from './editor.js';
import { formatTime, parseTime } from './format.js';
import {
  defaultShapes, emptyShapes, fullFrame, isOtherSize, isOutside, missingShapes, placeholderSize,
  sameAspect, sameShapes, scaleShapes, shapesFromApi, shapesFromJson, shapesToApi,
} from './geometry.js';
import { recall, remember } from './memory.js';
import { goTo } from './steps.js';
import { emit, isActive, on, store } from './store.js';
import { raceWrite } from './writes.js';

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
/** Size of the video or stream, once known. A still picture can have any size. */
let videoSize = null;
/** The frame being fetched, if any. */
let loading = null;

export const isCalibrated = () => {
  if (!store.race) return false;
  return !placeholderSize(shapesFromApi(store.calibration)) && Boolean(store.calibration?.finish_line)
    || Boolean(recall(store.race.id).calibrated);
};

/** What is wrong with the saved calibration for the current video, or null. */
export function calibrationSizeProblem() {
  if (!videoSize || !isOtherSize(saved, videoSize)) return null;
  return `The calibration was made on a ${dimensions(saved.size)} picture, but this video is ${dimensions(videoSize)}.`;
}

const dimensions = ({ width, height }) => `${width} × ${height}`;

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
    if (store.session) resetView();
  });
  // The video was replaced from another device.
  on('video', () => loadFrame(0));
  on('step', () => editor.draw());
}

function resetView() {
  suggestWhenReady = false;
  videoSize = null;
  frameTime = 0;
  $('#calib-detect').disabled = false;
  $('#frame-time').value = formatTime(0);
  // The race list already carries the calibration; showRace() brings the latest.
  store.calibration = store.race;
  saved = shapesFromApi(store.race);
  editor.setFrame(null, placeholderSize(saved) ?? saved.size ?? { width: 1280, height: 720 });
  editor.load(saved);
  changed();
}

/** Show the race as the server has it now; the list it was picked from may be old. */
export function showCalibration(calibration) {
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

export function loadFrame(ms) {
  loading = fetchFrame(ms);
  return loading;
}

async function fetchFrame(ms) {
  const request = ++frameRequest;
  if (store.stream) {
    const { width, height } = store.stream;
    videoSize = { width, height };
    showFrame(null, videoSize);
    setNotice('A live stream has no frame to show yet. Load a still picture taken by the same camera, under “Exact coordinates and still pictures”.');
    return;
  }
  if (!store.race?.video_path) {
    videoSize = null;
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
    videoSize = size;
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
  changed();
  emit('calibration');
}

/** Streams have no file to take a frame from, so let the user bring a picture. */
async function useStill(e) {
  const [file] = e.target.files;
  e.target.value = '';
  if (!file) return;
  const { session } = store;
  try {
    const bitmap = await createImageBitmap(file);
    // The first frame tells the size of the video, which the picture has to be scaled to.
    await loading;
    if (session !== store.session) return;
    frameRequest++;
    const { width, height } = videoSize ?? bitmap;
    if (!sameAspect(bitmap, { width, height })) {
      toast(`That picture is ${dimensions(bitmap)}, but the video is ${dimensions(videoSize)}. Use one with the same shape.`, 'error');
      return;
    }
    // The picture only stands in for the video: coordinates keep the video's own size.
    showFrame(bitmap, { width, height });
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
  const settled = !dirty && isCalibrated() && !(frameKnown() && isOtherSize(saved, editor.source));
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
  const { text = '', scale = false } = (frameKnown() && warningFor(editor.shapes, editor.source)) || {};
  const warning = $('#calib-warning');
  warning.hidden = !text;
  // It is announced when it changes, so leave it alone while someone is only drawing.
  if (warning.dataset.shown !== text + scale) {
    warning.dataset.shown = text + scale;
    warning.replaceChildren(h('span', {}, text), ...(scale ? [h('button', {
      type: 'button', id: 'calib-scale', onclick: () => editor.apply(scaleShapes(editor.shapes, editor.source)),
    }, 'Scale it to this video')] : []));
  }
  $('#frame-size').textContent = frameKnown() ? `${dimensions(editor.source)} px` : '';
}

const frameKnown = () => Boolean(editor.image || store.stream);

function warningFor(shapes, frame) {
  if (isOtherSize(shapes, frame)) {
    const text = `This calibration was made on a ${dimensions(shapes.size)} picture, but this video is ${dimensions(frame)}.`;
    if (!sameAspect(shapes.size, frame)) {
      return { text: `${text} The shape is different too, so draw the line and the track area again.` };
    }
    // Once something was redrawn here, scaling would move that as well.
    return sameShapes(shapes, saved)
      ? { text, scale: true }
      : { text: `${text} Check that the line, the track area and the plate zone all fit before you save.` };
  }
  if (isOutside(shapes, frame)) {
    return { text: `Part of this calibration lies outside the ${dimensions(frame)} frame. It was probably made for another video size. Draw it again before processing.` };
  }
  if (!videoSize) {
    return { text: `The size of the video isn’t known yet, so these are pixels of your ${dimensions(frame)} picture. Come back to this step once the video or stream is set.` };
  }
  return null;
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
    editor.apply({ ...shapesFromJson($('#calib-json').value), size: { ...editor.source } });
    toast('Coordinates applied. Save to keep them.');
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function autoDetect({ asked }) {
  const button = $('#calib-detect');
  button.disabled = true;
  const { fingerprint } = editor;
  const video = store.race.video_path;
  try {
    const found = await raceApi('POST', '/calibration/auto-detect', {
      t_ms: Math.round(frameTime),
      video_path: video,
      orientation: $('#calib-orientation').value,
      save: false,
    });
    const { line } = shapesFromApi(found);
    if (!line) throw new Error('No line found.');
    // Someone who started drawing meanwhile knows better than the suggestion.
    if (editor.fingerprint !== fingerprint || store.race.video_path !== video) {
      if (asked) toast('The drawing changed meanwhile, so the suggested line wasn’t used.');
      return;
    }
    const shapes = isOtherSize(editor.shapes, editor.source) ? scaleShapes(editor.shapes, editor.source) : editor.shapes;
    editor.apply({ ...shapes, line });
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
  const size = frameKnown() ? editor.source : editor.shapes.size;
  try {
    const result = await raceWrite(async (call) => {
      const answer = await call('POST', '/calibration', {
        ...shapesToApi(editor.shapes),
        calibration_size: size && [size.width, size.height],
      });
      remember(id, { calibrated: true });
      return answer;
    }, 'The calibration wasn’t saved.');
    store.calibration = result;
    saved = shapesFromApi(result);
    // Saved on this frame: whatever size they came from, they are for this one now.
    editor.shapes.size = saved.size;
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
