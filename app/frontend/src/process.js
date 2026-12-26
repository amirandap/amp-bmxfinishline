// Process step: start, stop, progress.

import { api, isStale } from './api.js';
import { loadArrivals } from './board.js';
import { calibrationSizeProblem, isCalibrated, saveCalibration } from './calibration.js';
import { $, confirmDialog, h, toast } from './dom.js';
import { formatDuration, formatTime, plural } from './format.js';
import { rerunEffect, statusNews } from './results.js';
import { goTo } from './steps.js';
import { emit, isActive, on, store } from './store.js';
import { currentSource, refreshRace } from './video.js';
import { raceWrite } from './writes.js';

const STATE_TEXT = {
  running: 'Looking for riders…',
  stopping: 'Stopping. Finishing the last riders…',
  finished: 'Finished',
  error: 'Stopped by an error',
  idle: '',
};

/** Bumped on every status, so a slow HTTP answer can't overwrite a newer pushed one. */
let version = 0;
/** First sample of the run, for the time-left estimate. */
let runStart = null;
let stoppingSince = null; // when "stopping" was first seen

export function setupProcess() {
  $('#start').addEventListener('click', start);
  $('#stop').addEventListener('click', stop);
  $('#run').addEventListener('click', (e) => {
    if (e.target.closest('[data-review]')) goTo('review', { focus: true });
  });
  on('select', () => {
    store.status = { state: 'idle' };
    store.statusKnown = false;
    runStart = null;
    version++;
    render();
  });
  on('race status arrivals calibration', render);
  checkBackend();
}

/** The single entry point for pipeline status, from the socket, polling and start/stop. */
export function applyStatus(status) {
  version++;
  const previous = store.statusKnown ? store.status.state : null;
  const first = !store.statusKnown;
  store.status = status;
  store.statusKnown = true;
  if (status.state !== 'running') runStart = null;
  else if (!runStart || status.frames_processed < runStart.frames) {
    runStart = { at: performance.now(), frames: status.frames_processed ?? 0 };
  }
  if (status.state !== 'stopping') stoppingSince = null;
  else stoppingSince ??= performance.now();
  emit('status');

  // Opening a race in the middle of a run should land on its progress.
  if (first && isActive(status.state) && !store.stepPinned) goTo('process');
  const news = statusNews(previous, status.state);
  if (!news) return;
  if (news === 'error') toast('Processing failed. The Process step shows why.', 'error');
  else toast(previous === 'stopping' || news === 'idle' ? 'Processing stopped' : 'Processing finished', 'success');
  loadArrivals().then((loaded) => {
    const completed = previous === 'running' && news === 'finished';
    if (loaded && completed && store.arrivals.length && store.step === 'process') goTo('review');
  });
}

export function applyError(message) {
  store.status = { ...store.status, error: message };
  emit('status');
}

async function start() {
  const source = currentSource();
  if (!source) {
    toast('Add photos or a video first.', 'error');
    goTo('upload');
    return;
  }
  if (store.calibrationDirty) {
    const save = await confirmDialog({
      title: 'Save the calibration first?',
      body: 'You changed the finish line or track area but didn’t save it. Processing uses the saved version.',
      action: 'Save and start',
    });
    if (!save || !(await saveCalibration())) return;
  } else if (!isCalibrated()) {
    const go = await confirmDialog({
      title: 'Start without calibrating?',
      body: 'The finish line is still the placeholder in the middle of the picture. Crossings will only be right if yours is there too.',
      action: 'Start anyway',
    });
    if (!go) return;
  } else if (calibrationSizeProblem()) {
    const go = await confirmDialog({
      title: 'Start with a calibration for another video?',
      body: `${calibrationSizeProblem()} Crossings will be wrong or missed if it doesn’t fit.`,
      action: 'Start anyway',
    });
    if (!go) return;
  }
  const reset = store.arrivals.length > 0 && $('#run-reset').checked;
  if (store.arrivals.length && !(await confirmRerun(reset))) return;
  const options = { reset };
  if (source.type === 'rtmp') {
    const { width, height, fps } = store.stream;
    Object.assign(options, { width, height, fps });
  }
  $('#start').disabled = true;
  try {
    const before = version;
    const status = await raceWrite(
      (call) => call('POST', '/process/start', { input_type: source.type, input: source.input, options }),
      'Processing didn’t start.');
    if (version === before) applyStatus(status);
    refreshRace();
  } catch (error) {
    if (!isStale(error)) toast(`Couldn’t start. ${error.message}`, 'error');
  } finally {
    $('#start').disabled = false;
  }
}

/** Rows that survive a second run are detected again: say so before, not after. */
function confirmRerun(reset) {
  const { kept, replaced } = rerunEffect(store.arrivals, reset);
  const who = reset ? ' you added or corrected' : '';
  const body = [
    replaced && `${plural(replaced, 'automatic result is', 'automatic results are')} replaced.`,
    kept && `${plural(kept, `rider${who} stays`, `riders${who} stay`)} in the list and may be found again as ${kept === 1 ? 'a duplicate' : 'duplicates'}. Afterwards, tick both rows in Review and choose “Merge into one”.`,
  ].filter(Boolean).join(' ');
  return confirmDialog({ title: 'Process this race again?', body, action: 'Process again' });
}

async function stop() {
  $('#stop').disabled = true;
  try {
    const before = version;
    const status = await raceWrite((call) => call('POST', '/process/stop'), 'Processing didn’t stop.');
    if (version === before) applyStatus(status);
  } catch (error) {
    if (!isStale(error)) toast(`Couldn’t stop. ${error.message}`, 'error');
  } finally {
    render();
  }
}

function render() {
  if (!store.race) return;
  const { state, frames_processed: frames = 0, total_frames: total, arrivals_detected: found = 0, error } = store.status;
  const active = isActive(state);
  const source = currentSource();

  $('#run-source').replaceChildren(source ? source.label : 'None yet');
  $('#run-calibration').textContent = store.calibrationDirty ? 'Changed but not saved' : !isCalibrated() ? 'Not set: placeholder in the middle of the picture' : calibrationSizeProblem() ? 'Saved for another video size' : 'Saved';
  $('#start').hidden = active;
  $('#start').textContent = store.arrivals.length ? 'Process again' : 'Start processing';
  $('#stop').hidden = !active;
  // A live run first works off what it had received; a second Stop skips that.
  // The server takes one within the first second for a double click.
  const canSkip = state === 'stopping' && !total && performance.now() - stoppingSince > 1500;
  $('#stop').disabled = state === 'stopping' && !canSkip;
  $('#stop').textContent = canSkip ? 'Stop now' : state === 'stopping' ? 'Stopping…' : 'Stop';
  $('#stop').title = canSkip ? 'Skip the video that was received but not checked yet' : '';
  $('#reset-row').hidden = active || !store.arrivals.length;

  $('#run').hidden = state === 'idle' && !error;
  $('#run-state').textContent = STATE_TEXT[state] ?? state;
  $('#run-arrivals').textContent = found.toLocaleString();
  $('#run-frames').textContent = total ? `${frames.toLocaleString()} / ${total.toLocaleString()}` : frames.toLocaleString();
  const bar = $('#run-bar');
  bar.hidden = !active && !total;
  // Streams have no length: without a value the bar shows "busy".
  if (total) bar.value = state === 'finished' && frames >= total * 0.98 ? 1 : Math.min(1, frames / total);
  else bar.removeAttribute('value');
  $('#run-eta').textContent = timeLeft(frames, total);
  $('#camera-warning').hidden = !store.status.camera_moved;
  // A run can carry on, or end well, with something to say: only the error state is a failure.
  const failed = state === 'error';
  $('#run-error').className = `callout ${failed ? 'error' : 'warn'}`;
  $('#run-error').setAttribute('role', failed ? 'alert' : 'status');
  $('#run-error').hidden = !error;
  $('#run-error').textContent = error ?? '';

  const review = !active && store.arrivals.length > 0;
  $('#latest').replaceChildren(
    ...store.arrivals.slice(-6).reverse().map((a) => h('li', {},
      h('span', { class: 'num' }, String(a.effective_position ?? a.position ?? '')),
      h('span', { class: `plate ${a.bib ? '' : 'unread'}` }, a.bib || '?'),
      h('span', { class: 'num' }, formatTime(a.timestamp_ms)))),
    ...(review ? [h('li', { class: 'latest-action' },
      h('button', { type: 'button', class: 'primary', dataset: { review: '' } }, `Review ${plural(store.arrivals.length, 'rider')}`))] : []),
  );
}

function timeLeft(frames, total) {
  if (store.status.state !== 'running' || !total || !runStart) return '';
  const seconds = (performance.now() - runStart.at) / 1000;
  const done = frames - runStart.frames;
  if (seconds < 3 || done <= 0) return '';
  return `about ${formatDuration(((total - frames) / done) * seconds)} left`;
}

/** Say up front when the server can't detect riders or read plates. */
async function checkBackend() {
  let ready;
  try {
    ready = await api('GET', '/health/ready');
  } catch {
    return;
  }
  const missing = (value) => value === false || /missing|unavailable|not/i.test(String(value));
  const problems = [
    missing(ready.detector) && 'The rider detector isn’t installed on the server, so processing will fail.',
    missing(ready.ocr_engine) && 'The plate reader isn’t installed on the server, so you’ll have to type every plate.',
  ].filter(Boolean);
  $('#backend-warning').textContent = problems.join(' ');
  $('#backend-warning').hidden = !problems.length;
}
