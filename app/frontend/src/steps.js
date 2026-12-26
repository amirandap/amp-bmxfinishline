// The create -> upload -> calibrate -> process -> review -> export stepper.

import { calibrationSizeProblem, isCalibrated } from './calibration.js';
import { $, h, icon } from './dom.js';
import { baseName, plural } from './format.js';
import { STEPS, currentStep, duplicateBibs, needsReview } from './results.js';
import { emit, isActive, on, store } from './store.js';

const NAMES = {
  create: 'Create', upload: 'Photos', calibrate: 'Calibrate', process: 'Process', review: 'Review', export: 'Export',
};

const hasSource = () => Boolean(store.stream || store.race?.video_path);

const calibrationReady = () => isCalibrated() && !store.calibrationDirty && !calibrationSizeProblem();

/** The step that needs work next, whatever panel is open. */
export const nextStep = () => currentStep({
  race: store.race,
  hasSource: hasSource(),
  calibrated: calibrationReady(),
  status: store.status,
  arrivals: store.arrivals,
});

function details() {
  const review = store.arrivals.filter(needsReview).length;
  const twice = duplicateBibs(store.arrivals).length;
  const { state } = store.status;
  const video = store.stream ? 'Live stream' : baseName(store.race.video_path);
  const processed = store.arrivals.length > 0 || state === 'finished';
  return {
    create: { done: true, text: 'Done' },
    upload: { done: hasSource() || processed, text: video || (processed ? 'Added' : 'None yet') },
    calibrate: {
      done: calibrationReady(),
      text: !hasSource() ? 'Video only' : store.calibrationDirty ? 'Unsaved' : !isCalibrated() ? 'Draw the line' : calibrationReady() ? 'Saved' : 'Check the size',
    },
    process: {
      done: processed && !isActive(state),
      text: isActive(state) ? 'Running' : processed ? plural(store.arrivals.length, 'rider') : 'Not run yet',
    },
    review: {
      done: store.arrivals.length > 0 && !review && !twice,
      text: review ? `${review} to check` : twice ? 'Plate used twice' : store.arrivals.length ? 'All checked' : 'Nothing yet',
    },
    export: { done: false, text: 'CSV or JSON' },
  };
}

export function setupSteps() {
  $('#steps').addEventListener('click', (e) => {
    const step = e.target.closest('button')?.dataset.go;
    if (step === 'create') emit('create');
    else if (step) goTo(step);
  });
  on('select race arrivals status calibration step', render);
}

export function goTo(step, { focus = false } = {}) {
  if (!store.race) return;
  store.step = step;
  for (const panel of document.querySelectorAll('.panel')) panel.hidden = panel.dataset.step !== step;
  history.replaceState(null, '', `#/${store.race.id}/${step}`);
  emit('step');
  const heading = $(`.panel[data-step="${step}"] h2`);
  if (focus && heading) {
    heading.tabIndex = -1;
    heading.focus();
  }
}

function render() {
  if (!store.race) return;
  const next = nextStep();
  const info = details();
  const focused = document.activeElement?.dataset?.go;
  $('#steps').replaceChildren(...STEPS.map((step, i) => {
    const { done, text } = info[step];
    return h('li', { class: [done && 'done', step === next && 'next'].filter(Boolean).join(' ') },
      h('button', { type: 'button', dataset: { go: step }, 'aria-current': step === store.step ? 'step' : null },
        h('span', { class: 'step-mark' }, done && step !== next ? icon('check') : String(i + 1)),
        h('span', { class: 'step-name' }, NAMES[step]),
        h('span', { class: 'step-text' }, text),
        step === next && h('span', { class: 'visually-hidden' }, '(do this next)')));
  }));
  if (focused) $(`#steps [data-go="${focused}"]`)?.focus();
  // On a phone the steps scroll sideways; keep the open one in view.
  const open = $('#steps [aria-current]')?.parentElement;
  if (open) $('#steps').scrollLeft = open.offsetLeft - 40;
}
