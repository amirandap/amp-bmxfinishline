// Review one rider: look at the frames, settle the plate, go on to the next.

import { api, arrivalPath, isStale, mediaUrl } from './api.js';
import { loadArrivals, openArrival, setArrivals, showChange } from './board.js';
import { $, confirmDialog, h, icon, toast } from './dom.js';
import { STATUS_LABELS, formatGap, formatPercent, formatTime } from './format.js';
import { FramePlayer } from './player.js';
import { duplicateBibs, needsReview, nextToReview, upsertArrival } from './results.js';
import { goTo } from './steps.js';
import { on, store } from './store.js';
import { enqueue } from './writes.js';

const wide = window.matchMedia('(min-width: 1000px)');
let shown = null;
let player = null;
let viewerPlayer = null;
/** Focus the plate field after moving on with the keyboard; not after a tap on a phone. */
let focusInput = false;
/**
 * Saving puts the next rider under the same key and the same buttons. A second press this
 * soon was meant for the rider before: it must not confirm one nobody has looked at.
 */
const TOO_SOON_MS = 500;
let advancedAt = -Infinity;
let typed = false;
/** Plates typed but not saved, by arrival, so that looking at another rider doesn't lose them. */
const drafts = new Map();
function pressedTwice() {
  if (performance.now() - advancedAt >= TOO_SOON_MS) return false;
  // The second click left the focus on its button, where the next Enter would press it.
  if (finePointer()) $('#bib').focus({ preventScroll: true });
  return true;
}
const finePointer = () => window.matchMedia('(pointer: fine)').matches;

export function setupInspector() {
  const dialog = $('#inspector');
  on('selection', open);
  on('arrivals step', () => (store.selectedId ? refresh() : renderPrompt()));
  on('select', close);
  dialog.addEventListener('close', () => {
    // Closed with Escape or the back gesture, not by us.
    if (shown && !dialog.open && !dialog.dataset.switching) openArrival(null);
  });
  wide.addEventListener('change', () => {
    if (!shown) return;
    dialog.dataset.switching = '1';
    dialog.close();
    present();
    setTimeout(() => delete dialog.dataset.switching);
  });
  $('#viewer').addEventListener('close', () => {
    viewerPlayer = null;
    $('#viewer').replaceChildren();
  });
  document.addEventListener('keydown', onKey);
}

const current = () => store.arrivals.find((a) => a.id === store.selectedId);

function open() {
  const arrival = current();
  if (!arrival) {
    close();
    return;
  }
  if (shown !== arrival.id) build(arrival);
  present();
  renderPrompt();
  $(`#board li[data-id="${CSS.escape(arrival.id)}"]`)?.scrollIntoView({ block: 'nearest' });
  const input = $('#bib');
  if (focusInput || finePointer()) {
    input.focus({ preventScroll: true });
    input.select();
  }
  focusInput = false;
}

/** A side panel on a laptop; a full-screen sheet on a phone. */
function present() {
  const dialog = $('#inspector');
  if (dialog.open) return;
  if (wide.matches) dialog.show();
  else dialog.showModal();
}

function close() {
  shown = null;
  player = null;
  const dialog = $('#inspector');
  if (dialog.open) dialog.close();
  dialog.replaceChildren();
  renderPrompt();
}

function renderPrompt() {
  const el = $('#inspector-empty');
  el.hidden = Boolean(shown) || !store.arrivals.length;
  if (el.hidden) return;
  const left = store.arrivals.filter(needsReview);
  el.replaceChildren(...(left.length ? [
    h('p', { class: 'big num' }, String(left.length)),
    h('p', {}, left.length === 1 ? 'rider needs a look' : 'riders need a look'),
    h('button', { type: 'button', class: 'primary large', onclick: startReview }, 'Start reviewing'),
    h('p', { class: 'hint' }, 'Type the plate and press Enter to jump to the next one.'),
  ] : duplicateBibs(store.arrivals).length ? [
    h('p', {}, h('strong', {}, 'A plate is used twice')),
    h('p', {}, 'Merge the two rows if it is one rider, or correct the plate that was misread.'),
  ] : [
    h('p', {}, h('strong', {}, 'Every rider is checked')),
    h('button', { type: 'button', class: 'primary large', onclick: () => goTo('export', { focus: true }) }, 'Get the results'),
    h('p', { class: 'hint' }, 'Pick any rider to look at the frames or correct a plate.'),
  ]));
}

export function startReview() {
  const next = nextToReview(store.arrivals, null);
  if (next) {
    focusInput = true;
    openArrival(next.id);
  }
}

function build(a) {
  shown = a.id;
  typed = false;
  const input = h('input', {
    type: 'text', id: 'bib', class: 'num', maxlength: '8', inputmode: 'numeric', enterkeyhint: 'next', autocomplete: 'off', spellcheck: 'false',
    'aria-describedby': 'bib-error', oninput: () => {
      typed = true;
      drafts.set(a.id, input.value);
      $('#bib-error').hidden = true;
    },
  });
  if (drafts.has(a.id)) typed = true;
  input.value = drafts.get(a.id) ?? a.bib ?? '';
  const candidates = (a.candidates ?? []).filter((c) => c.bib);
  // Scores add up over many frames, so only their share of the total means something.
  const total = candidates.reduce((sum, c) => sum + (c.score || 0), 0) || 1;
  player = a.has_image || a.burst_dir
    ? new FramePlayer(a, { onExpand: (start) => expand(a, start) })
    : null;

  $('#inspector').replaceChildren(
    h('header', { class: 'inspector-head' },
      h('h3', { id: 'inspector-title', tabindex: '-1' }),
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Previous rider', onclick: () => browse(-1) }, icon('up')),
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Next rider', onclick: () => browse(1) }, icon('down')),
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Close', onclick: () => openArrival(null) }, icon('close'))),
    h('form', { class: 'bib-form', onsubmit: submit },
      a.has_crop && h('img', { class: 'crop', src: mediaUrl(arrivalPath(a, '/crop')), alt: 'Close-up of the number plate', onerror: (e) => e.target.remove() }),
      h('label', { for: 'bib' }, 'Plate number'),
      h('div', { class: 'joined big-entry' }, input, h('button', { type: 'submit', class: 'primary', id: 'bib-save' })),
      h('p', { class: 'field-error', id: 'bib-error', role: 'alert', hidden: true }),
      candidates.length > 0 && h('div', { class: 'candidates', role: 'group', 'aria-label': 'Possible readings, with their share of all readings' },
        ...candidates.map((c) => h('button', { type: 'button', class: 'candidate', onclick: () => pressedTwice() || save(a.id, String(c.bib)) },
          h('span', { class: 'plate' }, String(c.bib)),
          h('small', { class: 'num' }, formatPercent((c.score || 0) / total))))),
      h('div', { class: 'secondary' },
        h('button', { type: 'button', onclick: () => pressedTwice() || save(a.id, '') }, 'No readable plate'),
        h('button', { type: 'button', id: 'mark-review', onclick: () => markForReview(a.id) }, 'Check again later'),
        h('button', { type: 'button', class: 'danger-text', onclick: () => remove(a.id) }, 'Delete'))),
    player ? player.el : h('p', { class: 'hint' }, 'Added by hand, so there is no picture.'),
    h('dl', { class: 'facts compact', id: 'inspector-facts' }));
  refresh();
}

/** Update what can change while a rider is open, without touching what is being typed. */
function refresh() {
  const a = current();
  if (!a) {
    if (shown) openArrival(null);
    return;
  }
  if (shown !== a.id) return;
  const position = store.arrivals.indexOf(a) + 1;
  $('#inspector-title').replaceChildren(`Position ${position} `, h('span', { class: `tag ${needsReview(a) ? 'warn' : ''}` }, STATUS_LABELS[a.status] ?? a.status));
  $('#bib-save').textContent = nextToReview(store.arrivals, a.id) ? 'Save & next' : 'Save';
  $('#mark-review').hidden = needsReview(a);
  const facts = [
    ['Time', formatTime(a.timestamp_ms)],
    ['Gap to winner', position === 1 ? 'Winner' : formatGap(a.timestamp_ms, store.arrivals[0].timestamp_ms)],
    a.bib && a.confidence > 0 && ['Reading confidence', formatPercent(a.confidence)],
    a.gallery_confidence != null && ['Looks like this rider’s other photos', formatPercent(a.gallery_confidence)],
    a.manual_position != null && a.auto_position != null && a.manual_position !== a.auto_position
      && ['Position found automatically', String(a.auto_position)],
  ].filter(Boolean);
  $('#inspector-facts').replaceChildren(...facts.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', { class: 'num' }, v))));
}

// ── Actions ─────────────────────────────────────────────────────────

function submit(e) {
  e.preventDefault();
  if (!typed && pressedTwice()) return;
  const bib = $('#bib').value.trim();
  if (!bib) {
    $('#bib-error').textContent = 'Type the number, or choose “No readable plate”.';
    $('#bib-error').hidden = false;
    return;
  }
  save(shown, bib);
}

/**
 * Confirm a plate and move on straight away; the request runs behind. If it fails the
 * rider goes back to how it was, with a message that says which one.
 */
async function save(id, bib) {
  drafts.delete(id);
  const before = store.arrivals.find((a) => a.id === id);
  const position = store.arrivals.indexOf(before) + 1;
  const next = nextToReview(store.arrivals, id);
  const wasReview = needsReview(before);
  showChange(id, { bib: bib || null, status: 'MANUAL_OK', edited: true });
  if (next) {
    advancedAt = performance.now();
    focusInput = true;
    openArrival(next.id);
  } else if (wasReview) {
    openArrival(null);
    toast('That was the last one. Every rider is checked.', 'success');
  } else {
    $('#bib').value = bib;
    toast(bib ? `Position ${position} is plate ${bib}` : `Position ${position} has no plate`, 'success');
  }
  try {
    await enqueue(async (call) => {
      await call('PATCH', `/arrivals/${encodeURIComponent(id)}`, { bib, status: 'MANUAL_OK' });
      if (bib && (before.has_crop || before.has_image)) teach(before);
    }, `Position ${position}, ${bib ? `plate ${bib}` : 'no plate'}, wasn’t saved.`);
  } catch (error) {
    if (isStale(error)) return;
    showChange(id, { bib: before.bib, status: before.status, edited: before.edited });
    toast(`Position ${position} wasn’t saved. ${error.message}`, 'error');
  }
  loadArrivals();
}

/** A confirmed plate becomes an example for recognising the same rider later. */
async function teach(arrival) {
  try {
    const { gallery_confidence: match } = await api('POST', arrivalPath(arrival, '/feedback'));
    if (match != null) showChange(arrival.id, { gallery_confidence: match });
  } catch (error) {
    // The plate itself is saved; a missing example only means a little less help later.
    console.info('Example not stored:', error.message);
  }
}

async function markForReview(id) {
  try {
    await enqueue((call) => call('PATCH', `/arrivals/${encodeURIComponent(id)}`, { status: 'NEEDS_REVIEW' }), 'A rider wasn’t marked to check again.');
  } catch (error) {
    if (isStale(error)) return;
    toast(`Not changed. ${error.message}`, 'error');
  }
  loadArrivals();
}

async function remove(id) {
  const a = store.arrivals.find((x) => x.id === id);
  const position = store.arrivals.indexOf(a) + 1;
  const sure = await confirmDialog({
    title: `Delete position ${position}?`,
    body: `${a.bib ? `Plate ${a.bib}` : 'This rider'} at ${formatTime(a.timestamp_ms)} is removed and everyone behind moves up. If it is the same rider twice, merge them instead.`,
    action: 'Delete',
    danger: true,
  });
  if (!sure) return;
  openArrival(store.arrivals[position]?.id ?? store.arrivals[position - 2]?.id ?? null);
  setArrivals(store.arrivals.filter((x) => x.id !== id));
  try {
    await enqueue((call) => call('DELETE', `/arrivals/${encodeURIComponent(id)}`), `Position ${position} wasn’t deleted.`);
    toast('Rider deleted', 'success');
  } catch (error) {
    if (isStale(error)) return;
    setArrivals(upsertArrival(store.arrivals, a));
    toast(`Position ${position} wasn’t deleted. ${error.message}`, 'error');
  }
  loadArrivals();
}

function browse(by) {
  const at = store.arrivals.findIndex((a) => a.id === shown);
  const next = store.arrivals[at + by];
  if (next) openArrival(next.id);
}

function expand(a, start) {
  const viewer = $('#viewer');
  viewerPlayer = new FramePlayer(a, { start });
  viewer.replaceChildren(
    h('header', {},
      h('h2', {}, `Position ${store.arrivals.findIndex((x) => x.id === a.id) + 1}`),
      h('p', { class: 'hint' }, 'Click the picture to zoom. Left and right arrows step through the frames.'),
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Close', onclick: () => viewer.close() }, icon('close'))),
    viewerPlayer.el);
  viewer.showModal();
}

function onKey(e) {
  if (store.step !== 'review' || !shown || e.metaKey || e.ctrlKey) return;
  if ($('#viewer').open) {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      viewerPlayer.step(e.key === 'ArrowLeft' ? -1 : 1);
    }
    return;
  }
  if (document.querySelector('.modal[open]')) return;
  const typing = e.target.matches('input, textarea, select');
  const onBib = e.target.id === 'bib';
  if ((onBib || !typing) && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
    e.preventDefault();
    browse(e.key === 'ArrowUp' ? -1 : 1);
  } else if (e.altKey && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
    e.preventDefault();
    player?.step(e.key === 'ArrowLeft' ? -1 : 1);
  } else if (e.key === 'Escape' && !$('#inspector').matches(':modal')) {
    openArrival(null);
  }
}

