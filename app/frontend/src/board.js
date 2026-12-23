// The finish order: list, filter, reorder, merge, add. The inspector edits one rider.

import { arrivalPath, isStale, mediaUrl, raceApi } from './api.js';
import { $, h, icon, openDialog, toast } from './dom.js';
import { STATUS_LABELS, formatGap, formatPercent, formatTime, parseTime, plural } from './format.js';
import { duplicateBibs, inOrder, moveItem, needsReview, patchArrival, sortArrivals, upsertArrival } from './results.js';
import { goTo } from './steps.js';
import { emit, isActive, on, store } from './store.js';
import { anyPending, enqueue, pendingWrites, writeCount, writesSettled } from './writes.js';

let filter = 'all';
let picked = [];
let request = 0;
let latestLoad;
let rowCache = new Map();
let dragging = null;
let reloadTimer;
/** Ids as the server last listed them, to go back to when a new order can't be saved. */
let serverOrder = [];

export function setupBoard() {
  const board = $('#board');
  board.addEventListener('click', onRowClick);
  board.addEventListener('change', (e) => {
    if (e.target.matches('[data-act="pick"]')) togglePick(e.target.closest('li').dataset.id);
  });
  board.addEventListener('pointerdown', dragStart);
  $('#filter').addEventListener('change', (e) => setFilter(e.target.value));
  $('#merge').addEventListener('click', mergePicked);
  $('#merge-clear').addEventListener('click', clearPicks);
  // Not a submit button: Enter in the plate field has to mean "Merge".
  $('#merge-cancel').addEventListener('click', () => $('#merge-dialog').close());
  setupAddRider();
  window.addEventListener('beforeunload', (e) => {
    if (anyPending()) e.preventDefault();
  });

  on('select', () => {
    store.arrivals = [];
    store.arrivalsLoaded = false;
    store.selectedId = null;
    picked = [];
    serverOrder = [];
    filter = 'all';
    rowCache = new Map();
    request++;
    clearTimeout(reloadTimer);
    render();
  });
  on('arrivals status', render);
  on('selection', () => {
    for (const row of $('#board').children) row.classList.toggle('open', row.dataset.id === store.selectedId);
  });
}

// ── Data ────────────────────────────────────────────────────────────

export function setArrivals(list) {
  store.arrivals = sortArrivals(list);
  store.arrivalsLoaded = true;
  picked = picked.filter((id) => list.some((a) => a.id === id));
  emit('arrivals');
}

/**
 * Resolves to whether the list on screen is now the server's. A load overtaken by a newer
 * one answers with that one's outcome.
 */
export function loadArrivals() {
  latestLoad = load();
  return latestLoad;
}

/**
 * What is on screen runs ahead of the server while changes are being saved, so this waits
 * for them: an answer from before a change would put the old order back.
 */
async function load() {
  const { session } = store;
  if (!session) return false;
  const mine = ++request;
  const overtaken = () => (session === store.session ? latestLoad : false);
  try {
    let list;
    let changes;
    do {
      await writesSettled(session.id);
      if (mine !== request) return overtaken();
      changes = writeCount(session.id);
      list = await raceApi('GET', '/arrivals');
      if (mine !== request) return overtaken();
    } while (changes !== writeCount(session.id));
    serverOrder = list.map((a) => a.id);
    setArrivals(list);
    return true;
  } catch (error) {
    if (isStale(error)) return false;
    if (error.status === 404) emit('gone');
    else toast(`Couldn’t load the riders. ${error.message}`, 'error');
    return false;
  }
}

/** Show a change to one rider before the server has it. */
export function showChange(id, fields) {
  if (store.arrivals.some((a) => a.id === id)) setArrivals(patchArrival(store.arrivals, id, fields));
}

/** A rider pushed over the socket: show it now, then fetch the exact order in the background. */
export function arrivalPushed(arrival) {
  setArrivals(upsertArrival(store.arrivals, arrival));
  clearTimeout(reloadTimer);
  reloadTimer = setTimeout(loadArrivals, 800);
}

// ── Rendering ───────────────────────────────────────────────────────

const visible = () => (filter === 'review' ? store.arrivals.filter(needsReview) : store.arrivals);

export function setFilter(value) {
  filter = value;
  $(`#filter input[value="${value}"]`).checked = true;
  render();
}

function render() {
  if (dragging) return;
  const { arrivals } = store;
  const review = arrivals.filter(needsReview).length;
  $('#count-all').textContent = arrivals.length;
  $('#count-review').textContent = review;
  $('#filter').classList.toggle('has-review', review > 0);

  const winner = arrivals[0]?.timestamp_ms;
  const rows = visible();
  const focus = document.activeElement?.closest?.('#board li');
  const focusKey = focus && { id: focus.dataset.id, act: document.activeElement.dataset.act };

  const cache = new Map();
  const elements = rows.map((a) => {
    const position = arrivals.indexOf(a) + 1;
    const view = [position, a.bib, a.status, a.timestamp_ms, a.confidence, a.has_crop, a.has_image,
      winner, picked.includes(a.id), filter, arrivals.length, store.selectedId === a.id];
    const key = JSON.stringify(view);
    const known = rowCache.get(a.id);
    // Untouched rows are reused, so their thumbnails don't flicker on every update.
    const el = known?.key === key ? known.el : buildRow(a, position, winner);
    cache.set(a.id, { key, el });
    return el;
  });
  rowCache = cache;
  $('#board').replaceChildren(...elements);
  if (focusKey?.act) {
    $(`#board li[data-id="${CSS.escape(focusKey.id)}"] [data-act="${focusKey.act}"]`)?.focus({ preventScroll: true });
  }
  $('#board-head').hidden = !rows.length;
  renderEmpty(rows.length);
  renderMergeBar();
}

function buildRow(a, position, winner) {
  const review = needsReview(a);
  const label = `Position ${position}, ${a.bib ? `plate ${a.bib}` : 'plate not read'}, ${STATUS_LABELS[a.status] ?? a.status}`;
  const locked = filter !== 'all';
  const thumb = a.has_crop || a.has_image;
  return h('li', {
    class: ['row', review && 'review', store.selectedId === a.id && 'open'].filter(Boolean).join(' '),
    dataset: { id: a.id },
  },
  h('input', {
    type: 'checkbox', dataset: { act: 'pick' }, checked: picked.includes(a.id), 'aria-label': `Select position ${position} to merge`,
  }),
  h('span', { class: 'pos num' }, String(position)),
  h('button', { type: 'button', class: `plate ${a.bib ? '' : 'unread'}`, dataset: { act: 'open' }, 'aria-label': `${label}. Open` }, a.bib || '?'),
  h('span', { class: 'thumb' }, thumb && h('img', {
    src: mediaUrl(arrivalPath(a, a.has_crop ? '/crop' : '/image')), alt: '', loading: 'lazy', onerror: (e) => e.target.remove(),
  })),
  h('span', { class: 'time num' }, formatTime(a.timestamp_ms)),
  h('span', { class: 'gap num' }, position === 1 ? 'Winner' : formatGap(a.timestamp_ms, winner)),
  h('span', { class: 'status' },
    h('span', { class: `tag ${review ? 'warn' : ''}` }, STATUS_LABELS[a.status] ?? a.status),
    a.status !== 'MANUAL_OK' && a.bib ? h('small', { class: 'num' }, formatPercent(a.confidence)) : null),
  h('span', { class: 'move' },
    h('button', { type: 'button', class: 'icon-button', dataset: { act: 'up' }, disabled: locked || position === 1, 'aria-label': `Move position ${position} up` }, icon('up')),
    h('button', { type: 'button', class: 'icon-button', dataset: { act: 'down' }, disabled: locked || position === store.arrivals.length, 'aria-label': `Move position ${position} down` }, icon('down')),
    h('span', { class: 'grip', hidden: locked, 'aria-hidden': 'true', title: 'Drag to reorder' }, icon('grip'))));
}

function renderEmpty(shown) {
  const el = $('#board-empty');
  el.hidden = shown > 0 || !store.arrivalsLoaded;
  if (el.hidden) return;
  if (store.arrivals.length) {
    el.replaceChildren(
      h('p', {}, h('strong', {}, 'Every rider is checked.')),
      h('p', {}, h('button', { type: 'button', class: 'primary', onclick: () => goTo('export', { focus: true }) }, 'Get the results')));
  } else if (isActive(store.status.state)) {
    el.replaceChildren(h('p', {}, h('strong', {}, 'No crossings yet.')), h('p', {}, 'Riders appear here as soon as they cross the line.'));
  } else if (store.status.state === 'finished') {
    el.replaceChildren(
      h('p', {}, h('strong', {}, 'No riders crossed the line.')),
      h('p', {}, 'Check that the finish line and track area are where the riders pass, then process again.'),
      h('p', {}, h('button', { type: 'button', onclick: () => goTo('calibrate', { focus: true }) }, 'Check the finish line')));
  } else {
    el.replaceChildren(
      h('p', {}, h('strong', {}, 'No riders yet.')),
      h('p', {}, 'Process the video to find the crossings, or add riders by hand.'),
      h('p', {}, h('button', { type: 'button', onclick: () => goTo('process', { focus: true }) }, 'Go to processing')));
  }
}

// ── Row actions ─────────────────────────────────────────────────────

function onRowClick(e) {
  const row = e.target.closest('li');
  if (!row) return;
  const act = e.target.closest('[data-act]')?.dataset.act;
  const { id } = row.dataset;
  const index = store.arrivals.findIndex((a) => a.id === id);
  if (act === 'pick' || e.target.closest('.grip')) return;
  if (act === 'up') reorder(index, index - 1);
  else if (act === 'down') reorder(index, index + 1);
  else openArrival(id);
}

export function openArrival(id) {
  store.selectedId = id;
  emit('selection');
}

async function reorder(from, to) {
  if (from === to || from < 0 || to < 0 || to >= store.arrivals.length) return;
  const ids = moveItem(store.arrivals, from, to).map((a) => a.id);
  setArrivals(inOrder(store.arrivals, ids));
  try {
    await enqueue((call) => call('POST', '/arrivals/reorder', { arrival_ids_in_order: ids }), 'The new order wasn’t saved.');
  } catch (error) {
    if (isStale(error)) return;
    toast(`The order wasn’t saved. ${error.message}`, 'error');
    // A later move that is still on its way carries the whole order with it.
    if (!pendingWrites(store.race.id)) setArrivals(inOrder(store.arrivals, serverOrder));
  }
  loadArrivals();
}

/** Pointer-based, so it works with a finger as well (HTML drag and drop doesn't). */
function dragStart(e) {
  if (!e.target.closest('.grip') || e.button !== 0) return;
  const row = e.target.closest('li');
  const board = $('#board');
  const from = [...board.children].indexOf(row);
  e.preventDefault();
  row.setPointerCapture(e.pointerId);
  row.classList.add('dragging');
  const startY = e.clientY + window.scrollY;
  dragging = { to: from };

  const mark = () => {
    for (const [i, el] of [...board.children].entries()) {
      el.classList.toggle('drop-before', dragging.to < from && i === dragging.to);
      el.classList.toggle('drop-after', dragging.to > from && i === dragging.to);
    }
  };
  const move = (ev) => {
    if (ev.clientY < 70) window.scrollBy(0, -12);
    else if (ev.clientY > window.innerHeight - 70) window.scrollBy(0, 12);
    row.style.transform = `translateY(${ev.clientY + window.scrollY - startY}px)`;
    let to = 0;
    for (const el of board.children) {
      if (el === row) continue;
      const box = el.getBoundingClientRect();
      if (ev.clientY > box.top + box.height / 2) to++;
    }
    dragging.to = to;
    mark();
  };
  const end = (commit) => {
    row.removeEventListener('pointermove', move);
    row.removeEventListener('pointerup', drop);
    row.removeEventListener('pointercancel', cancel);
    document.removeEventListener('keydown', key);
    const { to } = dragging;
    dragging = null;
    row.classList.remove('dragging');
    row.style.transform = '';
    for (const el of board.children) el.classList.remove('drop-before', 'drop-after');
    // The list may have changed under the drag, so look the rider up again.
    const index = store.arrivals.findIndex((a) => a.id === row.dataset.id);
    if (commit && to !== from && index >= 0) reorder(index, Math.min(to, store.arrivals.length - 1));
    else render();
  };
  const drop = () => end(true);
  const cancel = () => end(false);
  const key = (ev) => ev.key === 'Escape' && end(false);
  row.addEventListener('pointermove', move);
  row.addEventListener('pointerup', drop);
  row.addEventListener('pointercancel', cancel);
  document.addEventListener('keydown', key);
}

// ── Merge ───────────────────────────────────────────────────────────

function togglePick(id) {
  picked = picked.includes(id) ? picked.filter((p) => p !== id) : [...picked, id].slice(-2);
  render();
}

function clearPicks() {
  picked = [];
  render();
}

/** The same plate twice is nearly always one rider found twice. */
function renderDuplicates() {
  const found = picked.length ? [] : duplicateBibs(store.arrivals);
  $('#duplicates').hidden = !found.length;
  $('#duplicates').replaceChildren(...found.map(({ bib, positions }) => h('p', { class: 'callout warn' },
    h('span', {}, `Plate ${bib} is at positions ${positions.join(' and ')}.`),
    h('button', {
      type: 'button',
      onclick: () => {
        picked = positions.slice(0, 2).map((at) => store.arrivals[at - 1].id);
        setFilter('all');
        $('#merge').focus();
      },
    }, 'Select to merge'))));
}

function renderMergeBar() {
  renderDuplicates();
  $('#merge-bar').hidden = !picked.length;
  const at = picked.map((id) => store.arrivals.findIndex((a) => a.id === id) + 1).sort((a, b) => a - b);
  $('#merge-text').textContent = at.length === 2
    ? `Positions ${at[0]} and ${at[1]} selected`
    : `Position ${at[0]} selected. Select the duplicate too.`;
  $('#merge').disabled = at.length !== 2;
}

async function mergePicked() {
  const pair = store.arrivals.filter((a) => picked.includes(a.id));
  if (pair.length !== 2) return;
  const [first, second] = pair;
  // Keep the row that carries more knowledge: confirmed first, then the surer reading.
  const weight = (a) => (a.status === 'MANUAL_OK' ? 2 : 0) + (a.bib ? 1 : 0) + (a.confidence ?? 0) / 10;
  const suggested = weight(second) > weight(first) ? second : first;
  const bibInput = $('#merge-bib');
  const other = (a) => (a === first ? second : first);
  const fill = (keep) => {
    bibInput.value = keep.bib || other(keep).bib || '';
  };
  $('#merge-options').replaceChildren(...pair.map((a) => h('label', { class: 'merge-option' },
    h('input', { type: 'radio', name: 'keep', value: a.id, checked: a === suggested, onchange: () => fill(a) }),
    h('span', { class: `plate ${a.bib ? '' : 'unread'}` }, a.bib || '?'),
    h('span', {}, h('b', {}, `Position ${store.arrivals.indexOf(a) + 1}`), h('br'), h('span', { class: 'num' }, formatTime(a.timestamp_ms))),
    (a.has_crop || a.has_image) && h('img', { src: mediaUrl(arrivalPath(a, a.has_crop ? '/crop' : '/image')), alt: '' }))));
  fill(suggested);
  if ((await openDialog($('#merge-dialog'))) !== 'ok') return;
  const keepId = $('#merge-options input:checked').value;
  const mergeId = pair.find((a) => a.id !== keepId).id;
  const bib = bibInput.value.trim();
  try {
    await enqueue(async (call) => {
      await call('POST', '/arrivals/merge', { keep_id: keepId, merge_id: mergeId, bib });
    }, 'Two riders weren’t merged.');
    picked = [];
    if (store.selectedId === mergeId) openArrival(null);
    toast('Merged into one rider', 'success');
  } catch (error) {
    if (!isStale(error)) toast(`Not merged. ${error.message}`, 'error');
  }
  loadArrivals();
}

// ── Add a missed rider ──────────────────────────────────────────────

function setupAddRider() {
  const dialog = $('#add-dialog');
  const time = $('#add-time');
  const image = $('#add-image');
  let previewTimer;

  const preview = () => {
    clearTimeout(previewTimer);
    const ms = parseTime(time.value);
    if (ms === null || !store.race.video_path || store.stream) return;
    previewTimer = setTimeout(() => {
      image.src = mediaUrl(`/races/${encodeURIComponent(store.race.id)}/frame?t_ms=${ms}&path=${encodeURIComponent(store.race.video_path)}`);
    }, 200);
  };
  image.addEventListener('load', () => ($('#add-preview').hidden = false));
  image.addEventListener('error', () => ($('#add-preview').hidden = true));
  time.addEventListener('input', preview);
  dialog.addEventListener('click', (e) => {
    const step = Number(e.target.closest('[data-step]')?.dataset.step);
    if (!step) return;
    time.value = formatTime(Math.max(0, (parseTime(time.value) ?? 0) + step));
    preview();
  });
  $('#add-cancel').addEventListener('click', () => dialog.close());

  $('#add-rider').addEventListener('click', () => {
    const near = store.arrivals.find((a) => a.id === store.selectedId) ?? store.arrivals.at(-1);
    time.value = near ? formatTime(near.timestamp_ms) : '';
    $('#add-bib').value = '';
    $('#add-error').hidden = true;
    $('#add-preview').hidden = true;
    image.removeAttribute('src');
    dialog.showModal();
    time.focus();
    time.select();
    preview();
  });

  $('#add-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const ms = parseTime(time.value);
    const problem = $('#add-error');
    problem.hidden = ms !== null;
    if (ms === null) {
      problem.textContent = 'Enter the time as minutes and seconds, such as 0:12.345.';
      time.focus();
      return;
    }
    e.submitter.disabled = true;
    try {
      const bib = $('#add-bib').value.trim();
      const added = await enqueue(
        (call) => call('POST', '/arrivals', { bib: bib || null, timestamp_ms: ms }),
        `The rider at ${formatTime(ms)} wasn’t added.`);
      dialog.close();
      setFilter('all');
      await loadArrivals();
      const position = store.arrivals.findIndex((a) => a.id === added.id) + 1;
      toast(position ? `Added at position ${position} of ${plural(store.arrivals.length, 'rider')}` : 'Rider added', 'success');
    } catch (error) {
      if (isStale(error)) return;
      problem.textContent = error.message;
      problem.hidden = false;
    } finally {
      e.submitter.disabled = false;
    }
  });
}
