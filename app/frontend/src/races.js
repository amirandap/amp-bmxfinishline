// Race list, creating, selecting, renaming, deleting.

import { api, isStale, raceApi, racePath } from './api.js';
import { loadArrivals } from './board.js';
import { loadFrame, showCalibration } from './calibration.js';
import { $, confirmDialog, h, toast } from './dom.js';
import { formatDate } from './format.js';
import { forget } from './memory.js';
import { STEPS } from './results.js';
import { goTo, nextStep } from './steps.js';
import { emit, on, store } from './store.js';

/** Bumped by every change made here, so a list asked for before it can't undo it. */
let changes = 0;

export function setupRaces() {
  $('#create-form').addEventListener('submit', createRace);
  $('#race-list').addEventListener('click', (e) => {
    const id = e.target.closest('button')?.dataset.id;
    if (id) selectRace(id);
  });
  $('#welcome-create').addEventListener('click', focusCreate);
  $('#show-races').addEventListener('click', () => {
    showList();
    ($('#race-list [aria-current]') ?? $('#new-race-name')).focus();
  });
  $('#rename').addEventListener('click', () => toggleRename(true));
  $('#rename-cancel').addEventListener('click', () => toggleRename(false));
  $('#rename-input').addEventListener('keydown', (e) => e.key === 'Escape' && toggleRename(false));
  $('#rename-form').addEventListener('submit', renameRace);
  $('#delete-race').addEventListener('click', deleteRace);
  window.addEventListener('focus', refreshRaces);
  document.addEventListener('visibilitychange', refreshRaces);
  on('create', focusCreate);
  on('gone', async () => {
    if (!store.race) return;
    forget(store.race.id);
    toast('This race no longer exists on the server.', 'error');
    deselect();
    await loadRaces();
  });
}

const showList = () => ($('#shell').dataset.view = 'races');

function focusCreate() {
  showList();
  $('#new-race-name').focus();
}

/** Names, new races and videos may have changed on another device. Quiet when it fails. */
export async function refreshRaces() {
  if (document.hidden || !store.races) return;
  const before = changes;
  let list;
  try {
    list = await api('GET', '/races');
  } catch {
    return; // the connection badge says so already
  }
  if (before !== changes) return;
  store.races = list;
  renderList();
  if (!store.race) return;
  const fresh = list.find((r) => r.id === store.race.id);
  if (fresh) showChanges(fresh);
  else emit('gone');
}

function showChanges({ name, video_path: video }) {
  if (name !== store.race.name) showName(name);
  if (video === store.race.video_path) return;
  store.race.video_path = video;
  emit('race');
  emit('video');
}

function showName(name) {
  store.race.name = name;
  $('#race-name').textContent = name;
  document.title = `${name} · Finishline`;
}

/** A video was uploaded or picked here; the race may no longer be the open one. */
export function videoSaved(id, path) {
  changes++;
  for (const race of [store.race, store.races?.find((r) => r.id === id)]) {
    if (race?.id === id) race.video_path = path;
  }
}

export async function loadRaces() {
  try {
    store.races = await api('GET', '/races');
  } catch (error) {
    $('#race-list').replaceChildren(h('li', { class: 'empty' },
      h('p', {}, error.message),
      h('button', { type: 'button', onclick: loadRaces }, 'Try again')));
    return;
  }
  renderList();
}

function renderList() {
  const focused = document.activeElement?.closest?.('#race-list button')?.dataset.id;
  $('#race-list').replaceChildren(...(store.races.length ? store.races.map((r) => h('li', {},
    h('button', { type: 'button', dataset: { id: r.id }, 'aria-current': r.id === store.race?.id ? 'true' : null },
      h('span', { class: 'race-title' }, r.name),
      h('small', {}, formatDate(r.created_at, { dateStyle: 'medium', timeStyle: 'short' })))))
    : [h('li', { class: 'empty' }, 'No races yet. Name the first one above.')]));
  if (focused) $(`#race-list [data-id="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
}

async function createRace(e) {
  e.preventDefault();
  const input = $('#new-race-name');
  const name = input.value.trim();
  if (!name) return;
  e.submitter && (e.submitter.disabled = true);
  try {
    const race = await api('POST', '/races', { name });
    changes++;
    input.value = '';
    store.races = [race, ...(store.races ?? [])];
    renderList();
    await selectRace(race.id);
  } catch (error) {
    toast(`Race not created. ${error.message}`, 'error');
  } finally {
    e.submitter && (e.submitter.disabled = false);
  }
}

/** `step` pins a panel (from the address bar); otherwise the step that needs work opens. */
export async function selectRace(id, step) {
  const find = () => store.races?.find((r) => r.id === id);
  // A link can point at a race made on another device since the list was loaded.
  if (!find()) await refreshRaces();
  const race = find();
  if (!race) return;
  if (race.id === store.race?.id) {
    $('#shell').dataset.view = 'race';
    return;
  }
  if (store.calibrationDirty) {
    const leave = await confirmDialog({
      title: 'Leave without saving?',
      body: `The calibration of ${store.race.name} has changes that aren’t saved.`,
      action: 'Discard changes',
      danger: true,
    });
    if (!leave) return;
  }
  store.session?.abort.abort();
  const session = { id, abort: new AbortController() };
  store.session = session;
  store.race = { ...race };
  store.step = null;
  store.stepPinned = STEPS.includes(step) && step !== 'create';
  $('#shell').dataset.view = 'race';
  $('#welcome').hidden = true;
  $('#race').hidden = false;
  $('#show-races').hidden = false;
  $('#race-name').textContent = race.name;
  document.title = `${race.name} · Finishline`;
  toggleRename(false);
  for (const panel of document.querySelectorAll('.panel')) panel.hidden = true;
  renderList();
  emit('select');
  window.scrollTo(0, 0);
  $('#race-name').focus({ preventScroll: true });
  await Promise.all([loadArrivals(), loadRace()]);
  if (session !== store.session || store.step) return;
  goTo(store.stepPinned ? step : nextStep());
}

/** The list this race was picked from may be old: get its video and calibration as they are now. */
async function loadRace() {
  const before = changes;
  try {
    const race = await raceApi('GET', '');
    // An upload finished meanwhile: its path is the newer one.
    if (before !== changes) race.video_path = store.race.video_path;
    Object.assign(store.race, race);
    showName(race.name);
    emit('race');
    if (!store.calibrationDirty) showCalibration(race);
    loadFrame(0);
  } catch (error) {
    if (isStale(error)) return;
    if (error.status === 404) emit('gone');
    else toast(`Couldn’t load the race. ${error.message}`, 'error');
  }
}

function deselect() {
  store.session?.abort.abort();
  store.session = null;
  store.race = null;
  store.calibrationDirty = false;
  store.selectedId = null;
  store.step = null;
  $('#race').hidden = true;
  $('#welcome').hidden = false;
  $('#show-races').hidden = true;
  showList();
  document.title = 'Finishline';
  history.replaceState(null, '', location.pathname + location.search);
  emit('select');
}

function toggleRename(open) {
  $('#rename-form').hidden = !open;
  $('#race-name').hidden = open;
  $('.race-actions').hidden = open;
  if (open) {
    $('#rename-input').value = store.race.name;
    $('#rename-input').select();
  }
}

async function renameRace(e) {
  e.preventDefault();
  const name = $('#rename-input').value.trim();
  const { id } = store.race;
  if (!name) return;
  try {
    const { name: saved } = await api('PATCH', racePath(id), { name });
    changes++;
    const listed = store.races.find((r) => r.id === id);
    if (listed) listed.name = saved;
    renderList();
    if (store.race?.id !== id) return;
    showName(saved);
    toggleRename(false);
    $('#rename').focus();
  } catch (error) {
    toast(`Not renamed. ${error.message}`, 'error');
  }
}

async function deleteRace() {
  const { id, name } = store.race;
  const sure = await confirmDialog({
    title: `Delete ${name}?`,
    body: 'Its riders, pictures and uploaded video are removed from the server. This can’t be undone.',
    action: 'Delete race',
    danger: true,
  });
  if (!sure) return;
  const button = $('#delete-race');
  button.disabled = true;
  try {
    await api('DELETE', racePath(id));
    changes++;
    forget(id);
    store.races = store.races.filter((r) => r.id !== id);
    if (store.race?.id === id) deselect();
    renderList();
    toast('Race deleted', 'success');
  } catch (error) {
    toast(`Not deleted. ${error.message}`, 'error');
  } finally {
    button.disabled = false;
  }
}
