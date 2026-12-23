// Race list, creating, selecting, renaming, deleting.

import { api, racePath } from './api.js';
import { loadArrivals } from './board.js';
import { $, confirmDialog, h, toast } from './dom.js';
import { formatDate } from './format.js';
import { forget } from './memory.js';
import { STEPS } from './results.js';
import { goTo, nextStep } from './steps.js';
import { emit, on, store } from './store.js';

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
  on('create', focusCreate);
  on('gone', async () => {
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
  $('#race-list').replaceChildren(...(store.races.length ? store.races.map((r) => h('li', {},
    h('button', { type: 'button', dataset: { id: r.id }, 'aria-current': r.id === store.race?.id ? 'true' : null },
      h('span', { class: 'race-title' }, r.name),
      h('small', {}, formatDate(r.created_at, { dateStyle: 'medium', timeStyle: 'short' })))))
    : [h('li', { class: 'empty' }, 'No races yet. Name the first one above.')]));
}

async function createRace(e) {
  e.preventDefault();
  const input = $('#new-race-name');
  const name = input.value.trim();
  if (!name) return;
  e.submitter && (e.submitter.disabled = true);
  try {
    const race = await api('POST', '/races', { name });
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
  const race = store.races?.find((r) => r.id === id);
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
  await loadArrivals();
  if (session !== store.session || store.step) return;
  goTo(store.stepPinned ? step : nextStep());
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
    const listed = store.races.find((r) => r.id === id);
    if (listed) listed.name = saved;
    renderList();
    if (store.race?.id !== id) return;
    store.race.name = saved;
    $('#race-name').textContent = saved;
    document.title = `${saved} · Finishline`;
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
