// Export step, and the activity log under the finish order.

import { isStale, mediaUrl, raceApi, racePath } from './api.js';
import { setFilter } from './board.js';
import { $, h } from './dom.js';
import { formatDate, formatGap, formatTime, plural } from './format.js';
import { startReview } from './inspector.js';
import { duplicateBibs, needsReview } from './results.js';
import { goTo } from './steps.js';
import { on, store } from './store.js';

export function setupResults() {
  on('select arrivals', render);
  const log = $('#activity');
  log.addEventListener('toggle', loadActivity);
  on('select', () => {
    log.open = false;
    $('#activity-list').replaceChildren();
  });
  let timer;
  on('arrivals', () => {
    clearTimeout(timer);
    if (log.open) timer = setTimeout(loadActivity, 600);
  });
}

function render() {
  if (!store.race) return;
  const { arrivals } = store;
  $('#export-csv').href = mediaUrl(racePath(store.race.id, '/export.csv'));
  $('#export-json').href = mediaUrl(racePath(store.race.id, '/export.json'));
  $('#export-json').download = `${store.race.name} results.json`;
  $('#export-actions').hidden = $('#results').hidden = !arrivals.length;

  const checks = [];
  const add = (ok, text, action) => checks.push(h('li', { class: ok ? 'ok' : 'todo' }, h('span', {}, text), action));
  const toReview = (label, fn) => h('button', { type: 'button', onclick: fn }, label);
  if (!arrivals.length) {
    add(false, 'There are no riders to export yet.', toReview('Go to processing', () => goTo('process', { focus: true })));
  } else {
    const review = arrivals.filter(needsReview).length;
    if (review) {
      add(false, `${plural(review, 'rider still needs', 'riders still need')} a check.`, toReview('Review now', () => {
        goTo('review');
        setFilter('review');
        startReview();
      }));
    } else add(true, 'Every rider is checked.');
    for (const { bib, positions } of duplicateBibs(arrivals)) {
      add(false, `Plate ${bib} is in the results more than once: positions ${positions.join(', ')}.`,
        toReview('Fix it', () => goTo('review', { focus: true })));
    }
    const unread = arrivals.filter((a) => !a.bib && !needsReview(a)).length;
    if (unread) add(false, `${plural(unread, 'confirmed rider has', 'confirmed riders have')} no plate number.`);
  }
  $('#export-checks').replaceChildren(...checks);
  $('#results tbody').replaceChildren(...arrivals.map((a, i) => h('tr', {},
    h('td', { class: 'num' }, String(i + 1)),
    h('td', { class: 'num' }, a.bib || '–'),
    h('td', { class: 'num' }, formatTime(a.timestamp_ms)),
    h('td', { class: 'num' }, i ? formatGap(a.timestamp_ms, arrivals[0].timestamp_ms) : ''))));
}

// ── Activity log ────────────────────────────────────────────────────

const plate = (bib) => (bib ? `plate ${bib}` : 'no plate');

function describe({ action, detail }) {
  const d = detail ?? {};
  switch (action) {
    case 'patch_arrival':
      if ('bib_new' in d && (d.bib_old || '') !== (d.bib_new || '')) return `Changed ${plate(d.bib_old)} to ${plate(d.bib_new)}`;
      if (d.status_new === 'MANUAL_OK') return `Confirmed ${d.bib_new ? plate(d.bib_new) : 'a rider'}`;
      return d.status_new === 'NEEDS_REVIEW' ? 'Marked a rider to check again' : 'Edited a rider';
    case 'reorder': return 'Changed the finish order';
    case 'merge': return `Merged a duplicate into ${plate(d.bib)}`;
    case 'delete_arrival': return `Deleted ${d.bib ? plate(d.bib) : 'a rider'}${d.position ? `, position ${d.position}` : ''}`;
    case 'create_arrival': return `Added ${d.bib ? plate(d.bib) : 'a rider'} by hand at ${formatTime(d.timestamp_ms)}`;
    case 'create_race': return 'Created the race';
    case 'rename_race': return `Renamed the race from “${d.name_old}” to “${d.name_new}”`;
    case 'upload_video': return `Uploaded ${d.filename ?? 'a video'}`;
    case 'set_calibration': return 'Saved the calibration';
    case 'process_start': return 'Started processing';
    case 'clear_arrivals': return `Replaced ${plural(d.arrivals_deleted ?? 0, 'automatic result')} of the previous run`;
    case 'process_stop': return 'Stopped processing';
    default: {
      const text = String(action).replaceAll('_', ' ');
      return text[0].toUpperCase() + text.slice(1);
    }
  }
}

async function loadActivity() {
  if (!$('#activity').open || !store.race) return;
  const list = $('#activity-list');
  try {
    const all = await raceApi('GET', '/audit?limit=200');
    // Stored examples follow every confirmed plate; listing both would only be noise.
    const entries = all.filter((entry) => entry.action !== 'feedback');
    list.replaceChildren(...(entries.length ? entries.map((entry) => h('li', {},
      h('time', { class: 'num', datetime: entry.created_at }, formatDate(entry.created_at, { dateStyle: 'short', timeStyle: 'medium' })),
      h('span', {}, describe(entry)))) : [h('li', { class: 'hint' }, 'Nothing has been changed by hand yet.')]));
  } catch (error) {
    if (!isStale(error)) list.replaceChildren(h('li', { class: 'hint' }, `Couldn’t load the log. ${error.message}`));
  }
}
