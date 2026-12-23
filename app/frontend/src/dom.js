// DOM helpers. The UI is built only with these: text always goes in as text nodes,
// never as HTML, so a race name or bib can't inject markup.

export const $ = (selector, root = document) => root.querySelector(selector);

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key === 'dataset') Object.assign(el.dataset, value);
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key in el && typeof value !== 'string') el[key] = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

const ICONS = {
  up: 'M12 19V5m-6 6 6-6 6 6',
  down: 'M12 5v14m6-6-6 6-6-6',
  left: 'm15 5-7 7 7 7',
  right: 'm9 5 7 7-7 7',
  close: 'M6 6l12 12M18 6 6 18',
  grip: 'M9 6h.01M15 6h.01M9 12h.01M15 12h.01M9 18h.01M15 18h.01',
  check: 'm5 12.5 4.5 4.5L19 7.5',
  pencil: 'M4 20h4L19 9l-4-4L4 16v4Zm9-13 4 4',
  expand: 'M9 4H4v5M15 4h5v5M9 20H4v-5M15 20h5v-5',
};

export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', ICONS[name]);
  svg.append(path);
  return svg;
}

export function toast(message, kind = 'info') {
  const region = $('#toasts');
  const el = h('div', { class: `toast toast-${kind}` }, message);
  // A modal dialog sits in the top layer, above everything: the toast has to join it.
  const modal = [...document.querySelectorAll('dialog:modal')].at(-1);
  (modal ?? document.body).append(region);
  region.append(el);
  setTimeout(() => el.remove(), kind === 'error' ? 7000 : 3500);
}

/** Show a modal dialog; resolves with the return value ("cancel" or "" when dismissed). */
export function openDialog(dialog) {
  dialog.returnValue = '';
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener('close', () => resolve(dialog.returnValue), { once: true });
  });
}

/** Promise-based replacement for confirm(). */
export async function confirmDialog({ title, body, action, danger = false }) {
  const dialog = $('#confirm-dialog');
  $('h2', dialog).textContent = title;
  $('p', dialog).textContent = body;
  const button = $('button[value="ok"]', dialog);
  button.textContent = action;
  button.classList.toggle('danger', danger);
  button.classList.toggle('primary', !danger);
  return (await openDialog(dialog)) === 'ok';
}
