// HTTP access to the backend, and the "is this answer still wanted?" guard.

import { formatBytes } from './format.js';
import { store } from './store.js';

export const API_BASE = (import.meta.env?.VITE_API_BASE ?? '').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

/** Thrown when the user moved on to another race before the answer arrived. */
export class StaleError extends Error {}

export const isStale = (error) => error instanceof StaleError || error?.name === 'AbortError';

function errorMessage(data, status) {
  const { detail } = data ?? {};
  if (typeof detail === 'string') return detail;
  // FastAPI validation errors are a list of {loc, msg}.
  if (Array.isArray(detail)) {
    return detail.map((d) => [d.loc?.slice(1).join('.'), d.msg].filter(Boolean).join(': ')).join('; ');
  }
  return `The server answered with an error (${status}).`;
}

async function send(method, path, { body, signal } = {}) {
  let res;
  try {
    res = await fetch(API_BASE + path, {
      method,
      signal,
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new ApiError('Can’t reach the server. Is it still running?', 0);
  }
  if (!res.ok) throw new ApiError(errorMessage(await res.json().catch(() => null), res.status), res.status);
  return res;
}

export async function api(method, path, body) {
  const res = await send(method, path, { body });
  return res.status === 204 ? null : res.json();
}

export const racePath = (id, suffix = '') => `/races/${encodeURIComponent(id)}${suffix}`;
export const arrivalPath = (a, suffix = '') =>
  racePath(a.race_id, `/arrivals/${encodeURIComponent(a.id)}${suffix}`);
export const mediaUrl = (path) => API_BASE + path;

/**
 * Call an endpoint of the selected race. If another race is selected before the answer
 * arrives this rejects with StaleError, so a late answer can never be shown on it.
 * Reads are aborted; writes still complete on the server.
 */
export async function raceApi(method, suffix, body, { raw = false } = {}) {
  const { session } = store;
  if (!session) throw new StaleError();
  const signal = method === 'GET' ? session.abort.signal : undefined;
  const alive = () => {
    if (store.session !== session) throw new StaleError();
  };
  try {
    const res = await send(method, racePath(session.id, suffix), { body, signal });
    const data = raw || res.status === 204 ? res : await res.json();
    alive();
    return data;
  } catch (error) {
    alive();
    throw error;
  }
}

/** Upload with progress, which fetch() can't report. Returns {promise, cancel}. */
export function uploadVideo(raceId, file, onProgress) {
  const xhr = new XMLHttpRequest();
  const promise = new Promise((resolve, reject) => {
    xhr.open('POST', API_BASE + racePath(raceId, '/upload'));
    xhr.responseType = 'json';
    xhr.upload.addEventListener('progress', (e) => e.lengthComputable && onProgress(e.loaded, e.total));
    xhr.addEventListener('load', () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else if (xhr.status === 413 && !xhr.response?.detail) reject(new ApiError('The file is over the server’s size limit.', 413));
      else reject(new ApiError(errorMessage(xhr.response, xhr.status), xhr.status));
    });
    // A server that refuses a big file may hang up before its "413" gets through.
    xhr.addEventListener('error', () => reject(new ApiError(
      `The connection dropped during the upload. The file (${formatBytes(file.size)}) may be over the server’s size limit; if not, check the network and try again.`, 0)));
    xhr.addEventListener('abort', () => reject(new ApiError('Upload cancelled.', 0)));
    const form = new FormData();
    form.append('file', file);
    xhr.send(form);
  });
  return { promise, cancel: () => xhr.abort() };
}

export async function uploadPhotos(raceId, files) {
  const form = new FormData();
  for (const file of files) form.append('files', file);
  let res;
  try {
    res = await fetch(API_BASE + racePath(raceId, '/photos'), { method: 'POST', body: form });
  } catch {
    throw new ApiError('The upload didn’t get through. The photos may be over the server’s size limit.', 0);
  }
  if (!res.ok) throw new ApiError(errorMessage(await res.json().catch(() => null), res.status), res.status);
  return res.json();
}
