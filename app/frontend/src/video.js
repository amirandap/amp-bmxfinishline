// Video step: upload with progress, a file already on the server, or a live stream.

import { API_BASE, api, racePath, uploadPhotos, uploadVideo } from './api.js';
import { videoChanged } from './calibration.js';
import { $, toast } from './dom.js';
import { baseName, formatBytes } from './format.js';
import { recall, remember } from './memory.js';
import { videoSaved } from './races.js';
import { applyStatus } from './process.js';
import { chosenStream } from './results.js';
import { goTo } from './steps.js';
import { emit, isActive, on, store } from './store.js';

/** Uploads keep going when another race is opened, so they are tracked per race. */
const uploads = new Map();

/** What the next run will read, or null. */
export function currentSource() {
  if (!store.race) return null;
  if (store.stream) return { type: 'rtmp', input: store.stream.url, label: store.stream.url };
  const path = store.race.video_path;
  return path ? { type: 'file', input: path, label: baseName(path) } : null;
}

export function setupVideo() {
  const input = $('#video-input');
  const zone = $('#dropzone');
  input.addEventListener('change', () => {
    if (input.files[0]) upload(input.files[0]);
    input.value = '';
  });
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('over');
    if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
  });
  setupPhotos();
  $('#upload-cancel').addEventListener('click', () => uploads.get(store.race.id)?.cancel());
  $('#source-kind').addEventListener('change', renderKind);
  $('#path-form').addEventListener('submit', useServerPath);
  $('#source-stream').addEventListener('submit', useStream);

  on('select', () => {
    if (!store.race) return;
    readStream();
    $(`#source-kind input[value="${store.stream ? 'rtmp' : 'file'}"]`).checked = true;
    if (store.stream) {
      for (const key of ['url', 'width', 'height', 'fps']) $(`#stream-${key}`).value = store.stream[key];
    }
    $('#server-path').value = '';
    renderKind();
    render();
  });
  on('race', () => {
    readStream();
    render();
  });
  on('status', render);
}

function setupPhotos() {
  const input = $('#photo-input');
  const zone = $('#photo-zone');
  input.addEventListener('change', () => {
    sendPhotos([...input.files]);
    input.value = '';
  });
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('over'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('over');
    sendPhotos([...e.dataTransfer.files]);
  });
}

/** Upload one batch and read it straight away: photos need no calibration. */
async function sendPhotos(files) {
  const { race } = store;
  if (!files.length) return;
  if (isActive(store.status.state)) {
    toast('Stop the current run before adding photos.', 'error');
    return;
  }
  const hint = $('#photo-hint');
  const usual = hint.textContent;
  hint.textContent = `Uploading ${files.length} photos…`;
  $('#photo-input').disabled = true;
  try {
    const { path } = await uploadPhotos(race.id, files);
    const status = await api('POST', racePath(race.id, '/process/start'), {
      input_type: 'photos', input: path, options: { reset: true },
    });
    if (store.race?.id !== race.id) return;
    applyStatus(status);
    goTo('process');
  } catch (error) {
    toast(`${race.name}: ${error.message}`, 'error');
  } finally {
    hint.textContent = usual;
    $('#photo-input').disabled = false;
  }
}

/** A stream is only known to this browser, so a video added since then replaces it. */
function readStream() {
  store.stream = chosenStream(recall(store.race.id), store.race.video_path);
}

function renderKind() {
  const stream = $('#source-kind input:checked').value === 'rtmp';
  $('#source-file').hidden = stream;
  $('#source-stream').hidden = !stream;
}

function render() {
  if (!store.race) return;
  const current = uploads.get(store.race.id);
  const name = baseName(store.race.video_path);
  if (name || store.stream) $('#video-extract').open = true;
  $('#video-current').hidden = !name;
  $('#video-current').textContent = name ? `On the server: ${name}` : '';
  $('#video-label').textContent = name ? 'Replace the video' : 'Choose a video';
  $('#video-label').classList.toggle('primary', !name);
  $('#dropzone').hidden = Boolean(current);
  $('#upload-progress').hidden = !current;
  if (current) {
    const { loaded, total, file } = current;
    $('#upload-name').textContent = file.name;
    $('#upload-bar').value = total ? loaded / total : 0;
    $('#upload-amount').textContent = loaded >= total && total
      ? 'Saving on the server…'
      : `${formatBytes(loaded)} of ${formatBytes(total || file.size)}`;
  }
}

async function upload(file) {
  const { race } = store;
  if (uploads.has(race.id)) return;
  if (isActive(store.status.state)) {
    toast('Stop the current run before replacing the video.', 'error');
    return;
  }
  const progress = { file, loaded: 0, total: file.size };
  uploads.set(race.id, progress);
  const { promise, cancel } = uploadVideo(race.id, file, (loaded, total) => {
    Object.assign(progress, { loaded, total });
    render();
  });
  progress.cancel = cancel;
  render();
  try {
    const { path } = await promise;
    remember(race.id, { stream: null });
    videoSaved(race.id, path);
    if (store.race?.id === race.id) await sourceChosen();
    toast(store.race?.id === race.id ? 'Video uploaded' : `Video uploaded for ${race.name}`, 'success');
  } catch (error) {
    toast(`${race.name}: ${error.message}`, 'error');
  } finally {
    uploads.delete(race.id);
    render();
  }
}

async function sourceChosen() {
  if (!store.race) return;
  emit('race');
  goTo('calibrate');
  await videoChanged();
}

async function useServerPath(e) {
  e.preventDefault();
  const path = $('#server-path').value.trim();
  const { race } = store;
  const button = e.submitter;
  button.disabled = true;
  try {
    // Reading a frame is the cheapest way to find out whether the server can open it.
    const res = await fetch(`${API_BASE}${racePath(race.id)}/frame?t_ms=0&path=${encodeURIComponent(path)}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? 'The server can’t open that file.');
    const { video_path: saved } = await api('PATCH', racePath(race.id), { video_path: path });
    remember(race.id, { stream: null });
    videoSaved(race.id, saved);
    if (store.race?.id === race.id) await sourceChosen();
  } catch (error) {
    toast(store.race?.id === race.id ? error.message : `${race.name}: ${error.message}`, 'error');
  } finally {
    button.disabled = false;
  }
}

async function useStream(e) {
  e.preventDefault();
  const url = $('#stream-url').value.trim();
  if (!/^(rtmps?|rtsp|srt|https?):\/\/\S+$/i.test(url)) {
    toast('The address must start with rtmp://, rtsp://, srt:// or https://', 'error');
    return;
  }
  const stream = { url };
  for (const key of ['width', 'height', 'fps']) stream[key] = Number($(`#stream-${key}`).value);
  remember(store.race.id, { stream, streamInsteadOf: store.race.video_path ?? null });
  await sourceChosen();
}

/** Re-read the race after a run started: the server may have changed its video path. */
export async function refreshRace() {
  const { race } = store;
  try {
    const fresh = await api('GET', racePath(race.id));
    if (store.race?.id === race.id) Object.assign(store.race, fresh);
  } catch {
    /* not important enough to interrupt a run */
  }
}
