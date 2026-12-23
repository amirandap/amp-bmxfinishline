// Live updates: a WebSocket with backoff, and polling only while it is down.

import { API_BASE, isStale, raceApi, racePath } from './api.js';
import { arrivalPushed, loadArrivals } from './board.js';
import { $ } from './dom.js';
import { applyError, applyStatus } from './process.js';
import { arrivalFromMessage, reconnectDelay } from './results.js';
import { emit, on, store } from './store.js';

const PING_MS = 25_000;
const SILENCE_MS = 65_000;
const POLL_MS = 2_000;
const RACE_GONE = 4404;

let socket = null;
let attempt = 0;
let retryTimer;
let pollTimer = null;
let pingTimer;
let lastMessageAt = 0;
let polledFound = null;

export function setupLive() {
  on('select', () => {
    disconnect();
    attempt = 0;
    if (store.session) connect();
    else showConnection('');
  });
  // Phones drop the socket when locked: reconnect at once instead of waiting out the backoff.
  const wake = () => {
    if (!store.session || document.hidden || socket?.readyState === WebSocket.OPEN) return;
    attempt = 0;
    connect();
  };
  document.addEventListener('visibilitychange', wake);
  window.addEventListener('online', wake);
}

function socketUrl(raceId) {
  const url = new URL(API_BASE + racePath(raceId, '/ws/log'), location.href);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url;
}

function connect() {
  closeSocket();
  const { id } = store.session;
  const ws = new WebSocket(socketUrl(id));
  socket = ws;
  let settled = false;
  const reconnecting = attempt > 0;

  ws.addEventListener('open', () => {
    if (ws !== socket) return;
    attempt = 0;
    lastMessageAt = Date.now();
    stopPolling();
    showConnection('live');
    // Whatever happened while we were away was not pushed to us.
    if (reconnecting) loadArrivals();
    pingTimer = setInterval(() => {
      if (Date.now() - lastMessageAt > SILENCE_MS) lost();
      else if (ws.readyState === WebSocket.OPEN) ws.send('ping');
    }, PING_MS);
  });

  ws.addEventListener('message', (e) => {
    if (ws !== socket) return;
    lastMessageAt = Date.now();
    let message;
    try {
      message = JSON.parse(e.data);
    } catch {
      return; // "pong"
    }
    if (message.type === 'status') {
      const { type, ...status } = message;
      applyStatus(status);
    } else if (message.type === 'arrival') {
      const arrival = arrivalFromMessage(message, id);
      if (arrival) arrivalPushed(arrival);
    } else if (message.type === 'error') {
      applyError(message.message);
    }
  });

  // Every handler checks `ws !== socket`: once we have moved on, an old socket is silent.
  function lost(event) {
    if (settled || ws !== socket) return;
    settled = true;
    closeSocket();
    if (event?.code === RACE_GONE) {
      disconnect();
      emit('gone');
      return;
    }
    // Polling carries on through failed attempts; it only stops once a socket is open.
    if (!pollTimer) {
      showConnection('retrying');
      pollTimer = setInterval(poll, POLL_MS);
      poll();
    }
    retryTimer = setTimeout(connect, reconnectDelay(attempt++));
  }
  ws.addEventListener('close', lost);
}

function closeSocket() {
  const ws = socket;
  socket = null;
  clearTimeout(retryTimer);
  clearInterval(pingTimer);
  ws?.close();
}

function stopPolling() {
  clearInterval(pollTimer);
  pollTimer = null;
  polledFound = null;
}

function disconnect() {
  closeSocket();
  stopPolling();
}

async function poll() {
  if (document.hidden) return;
  try {
    const status = await raceApi('GET', '/process/status');
    if (socket?.readyState === WebSocket.OPEN) return;
    applyStatus(status);
    if (status.arrivals_detected !== polledFound) {
      polledFound = status.arrivals_detected;
      loadArrivals();
    }
    showConnection('polling');
  } catch (error) {
    if (!isStale(error)) showConnection('offline');
  }
}

function showConnection(state) {
  const el = $('#connection');
  el.hidden = !state;
  el.dataset.state = state;
  el.textContent = { live: 'Live', retrying: 'Reconnecting…', polling: 'Slow updates', offline: 'Server unreachable' }[state] ?? '';
}
