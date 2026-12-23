// Steps through the burst of frames around a crossing, with zoom and the finish line on top.

import { API_BASE, arrivalPath, isStale, mediaUrl, raceApi } from './api.js';
import { h, icon } from './dom.js';
import { clamp } from './geometry.js';
import { store } from './store.js';

/** Kept between riders and views: when comparing a close finish you want the same setup. */
const view = { showLine: true };
const ZOOM = 3;

/** The crossing frame is one of the burst files, named frame_<index>_ts<ms>.jpg. */
export function crossingIndex(arrival, count) {
  const index = Number(/frame_(\d+)_/.exec(arrival.crossing_frame_path ?? '')?.[1] ?? NaN);
  return index < count ? index : null;
}

export class FramePlayer {
  /** @param {{start?: {frames: string[], index: number}, onExpand?: Function}} options */
  constructor(arrival, { start, onExpand } = {}) {
    this.arrival = arrival;
    this.crossing = start ? crossingIndex(arrival, start.frames.length) : null;
    this.frames = [];
    this.index = 0;
    this.zoom = null;
    this.img = h('img', { alt: 'Frame at the finish line', draggable: false, onload: () => this.#loaded(), onerror: () => this.#failed() });
    this.line = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.line.setAttribute('aria-hidden', 'true');
    this.pane = h('div', { class: 'pane' }, this.img, this.line);
    this.window = h('div', { class: 'player-window', onclick: (e) => this.#click(e) }, this.pane);
    this.slider = h('input', { type: 'range', min: '0', max: '0', value: '0', 'aria-label': 'Frame', oninput: () => this.show(Number(this.slider.value)) });
    this.caption = h('span', { class: 'num hint' }, 'Crossing');
    this.zoomButton = h('button', { type: 'button', 'aria-pressed': 'false', onclick: () => this.#toggleZoom() }, 'Zoom');
    this.lineButton = h('button', { type: 'button', 'aria-pressed': String(view.showLine), onclick: () => this.#toggleLine() }, 'Line');
    this.scrub = h('div', { class: 'scrub', hidden: true },
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Previous frame', onclick: () => this.step(-1) }, icon('left')),
      this.slider,
      h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Next frame', onclick: () => this.step(1) }, icon('right')));
    this.el = h('figure', { class: 'player' },
      this.window,
      this.scrub,
      h('figcaption', {}, this.caption, this.zoomButton, this.lineButton,
        onExpand && h('button', { type: 'button', class: 'icon-button', 'aria-label': 'Open full size', onclick: () => onExpand({ frames: this.frames, index: this.index }) }, icon('expand'))));
    if (start?.frames.length) this.#setFrames(start.frames, start.index);
    else this.#load();
  }

  async #load() {
    this.img.src = mediaUrl(arrivalPath(this.arrival, '/image'));
    if (!this.arrival.burst_dir && !this.arrival.has_image) return;
    try {
      const burst = await raceApi('GET', `/arrivals/${encodeURIComponent(this.arrival.id)}/burst`);
      if (!burst.frames?.length) return;
      this.crossing = crossingIndex(this.arrival, burst.frames.length);
      this.#setFrames(burst.frames.map((path) => API_BASE + path), this.crossing ?? burst.frames.length - 1, true);
    } catch (error) {
      if (!isStale(error) && error.status !== 404) this.caption.textContent = 'The other frames couldn’t be loaded';
    }
  }

  #setFrames(frames, index, keepImage = false) {
    this.frames = frames;
    this.scrub.hidden = frames.length < 2;
    this.slider.max = String(frames.length - 1);
    this.index = index;
    this.slider.value = String(index);
    if (keepImage) this.caption.textContent = `Crossing · ${frames.length} frames`;
    else this.show(index);
  }

  step(by) {
    if (this.frames.length) this.show(this.index + by);
  }

  show(index) {
    this.index = clamp(index, 0, this.frames.length - 1);
    this.slider.value = String(this.index);
    this.img.src = this.frames[this.index];
    this.caption.textContent = `Frame ${this.index + 1} of ${this.frames.length}${this.index === this.crossing ? ' · crossing' : ''}`;
    // Neighbours are fetched ahead, so stepping back and forth is instant.
    for (const near of [1, -1, 2, -2]) {
      const url = this.frames[this.index + near];
      if (url) new Image().src = url;
    }
  }

  #loaded() {
    this.window.classList.remove('failed');
    this.window.style.aspectRatio = `${this.img.naturalWidth} / ${this.img.naturalHeight}`;
    this.#drawLine();
  }

  #failed() {
    this.window.classList.add('failed');
    this.zoomButton.hidden = this.lineButton.hidden = true;
    if (!this.frames.length) this.el.replaceChildren(h('p', { class: 'hint' }, 'No picture was saved for this rider.'));
  }

  #drawLine() {
    const line = store.calibration?.finish_line;
    this.lineButton.hidden = !line;
    this.line.replaceChildren();
    if (!line || !view.showLine) return;
    this.line.setAttribute('viewBox', `0 0 ${this.img.naturalWidth} ${this.img.naturalHeight}`);
    const mark = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    const [[x1, y1], [x2, y2]] = line;
    for (const [key, value] of Object.entries({ x1, y1, x2, y2 })) mark.setAttribute(key, value);
    this.line.append(mark);
  }

  #toggleLine() {
    view.showLine = !view.showLine;
    this.lineButton.setAttribute('aria-pressed', String(view.showLine));
    this.#drawLine();
  }

  #toggleZoom(point) {
    this.zoom = this.zoom ? null : point ?? this.#riderPoint();
    this.pane.style.transformOrigin = this.zoom ? `${this.zoom.x * 100}% ${this.zoom.y * 100}%` : '';
    this.pane.style.transform = this.zoom ? `scale(${ZOOM})` : '';
    this.zoomButton.setAttribute('aria-pressed', String(Boolean(this.zoom)));
    this.window.classList.toggle('zoomed', Boolean(this.zoom));
  }

  #click(e) {
    const box = this.window.getBoundingClientRect();
    this.#toggleZoom({ x: (e.clientX - box.left) / box.width, y: (e.clientY - box.top) / box.height });
  }

  /** Zoom in on the rider when the pipeline told us where they are. */
  #riderPoint() {
    const { bbox } = this.arrival;
    if (!bbox || !this.img.naturalWidth) return { x: 0.5, y: 0.5 };
    return {
      x: clamp((bbox[0] + bbox[2]) / 2 / this.img.naturalWidth, 0, 1),
      y: clamp((bbox[1] + bbox[3]) / 2 / this.img.naturalHeight, 0, 1),
    };
  }
}
