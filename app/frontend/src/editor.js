// Canvas editor for the finish line, track area and plate zone.
//
// Shapes always live in source-video pixels. The canvas is sized to the screen and only
// the drawing is scaled, so what gets saved doesn't depend on how large the frame is shown.

import {
  clamp, clientToSource, cloneShapes, distance, emptyShapes, handles, nearestHandle,
} from './geometry.js';

const COLORS = { line: '#ffd60a', roi: '#ffffff', zone: '#5ac8fa' };
const LABELS = { line: 'FINISH', roi: 'TRACK AREA', zone: 'PLATE ZONE' };
const CASING = 'rgba(0,0,0,.65)';
const DRAG_THRESHOLD = 8;
const DOUBLE_TAP_MS = 450;

export class CalibrationEditor {
  /** callbacks: onChange(shapes), onTool(tool, draftLength) */
  constructor(canvas, { onChange, onTool }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onChange = onChange;
    this.onTool = onTool;
    this.image = null;
    this.source = { width: 1280, height: 720 };
    this.shapes = emptyShapes();
    this.history = [];
    this.tool = null;
    this.draft = [];
    this.cursor = null;
    this.drag = null;
    this.selected = null;
    this.pointerId = null;
    this.lastVertexAt = 0;

    canvas.addEventListener('pointerdown', (e) => this.#down(e));
    canvas.addEventListener('pointermove', (e) => this.#move(e));
    canvas.addEventListener('pointerup', (e) => this.#up(e));
    canvas.addEventListener('pointercancel', () => this.#cancelGesture());
    canvas.addEventListener('pointerleave', () => {
      if (this.pointerId === null && !this.draft.length) this.cursor = null;
      this.draw();
    });
    canvas.addEventListener('keydown', (e) => this.#key(e));
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  // ── State from outside ────────────────────────────────────────────

  setFrame(image, size) {
    this.image = image;
    this.source = size;
    this.canvas.style.setProperty('--ratio', size.width / size.height);
    this.draw();
  }

  /** Changes whenever someone draws, picks a tool or undoes, so late results can be dropped. */
  get fingerprint() {
    return JSON.stringify([this.shapes, this.tool, this.draft, this.drag !== null]);
  }

  /** Replace everything, e.g. for another race. Clears undo. */
  load(shapes) {
    this.shapes = cloneShapes(shapes);
    this.history = [];
    this.selected = null;
    this.setTool(null);
  }

  /** Replace the shapes as one undoable edit. */
  apply(shapes) {
    this.#remember();
    this.shapes = cloneShapes(shapes);
    this.selected = null;
    this.setTool(null);
    this.#changed();
  }

  setTool(tool) {
    this.tool = tool;
    this.draft = [];
    this.drag = null;
    this.pointerId = null;
    this.canvas.dataset.tool = tool ?? '';
    this.#toolChanged();
  }

  get canUndo() {
    return this.draft.length > 0 || this.history.length > 0;
  }

  undo() {
    if (this.draft.length) {
      this.draft.pop();
      this.#toolChanged();
      return;
    }
    if (!this.history.length) return;
    this.shapes = this.history.pop();
    this.selected = null;
    this.#changed();
  }

  /** Escape: first drop the half-drawn shape, then the tool. Returns whether it did anything. */
  cancel() {
    if (this.drag) this.#cancelGesture();
    else if (this.draft.length) this.setTool(this.tool);
    else if (this.tool) this.setTool(null);
    else return false;
    return true;
  }

  finishPolygon() {
    if (this.tool === 'line' || this.draft.length < 3) return false;
    this.#remember();
    this.shapes[this.tool] = this.draft;
    this.setTool(null);
    this.#changed();
    return true;
  }

  #remember() {
    this.history.push(cloneShapes(this.shapes));
    if (this.history.length > 50) this.history.shift();
  }

  #changed() {
    this.draw();
    this.onChange(this.shapes);
  }

  #toolChanged() {
    this.draw();
    this.onTool(this.tool, this.draft.length);
  }

  // ── Pointer input ─────────────────────────────────────────────────

  /** Source pixels per CSS pixel. */
  get #unit() {
    return this.source.width / (this.canvas.getBoundingClientRect().width || this.source.width);
  }

  #point(e) {
    return clientToSource({ x: e.clientX, y: e.clientY }, this.canvas.getBoundingClientRect(), this.source);
  }

  #reach(e) {
    return (e.pointerType === 'touch' ? 26 : 12) * this.#unit;
  }

  #down(e) {
    if (e.button !== 0 || this.pointerId !== null) return;
    this.pointerId = e.pointerId;
    this.canvas.setPointerCapture(e.pointerId);
    this.cursor = this.#point(e);

    if (!this.tool) {
      const handle = nearestHandle(this.shapes, this.cursor, this.#reach(e));
      this.selected = handle;
      if (handle) {
        const at = this.shapes[handle.shape][handle.index];
        this.drag = {
          handle,
          before: cloneShapes(this.shapes),
          // Keep the grab offset, so touching a handle doesn't make it jump.
          offset: { x: at.x - this.cursor.x, y: at.y - this.cursor.y },
          start: this.cursor,
          moved: false,
        };
      }
    } else if (this.tool === 'line' && !this.draft.length) {
      this.draft = [this.cursor];
    }
    this.draw();
  }

  #move(e) {
    if (this.pointerId !== null && e.pointerId !== this.pointerId) return;
    this.cursor = this.#point(e);
    const { drag } = this;
    if (drag) {
      if (!drag.moved && distance(drag.start, this.cursor) < 2 * this.#unit) return;
      drag.moved = true;
      this.shapes[drag.handle.shape][drag.handle.index] = {
        x: clamp(this.cursor.x + drag.offset.x, 0, this.source.width),
        y: clamp(this.cursor.y + drag.offset.y, 0, this.source.height),
      };
    } else if (!this.tool) {
      this.canvas.dataset.hover = nearestHandle(this.shapes, this.cursor, this.#reach(e)) ? 'handle' : '';
    }
    this.draw();
  }

  #up(e) {
    if (e.pointerId !== this.pointerId) return;
    this.pointerId = null;
    const point = this.#point(e);
    if (this.drag) {
      const { moved, before } = this.drag;
      this.drag = null;
      if (moved) {
        this.history.push(before);
        this.#changed();
      }
    } else if (this.tool === 'line') {
      // A drag draws the line in one go; a tap sets one end and waits for the other.
      if (this.draft.length && distance(this.draft[0], point) > DRAG_THRESHOLD * this.#unit) {
        this.#remember();
        this.shapes.line = [this.draft[0], point];
        this.setTool(null);
        this.#changed();
      } else this.#toolChanged();
    } else if (this.tool) {
      this.#addVertex(point, e);
    }
    if (e.pointerType === 'touch') this.cursor = null;
    this.draw();
  }

  /**
   * A double-click arrives as two clicks on the same spot. The second one closes the
   * shape instead of adding a second vertex there.
   */
  #addVertex(point, e) {
    const near = (vertex) => vertex && distance(vertex, point) < this.#reach(e);
    const repeated = near(this.draft.at(-1)) && e.timeStamp - this.lastVertexAt < DOUBLE_TAP_MS;
    this.lastVertexAt = e.timeStamp;
    if (this.draft.length >= 3 && (repeated || near(this.draft[0]))) {
      this.finishPolygon();
      return;
    }
    if (repeated) return;
    this.draft.push(point);
    this.#toolChanged();
  }

  #cancelGesture() {
    this.pointerId = null;
    if (this.drag) {
      this.shapes = this.drag.before;
      this.drag = null;
    } else if (this.tool === 'line') {
      this.draft = [];
    }
    this.draw();
  }

  // ── Keyboard: arrows nudge the selected point, comma and period pick one ──

  #key(e) {
    const step = e.shiftKey ? 10 : 1;
    const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if ((e.key === ',' || e.key === '.') && !this.tool) {
      const all = handles(this.shapes);
      if (!all.length) return;
      const at = all.findIndex((x) => x.shape === this.selected?.shape && x.index === this.selected?.index);
      const next = at < 0 ? 0 : at + (e.key === '.' ? 1 : -1);
      this.selected = all[(next + all.length) % all.length];
      this.draw();
    } else if (this.selected && moves[e.key]) {
      e.preventDefault();
      // One undo step per key press, but not one per auto-repeat.
      if (!e.repeat) this.#remember();
      const point = this.shapes[this.selected.shape][this.selected.index];
      point.x = clamp(point.x + moves[e.key][0], 0, this.source.width);
      point.y = clamp(point.y + moves[e.key][1], 0, this.source.height);
      this.#changed();
    } else if (this.selected && (e.key === 'Delete' || e.key === 'Backspace')) {
      const { shape, index } = this.selected;
      if (shape === 'line' || this.shapes[shape].length <= 3) return;
      e.preventDefault();
      this.#remember();
      this.shapes[shape].splice(index, 1);
      this.selected = null;
      this.#changed();
    }
  }

  // ── Drawing ───────────────────────────────────────────────────────

  draw() {
    const { canvas, ctx, source } = this;
    const width = canvas.clientWidth;
    if (!width) return;
    const dpr = window.devicePixelRatio || 1;
    const scale = width / source.width;
    const height = source.height * scale;
    const backing = [Math.round(width * dpr), Math.round(height * dpr)];
    if (canvas.width !== backing[0] || canvas.height !== backing[1]) [canvas.width, canvas.height] = backing;

    // From here on we draw in CSS pixels; `at` converts from source pixels.
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.at = (p) => [p.x * scale, p.y * scale];
    ctx.fillStyle = '#16181b';
    ctx.fillRect(0, 0, width, height);
    if (this.image) ctx.drawImage(this.image, 0, 0, width, height);

    const { line, roi, zone } = this.shapes;
    if (roi.length >= 3 && this.tool !== 'roi') {
      // Dim what will be ignored.
      ctx.beginPath();
      ctx.rect(0, 0, width, height);
      this.#path(roi, true);
      ctx.fillStyle = 'rgba(0,0,0,.45)';
      ctx.fill('evenodd');
      this.#shape('roi', roi);
    }
    if (zone.length >= 3 && this.tool !== 'zone') this.#shape('zone', zone);
    if (line && this.tool !== 'line') this.#shape('line', line);

    if (this.draft.length) {
      const points = this.cursor ? [...this.draft, this.cursor] : this.draft;
      this.#stroke(points, COLORS[this.tool], { dash: [7, 5] });
      this.draft.forEach((p, i) =>
        this.#handle(p, COLORS[this.tool], i === 0 && this.draft.length >= 3));
    }
    if (this.image && this.cursor && this.pointerId !== null && (this.drag || this.tool)) {
      this.#loupe(this.drag ? this.shapes[this.drag.handle.shape][this.drag.handle.index] : this.cursor, width);
    }
  }

  #path(points, close) {
    points.forEach((p, i) => this.ctx[i ? 'lineTo' : 'moveTo'](...this.at(p)));
    if (close) this.ctx.closePath();
  }

  #stroke(points, color, { close = false, dash = [], width = 2.5 } = {}) {
    const { ctx } = this;
    ctx.save();
    ctx.lineJoin = 'round';
    // A dark casing keeps the line visible on any footage.
    for (const [style, extra] of [[CASING, 2.5], [color, 0]]) {
      ctx.strokeStyle = style;
      ctx.lineWidth = width + extra;
      ctx.setLineDash(extra ? [] : dash);
      ctx.beginPath();
      this.#path(points, close);
      ctx.stroke();
    }
    ctx.restore();
  }

  #shape(name, points) {
    this.#stroke(points, COLORS[name], {
      close: name !== 'line',
      dash: name === 'roi' ? [10, 6] : [],
      width: name === 'line' ? 3 : 1.75,
    });
    points.forEach((p, index) =>
      this.#handle(p, COLORS[name], this.selected?.shape === name && this.selected.index === index));

    // Label just inside the frame, next to the first point.
    const { ctx } = this;
    const [x, y] = this.at(points[0]);
    ctx.font = '600 13px "Barlow Condensed", sans-serif';
    const w = ctx.measureText(LABELS[name]).width + 10;
    const lx = clamp(x + 12, 4, this.canvas.clientWidth - w - 4);
    const ly = clamp(y + (name === 'roi' ? 12 : 34), 4, this.canvas.clientHeight - 24);
    ctx.fillStyle = COLORS[name];
    ctx.fillRect(lx, ly, w, 18);
    ctx.fillStyle = '#111';
    ctx.fillText(LABELS[name], lx + 5, ly + 13.5);
  }

  #handle(point, color, emphasised) {
    const { ctx } = this;
    ctx.beginPath();
    ctx.arc(...this.at(point), emphasised ? 9 : 6, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#111';
    ctx.stroke();
  }

  /** Magnifier in the far corner: a fingertip hides exactly the pixels that matter. */
  #loupe(point, width) {
    const { ctx } = this;
    const size = Math.min(120, width / 3);
    const left = this.at(point)[0] > width / 2 ? 8 : width - size - 8;
    const region = size / 2 / Math.max(1, (window.devicePixelRatio || 1) / 2) * Math.min(1, this.#unit);
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, 8, size, size);
    ctx.fillStyle = '#16181b';
    ctx.fill();
    ctx.clip();
    ctx.imageSmoothingEnabled = false;
    // A still picture may have another size than the video it stands in for.
    const k = this.image.width / this.source.width;
    ctx.drawImage(this.image, (point.x - region / 2) * k, (point.y - region / 2) * k, region * k, region * k, left, 8, size, size);
    ctx.restore();
    ctx.strokeStyle = '#111';
    ctx.lineWidth = 2;
    ctx.strokeRect(left, 8, size, size);
    ctx.strokeStyle = COLORS.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left + size / 2, 8);
    ctx.lineTo(left + size / 2, 8 + size);
    ctx.moveTo(left, 8 + size / 2);
    ctx.lineTo(left + size, 8 + size / 2);
    ctx.stroke();
  }
}
