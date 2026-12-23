// Calibration geometry. Every coordinate here is in SOURCE VIDEO pixels.

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** `size` is the frame the shapes were drawn on, or null when nobody recorded it. */
export const emptyShapes = () => ({ line: null, roi: [], zone: [], size: null });

export const cloneShapes = (s) => ({
  line: s.line && s.line.map((p) => ({ ...p })),
  roi: s.roi.map((p) => ({ ...p })),
  zone: s.zone.map((p) => ({ ...p })),
  size: s.size ?? null,
});

/** Map a pointer position to source pixels, clamped to the frame. */
export function clientToSource(client, rect, source) {
  return {
    x: clamp(((client.x - rect.left) / rect.width) * source.width, 0, source.width),
    y: clamp(((client.y - rect.top) / rect.height) * source.height, 0, source.height),
  };
}

const toPoints = (list) =>
  Array.isArray(list) ? list.map(([x, y]) => ({ x: Number(x), y: Number(y) })) : [];

export function shapesFromApi(calibration) {
  const line = toPoints(calibration?.finish_line);
  const [width, height] = calibration?.calibration_size ?? [];
  return {
    line: line.length === 2 ? line : null,
    roi: toPoints(calibration?.roi_polygon),
    zone: toPoints(calibration?.reading_zone),
    size: width && height ? { width, height } : null,
  };
}

export function shapesToApi(shapes) {
  const pairs = (points) => points.map((p) => [Math.round(p.x), Math.round(p.y)]);
  return {
    finish_line: shapes.line ? pairs(shapes.line) : null,
    roi_polygon: shapes.roi.length >= 3 ? pairs(shapes.roi) : null,
    reading_zone: shapes.zone.length >= 3 ? pairs(shapes.zone) : null,
  };
}

/** Read hand-edited JSON. Throws an Error with a message for the user. */
export function shapesFromJson(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('That is not valid JSON.');
  }
  const isPoint = (p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const check = (key, valid, hint) => {
    if (data?.[key] == null) return;
    if (!Array.isArray(data[key]) || !data[key].every(isPoint) || !valid(data[key].length)) {
      throw new Error(`${key} must be ${hint}.`);
    }
  };
  check('finish_line', (n) => n === 2, 'two [x, y] points');
  check('roi_polygon', (n) => n >= 3, 'at least three [x, y] points');
  check('reading_zone', (n) => n >= 3, 'at least three [x, y] points');
  return shapesFromApi(data);
}

/** What is still missing before the shapes can be saved, or null. */
export function missingShapes(shapes) {
  const hasLine = shapes.line && distance(...shapes.line) >= 2;
  const hasRoi = shapes.roi.length >= 3;
  if (!hasLine && !hasRoi) return 'Draw the finish line and the track area before saving.';
  if (!hasLine) return 'Draw the finish line before saving.';
  if (!hasRoi) return 'Draw the track area before saving, or use “Whole frame”.';
  return null;
}

export const fullFrame = ({ width, height }) => [
  { x: 0, y: 0 },
  { x: width, y: 0 },
  { x: width, y: height },
  { x: 0, y: height },
];

export const defaultShapes = (size) => ({
  line: [
    { x: Math.floor(size.width / 2), y: 0 },
    { x: Math.floor(size.width / 2), y: size.height },
  ],
  roi: fullFrame(size),
  zone: [],
  size: { width: size.width, height: size.height },
});

/**
 * New races are created with a placeholder calibration (centre line + whole frame).
 * Returns the frame size it was made for, or null when someone has really calibrated.
 */
export function placeholderSize(shapes) {
  if (!shapes.line || shapes.roi.length !== 4 || shapes.zone.length) return null;
  const size = { width: shapes.roi[2].x, height: shapes.roi[2].y };
  const same = JSON.stringify(shapesToApi(shapes)) === JSON.stringify(shapesToApi(defaultShapes(size)));
  return same ? size : null;
}

export const sameSize = (a, b) => a.width === b.width && a.height === b.height;

/** Same picture at another resolution? Tolerates the rounding of odd sizes. */
export const sameAspect = (a, b) => Math.abs(a.width / a.height - b.width / b.height) < 0.02;

/** Were these shapes drawn on a frame of another size? */
export const isOtherSize = (shapes, frame) => Boolean(shapes.size) && !sameSize(shapes.size, frame);

/** Bring shapes over to a frame of another size. */
export function scaleShapes(shapes, { width, height }) {
  const scale = (points) => points.map((p) => ({
    x: clamp((p.x * width) / shapes.size.width, 0, width),
    y: clamp((p.y * height) / shapes.size.height, 0, height),
  }));
  return {
    line: shapes.line && scale(shapes.line),
    roi: scale(shapes.roi),
    zone: scale(shapes.zone),
    size: { width, height },
  };
}

export const isOutside = (shapes, { width, height }) =>
  [...(shapes.line ?? []), ...shapes.roi, ...shapes.zone].some(
    (p) => p.x < 0 || p.y < 0 || p.x > width + 1 || p.y > height + 1,
  );

export const sameShapes = (a, b) =>
  JSON.stringify(shapesToApi(a)) === JSON.stringify(shapesToApi(b));

/** All draggable points, the finish line first so it wins when handles overlap. */
export function handles(shapes) {
  return [
    ...(shapes.line ?? []).map((_, index) => ({ shape: 'line', index })),
    ...shapes.zone.map((_, index) => ({ shape: 'zone', index })),
    ...shapes.roi.map((_, index) => ({ shape: 'roi', index })),
  ];
}

export function nearestHandle(shapes, point, radius) {
  let best = null;
  let bestDistance = radius;
  for (const handle of handles(shapes)) {
    const d = distance(shapes[handle.shape][handle.index], point);
    if (d < bestDistance) {
      best = handle;
      bestDistance = d;
    }
  }
  return best;
}
