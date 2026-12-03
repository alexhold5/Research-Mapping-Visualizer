import { fetchJson } from './util';
import type { ColumnInfo, PointData, PointsMeta } from './types';

export const DATA_URL = `${import.meta.env.BASE_URL}data/points/`;

const ARRAY_TYPES = {
  float32: Float32Array,
  int16: Int16Array,
  uint16: Uint16Array,
  uint8: Uint8Array,
} as const;

/**
 * The loaded data, kept for the whole visit: points.bin is ~58 MB, so coming back to the global view from the
 * Clustered View must not download and read it again. A failed load is forgotten so the next visit retries.
 */
let cached: Promise<PointData> | null = null;
export function loadPoints(): Promise<PointData> {
  cached ??= fetchPoints().catch((err) => {
    cached = null;
    throw err;
  });
  return cached;
}

/** meta.json + points.bin: one dot per paper. Each column of points.bin becomes a typed array (no copying). */
async function fetchPoints(): Promise<PointData> {
  const started = performance.now();
  const meta = await fetchJson<PointsMeta>(`${DATA_URL}meta.json`);
  const res = await fetch(`${DATA_URL}points.bin`);
  if (!res.ok) throw new Error(`points.bin: ${res.status}`);
  const buffer = await res.arrayBuffer();

  const column = <K extends ColumnInfo['name']>(name: K) => {
    const info = meta.columns.find((c) => c.name === name);
    if (!info) throw new Error(`points.bin has no "${name}" column`);
    return new ARRAY_TYPES[info.type](buffer, info.offset, meta.count);
  };

  return {
    meta,
    x: column('x') as Float32Array,
    y: column('y') as Float32Array,
    influence: column('influence') as Float32Array,
    cluster: column('cluster') as Int16Array,
    year: column('year') as Uint16Array,
    field: column('field') as Uint8Array,
    category: column('category') as Uint8Array,
    bytes: buffer.byteLength,
    loadMs: performance.now() - started,
  };
}
