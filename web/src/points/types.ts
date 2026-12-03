// ---- What export_points.py writes to data/points/ ----

/** One arXiv field (or archive) that gets its own colour; the last entry is always "other". */
export interface Field {
  code: string;
  name: string;
  papers: number;
}

/** A finer arXiv category sitting under one field, e.g. cs.LG under cs. */
export interface Category {
  code: string;
  name: string;
  /** Index into meta.fields of the field this category belongs to. */
  field: number;
  papers: number;
}

export interface ColumnInfo {
  name: 'x' | 'y' | 'influence' | 'cluster' | 'year' | 'field' | 'category';
  type: 'float32' | 'int16' | 'uint16' | 'uint8';
  offset: number;
}

export interface PointCluster {
  id: number;
  title: string;
  size: number;
  x: number;
  y: number;
  /** Index into meta.fields of the cluster's most common field. */
  field: number;
}

export interface PointsMeta {
  count: number;
  columns: ColumnInfo[];
  noisePapers: number;
  yearMin: number;
  yearMax: number;
  /** The biggest fields, then a final "other" entry. */
  fields: Field[];
  /** Every arXiv category, each pointing at its field. Drives the filter tree. */
  categories: Category[];
  clusters: PointCluster[];
  source: string;
}

/** One value per paper, indexed by paper index `i`. */
export interface PointData {
  meta: PointsMeta;
  x: Float32Array;
  y: Float32Array;
  influence: Float32Array;
  /** -1 = noise. */
  cluster: Int16Array;
  /** Whole year; 0 = unknown. */
  year: Uint16Array;
  field: Uint8Array;
  /** Index into meta.categories. */
  category: Uint8Array;
  /** Bytes downloaded and time taken, for the HUD. */
  bytes: number;
  loadMs: number;
}
