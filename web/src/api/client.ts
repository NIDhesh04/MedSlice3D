import {
  IsosurfacePayload,
  MaskPayload,
  Plane,
  PrecisionMode,
  SlicePayload,
  VolumeMetadata,
  VolumeSummary,
} from '../types/imaging';

const API_BASE =
  (import.meta.env.VITE_API_BASE && import.meta.env.VITE_API_BASE.replace(/\/+$/, '')) || '/api';

function numHeader(headers: Headers, name: string, fallback = 0): number {
  const raw = headers.get(name);
  if (raw === null) return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export async function fetchVolumes(): Promise<VolumeSummary[]> {
  const res = await fetch(`${API_BASE}/volumes`);
  if (!res.ok) {
    throw new Error(`Failed to fetch volumes: ${res.status}`);
  }
  return res.json();
}

export async function fetchVolumeMetadata(id: string): Promise<VolumeMetadata> {
  const res = await fetch(`${API_BASE}/volume?id=${encodeURIComponent(id)}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch volume metadata (${id}): ${res.status}`);
  }
  return res.json();
}

export async function fetchSliceBinary(
  params: {
    id: string;
    plane: Plane;
    index: number;
    ww: number;
    wl: number;
    mip: boolean;
    slab: number;
  },
  signal?: AbortSignal
): Promise<SlicePayload> {
  const qs = new URLSearchParams({
    id: params.id,
    plane: params.plane,
    index: String(params.index),
    ww: String(params.ww),
    wl: String(params.wl),
    mip: String(params.mip),
    slab: String(params.slab),
  });

  const res = await fetch(`${API_BASE}/slice?${qs.toString()}`, { signal });
  if (!res.ok) {
    throw new Error(`Slice request failed (${params.plane}): ${res.status}`);
  }

  const buffer = await res.arrayBuffer();
  const width = numHeader(res.headers, 'X-Slice-Width');
  const height = numHeader(res.headers, 'X-Slice-Height');
  const spacingX = numHeader(res.headers, 'X-Spacing-X', 1);
  const spacingY = numHeader(res.headers, 'X-Spacing-Y', 1);
  const computeMs = numHeader(res.headers, 'X-Compute-Ms', 0);
  const index = numHeader(res.headers, 'X-Slice-Index', params.index);
  const mode = res.headers.get('X-Mode') ?? (params.mip ? 'MIP' : 'MPR');

  return {
    plane: params.plane,
    index,
    width,
    height,
    spacingX,
    spacingY,
    computeMs,
    mode,
    pixels: new Uint8Array(buffer),
  };
}

export async function fetchIsosurfaceBinary(
  params: {
    id: string;
    threshold: number;
    stride?: number;
    maxPoints?: number;
  },
  signal?: AbortSignal
): Promise<IsosurfacePayload> {
  const qs = new URLSearchParams({
    id: params.id,
    threshold: String(Math.round(params.threshold)),
    stride: String(params.stride ?? 2),
    max_points: String(params.maxPoints ?? 60000),
  });

  const res = await fetch(`${API_BASE}/isosurface?${qs.toString()}`, { signal });
  if (!res.ok) {
    throw new Error(`Isosurface request failed: ${res.status}`);
  }

  const buffer = await res.arrayBuffer();
  const pointCount = numHeader(res.headers, 'X-Point-Count');
  const computeMs = numHeader(res.headers, 'X-Compute-Ms', 0);

  return {
    pointCount,
    computeMs,
    points: new Float32Array(buffer),
  };
}

export async function inferSliceMask(
  params: {
    volumeId: string;
    plane: Plane;
    index: number;
    precision: PrecisionMode;
    threshold?: number;
  },
  signal?: AbortSignal
): Promise<MaskPayload> {
  const res = await fetch(`${API_BASE}/infer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      volume_id: params.volumeId,
      plane: params.plane,
      index: params.index,
      precision: params.precision,
      threshold: params.threshold ?? 0.5,
    }),
    signal,
  });

  if (!res.ok) {
    throw new Error(`Inference request failed: ${res.status}`);
  }

  const buffer = await res.arrayBuffer();
  const width = numHeader(res.headers, 'X-Mask-Width');
  const height = numHeader(res.headers, 'X-Mask-Height');
  const inferMs = numHeader(res.headers, 'X-Infer-Ms', 0);
  const confidence = numHeader(res.headers, 'X-Confidence', 0);
  const maxProb = numHeader(res.headers, 'X-Max-Prob', 0);
  const coveragePct = numHeader(res.headers, 'X-Coverage-Pct', 0);
  const foregroundPixels = numHeader(res.headers, 'X-Foreground-Pixels', 0);
  const precision = (res.headers.get('X-Precision') as PrecisionMode) ?? params.precision;

  return {
    plane: params.plane,
    index: params.index,
    width,
    height,
    inferMs,
    confidence,
    maxProb,
    coveragePct,
    foregroundPixels,
    precision,
    mask: new Uint8Array(buffer),
  };
}
