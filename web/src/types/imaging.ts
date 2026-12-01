export type Plane = 'axial' | 'sagittal' | 'coronal';
export type ToolMode = 'crosshair' | 'ruler';
export type PrecisionMode = 'fp32' | 'int8';

export interface WindowLevelPreset {
  name: string;
  ww: number;
  wl: number;
}

export interface VolumeSummary {
  id: string;
  name: string;
  modality_hint: 'CT' | 'MRI';
  dims: [number, number, number];
  spacing_mm: [number, number, number];
}

export interface VolumeMetadata {
  id: string;
  name: string;
  modality_hint: 'CT' | 'MRI';
  dims: [number, number, number];
  spacing_mm: [number, number, number];
  intensity_range: [number, number];
  memory_mb: number;
  default_ww: number;
  default_wl: number;
  default_iso_threshold: number;
  presets: WindowLevelPreset[];
}

export interface CrosshairVoxel {
  x: number;
  y: number;
  z: number;
}

export interface SlicePayload {
  plane: Plane;
  index: number;
  width: number;
  height: number;
  spacingX: number;
  spacingY: number;
  computeMs: number;
  mode: string;
  pixels: Uint8Array;
}

export interface MaskPayload {
  plane: Plane;
  index: number;
  width: number;
  height: number;
  inferMs: number;
  confidence: number;
  maxProb: number;
  coveragePct: number;
  foregroundPixels: number;
  precision: PrecisionMode;
  mask: Uint8Array;
}

export interface IsosurfacePayload {
  pointCount: number;
  computeMs: number;
  points: Float32Array;
}

export interface RulerLine {
  plane: Plane;
  p1: { px: number; py: number };
  p2: { px: number; py: number };
  distanceMm: number;
}
