import React, { useEffect, useRef, useState } from 'react';
import {
  CrosshairVoxel,
  MaskPayload,
  Plane,
  RulerLine,
  SlicePayload,
  ToolMode,
  VolumeMetadata,
} from '../types/imaging';

interface SliceViewportProps {
  plane: Plane;
  volume: VolumeMetadata | null;
  slice: SlicePayload | null;
  crosshair: CrosshairVoxel;
  ww: number;
  wl: number;
  toolMode: ToolMode;
  ruler: RulerLine | null;
  aiMask: MaskPayload | null;
  aiEnabled: boolean;
  onUpdateCrosshair: (next: Partial<CrosshairVoxel>) => void;
  onScrollSlice: (plane: Plane, delta: number) => void;
  onSetRuler: (ruler: RulerLine | null) => void;
}

interface DrawRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function computeDrawRect(
  cw: number,
  ch: number,
  sliceW: number,
  sliceH: number,
  sx: number,
  sy: number
): DrawRect {
  const physW = Math.max(1e-3, sliceW * sx);
  const physH = Math.max(1e-3, sliceH * sy);
  const scale = Math.min(cw / physW, ch / physH);
  const w = physW * scale;
  const h = physH * scale;
  return {
    x: (cw - w) * 0.5,
    y: (ch - h) * 0.5,
    w,
    h,
  };
}

export const SliceViewport: React.FC<SliceViewportProps> = ({
  plane,
  volume,
  slice,
  crosshair,
  ww,
  wl,
  toolMode,
  ruler,
  aiMask,
  aiEnabled,
  onUpdateCrosshair,
  onScrollSlice,
  onSetRuler,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 400, h: 300 });
  const dragModeRef = useRef<'none' | 'crosshair' | 'ruler'>('none');
  const rulerStartRef = useRef<{ px: number; py: number } | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 0 && cr.height > 0) {
          setSize({ w: Math.floor(cr.width), h: Math.floor(cr.height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(size.w * dpr));
    canvas.height = Math.max(1, Math.floor(size.h * dpr));

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, size.w, size.h);

    if (!slice || !volume || slice.width <= 0 || slice.height <= 0) {
      return;
    }

    // 1. Render raw Uint8Array slice pixels into offscreen canvas
    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement('canvas');
    }
    const off = offscreenRef.current;
    if (off.width !== slice.width || off.height !== slice.height) {
      off.width = slice.width;
      off.height = slice.height;
    }
    const offCtx = off.getContext('2d');
    if (!offCtx) return;

    const imgData = offCtx.createImageData(slice.width, slice.height);
    const dst = imgData.data;
    const src = slice.pixels;
    const len = Math.min(src.length, slice.width * slice.height);
    for (let i = 0; i < len; i++) {
      const v = src[i];
      const o = i * 4;
      dst[o] = v;
      dst[o + 1] = v;
      dst[o + 2] = v;
      dst[o + 3] = 255;
    }
    offCtx.putImageData(imgData, 0, 0);

    const rect = computeDrawRect(
      size.w,
      size.h,
      slice.width,
      slice.height,
      slice.spacingX,
      slice.spacingY
    );

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, rect.x, rect.y, rect.w, rect.h);

    // 2. Render aligned AI segmentation mask overlay if active for this plane/slice
    if (
      aiEnabled &&
      aiMask &&
      aiMask.plane === plane &&
      aiMask.index === slice.index &&
      aiMask.width === slice.width &&
      aiMask.height === slice.height
    ) {
      if (!maskCanvasRef.current) {
        maskCanvasRef.current = document.createElement('canvas');
      }
      const mc = maskCanvasRef.current;
      if (mc.width !== aiMask.width || mc.height !== aiMask.height) {
        mc.width = aiMask.width;
        mc.height = aiMask.height;
      }
      const mCtx = mc.getContext('2d');
      if (mCtx) {
        const mImg = mCtx.createImageData(aiMask.width, aiMask.height);
        const mDst = mImg.data;
        const mSrc = aiMask.mask;
        const mLen = Math.min(mSrc.length, aiMask.width * aiMask.height);
        for (let i = 0; i < mLen; i++) {
          const o = i * 4;
          if (mSrc[i] > 0) {
            mDst[o] = 239;
            mDst[o + 1] = 68;
            mDst[o + 2] = 68;
            mDst[o + 3] = 120;
          } else {
            mDst[o + 3] = 0;
          }
        }
        mCtx.putImageData(mImg, 0, 0);
        ctx.drawImage(mc, rect.x, rect.y, rect.w, rect.h);
      }
    }

    // 3. Draw synced 3D crosshairs (1px crisp clinical lines)
    const [, ny, nz] = volume.dims;
    let cxPx = 0;
    let cyPx = 0;
    if (plane === 'axial') {
      cxPx = crosshair.x + 0.5;
      cyPx = ny - 1 - crosshair.y + 0.5;
    } else if (plane === 'sagittal') {
      cxPx = crosshair.y + 0.5;
      cyPx = nz - 1 - crosshair.z + 0.5;
    } else {
      cxPx = crosshair.x + 0.5;
      cyPx = nz - 1 - crosshair.z + 0.5;
    }

    const crossScreenX = rect.x + (cxPx / slice.width) * rect.w;
    const crossScreenY = rect.y + (cyPx / slice.height) * rect.h;

    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.beginPath();
    ctx.moveTo(Math.round(crossScreenX) + 0.5, rect.y);
    ctx.lineTo(Math.round(crossScreenX) + 0.5, rect.y + rect.h);
    ctx.moveTo(rect.x, Math.round(crossScreenY) + 0.5);
    ctx.lineTo(rect.x + rect.w, Math.round(crossScreenY) + 0.5);
    ctx.stroke();

    // 4. Draw physical millimeter ruler if present on this plane
    if (ruler && ruler.plane === plane) {
      const x1 = rect.x + (ruler.p1.px / slice.width) * rect.w;
      const y1 = rect.y + (ruler.p1.py / slice.height) * rect.h;
      const x2 = rect.x + (ruler.p2.px / slice.width) * rect.w;
      const y2 = rect.y + (ruler.p2.py / slice.height) * rect.h;

      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      ctx.fillStyle = '#f59e0b';
      for (const [ex, ey] of [
        [x1, y1],
        [x2, y2],
      ]) {
        ctx.fillRect(ex - 2.5, ey - 2.5, 5, 5);
      }

      const label = `${ruler.distanceMm.toFixed(1)} mm`;
      const mx = (x1 + x2) * 0.5 + 6;
      const my = (y1 + y2) * 0.5 - 6;
      ctx.font = '11px monospace';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.8)';
      ctx.fillRect(mx - 3, my - 11, tw + 6, 14);
      ctx.fillStyle = '#f59e0b';
      ctx.fillText(label, mx, my);
    }
  }, [size, slice, volume, crosshair, aiMask, aiEnabled, plane, ruler]);

  const toSliceCoords = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas || !slice) return null;
    const bounds = canvas.getBoundingClientRect();
    const x = clientX - bounds.left;
    const y = clientY - bounds.top;
    const rect = computeDrawRect(
      bounds.width,
      bounds.height,
      slice.width,
      slice.height,
      slice.spacingX,
      slice.spacingY
    );
    const px = clamp(((x - rect.x) / rect.w) * slice.width, 0, slice.width - 1e-3);
    const py = clamp(((y - rect.y) / rect.h) * slice.height, 0, slice.height - 1e-3);
    return { px, py };
  };

  const applyCrosshairAt = (px: number, py: number) => {
    if (!volume) return;
    const [nx, ny, nz] = volume.dims;
    const col = Math.floor(px);
    const row = Math.floor(py);
    if (plane === 'axial') {
      onUpdateCrosshair({
        x: clamp(col, 0, nx - 1),
        y: clamp(ny - 1 - row, 0, ny - 1),
      });
    } else if (plane === 'sagittal') {
      onUpdateCrosshair({
        y: clamp(col, 0, ny - 1),
        z: clamp(nz - 1 - row, 0, nz - 1),
      });
    } else {
      onUpdateCrosshair({
        x: clamp(col, 0, nx - 1),
        z: clamp(nz - 1 - row, 0, nz - 1),
      });
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!slice || !volume) return;
    const coords = toSliceCoords(e.clientX, e.clientY);
    if (!coords) return;
    e.currentTarget.setPointerCapture(e.pointerId);

    if (toolMode === 'ruler') {
      dragModeRef.current = 'ruler';
      rulerStartRef.current = coords;
      onSetRuler({
        plane,
        p1: coords,
        p2: coords,
        distanceMm: 0,
      });
    } else {
      dragModeRef.current = 'crosshair';
      applyCrosshairAt(coords.px, coords.py);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragModeRef.current === 'none' || !slice) return;
    const coords = toSliceCoords(e.clientX, e.clientY);
    if (!coords) return;

    if (dragModeRef.current === 'crosshair') {
      applyCrosshairAt(coords.px, coords.py);
    } else if (dragModeRef.current === 'ruler' && rulerStartRef.current) {
      const p1 = rulerStartRef.current;
      const dxMm = (coords.px - p1.px) * slice.spacingX;
      const dyMm = (coords.py - p1.py) * slice.spacingY;
      onSetRuler({
        plane,
        p1,
        p2: coords,
        distanceMm: Math.hypot(dxMm, dyMm),
      });
    }
  };

  const handlePointerUp = () => {
    dragModeRef.current = 'none';
    rulerStartRef.current = null;
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 1 : -1;
    onScrollSlice(plane, delta);
  };

  const axisDepth = volume
    ? plane === 'axial'
      ? volume.dims[2]
      : plane === 'sagittal'
      ? volume.dims[0]
      : volume.dims[1]
    : 0;
  const activeIdx =
    plane === 'axial' ? crosshair.z : plane === 'sagittal' ? crosshair.x : crosshair.y;
  const planeTitle = plane.toUpperCase();
  const planeClass =
    plane === 'axial'
      ? 'hud-plane-axial'
      : plane === 'sagittal'
      ? 'hud-plane-sagittal'
      : 'hud-plane-coronal';

  return (
    <div ref={containerRef} className="viewport-pane" data-plane={plane}>
      <canvas
        ref={canvasRef}
        className="viewport-canvas"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
      />
      <div className="viewport-hud hud-tl">
        <span className={`hud-plane-tag ${planeClass}`}>{planeTitle}</span>{' '}
        <span>{slice ? slice.mode : 'MPR'}</span>
      </div>
      <div className="viewport-hud hud-tr">
        {`SL ${activeIdx + 1}/${axisDepth}`}
      </div>
      <div className="viewport-hud hud-bl">
        {`W:${Math.round(ww)} L:${Math.round(wl)}`}
      </div>
      <div className="viewport-hud hud-br">
        {slice
          ? `${slice.spacingX.toFixed(2)}x${slice.spacingY.toFixed(2)}mm | ${slice.computeMs.toFixed(
              2
            )}ms`
          : '--'}
      </div>
    </div>
  );
};
