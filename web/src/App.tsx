import { useCallback, useEffect, useRef, useState } from 'react';
import {
  fetchIsosurfaceBinary,
  fetchSliceBinary,
  fetchVolumeMetadata,
  fetchVolumes,
  inferSliceMask,
} from './api/client';
import { SliceViewport } from './components/SliceViewport';
import { TelemetryBar } from './components/TelemetryBar';
import { ThreeDViewport } from './components/ThreeDViewport';
import { TopControlBar } from './components/TopControlBar';
import {
  CrosshairVoxel,
  IsosurfacePayload,
  MaskPayload,
  Plane,
  PrecisionMode,
  RulerLine,
  SlicePayload,
  ToolMode,
  VolumeMetadata,
  VolumeSummary,
} from './types/imaging';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function App() {
  const [volumes, setVolumes] = useState<VolumeSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>('ct_abdo');
  const [volume, setVolume] = useState<VolumeMetadata | null>(null);

  const [ww, setWw] = useState<number>(400);
  const [wl, setWl] = useState<number>(40);
  const [activePreset, setActivePreset] = useState<string>('Soft Tissue');
  const [mipEnabled, setMipEnabled] = useState<boolean>(false);
  const [slabThickness, setSlabThickness] = useState<number>(16);

  const [crosshair, setCrosshair] = useState<CrosshairVoxel>({ x: 64, y: 64, z: 64 });
  const [toolMode, setToolMode] = useState<ToolMode>('crosshair');
  const [ruler, setRuler] = useState<RulerLine | null>(null);

  const [axialSlice, setAxialSlice] = useState<SlicePayload | null>(null);
  const [sagittalSlice, setSagittalSlice] = useState<SlicePayload | null>(null);
  const [coronalSlice, setCoronalSlice] = useState<SlicePayload | null>(null);

  const [show3DPlanes, setShow3DPlanes] = useState<boolean>(true);
  const [showIsosurface, setShowIsosurface] = useState<boolean>(true);
  const [isoThreshold, setIsoThreshold] = useState<number>(250);
  const [isosurface, setIsosurface] = useState<IsosurfacePayload | null>(null);

  const [aiEnabled, setAiEnabled] = useState<boolean>(false);
  const [aiPrecision, setAiPrecision] = useState<PrecisionMode>('fp32');
  const [aiMask, setAiMask] = useState<MaskPayload | null>(null);

  const sliceAbortRefs = useRef<Record<Plane, AbortController | null>>({
    axial: null,
    sagittal: null,
    coronal: null,
  });
  const isoAbortRef = useRef<AbortController | null>(null);
  const aiAbortRef = useRef<AbortController | null>(null);

  // Load list of available volumes on startup
  useEffect(() => {
    let active = true;
    fetchVolumes()
      .then((list) => {
        if (!active || list.length === 0) return;
        setVolumes(list);
        if (!list.some((v) => v.id === selectedId)) {
          setSelectedId(list[0].id);
        }
      })
      .catch((err) => {
        console.error('Failed to list volumes:', err);
      });
    return () => {
      active = false;
    };
  }, []);

  // Load metadata when selectedId changes
  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    fetchVolumeMetadata(selectedId)
      .then((meta) => {
        if (!active) return;
        setVolume(meta);
        setWw(meta.default_ww);
        setWl(meta.default_wl);
        setActivePreset(
          meta.modality_hint === 'CT' ? 'Soft Tissue' : (meta.presets[0]?.name ?? 'Brain (MRI)')
        );
        setIsoThreshold(meta.default_iso_threshold);
        setCrosshair({
          x: Math.floor(meta.dims[0] / 2),
          y: Math.floor(meta.dims[1] / 2),
          z: Math.floor(meta.dims[2] / 2),
        });
        setRuler(null);
        setAiMask(null);
      })
      .catch((err) => {
        console.error('Failed to load volume metadata:', err);
      });
    return () => {
      active = false;
    };
  }, [selectedId]);

  const loadPlane = useCallback(
    (plane: Plane, index: number) => {
      if (!volume) return;
      sliceAbortRefs.current[plane]?.abort();
      const ctrl = new AbortController();
      sliceAbortRefs.current[plane] = ctrl;

      fetchSliceBinary(
        {
          id: volume.id,
          plane,
          index,
          ww,
          wl,
          mip: mipEnabled,
          slab: slabThickness,
        },
        ctrl.signal
      )
        .then((payload) => {
          if (plane === 'axial') setAxialSlice(payload);
          else if (plane === 'sagittal') setSagittalSlice(payload);
          else setCoronalSlice(payload);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return;
          console.error(`Failed loading ${plane} slice:`, err);
        });
    },
    [volume, ww, wl, mipEnabled, slabThickness]
  );

  // Fetch Axial, Sagittal, Coronal binary slices whenever indices or WL/MIP parameters change
  useEffect(() => {
    loadPlane('axial', crosshair.z);
  }, [loadPlane, crosshair.z]);

  useEffect(() => {
    loadPlane('sagittal', crosshair.x);
  }, [loadPlane, crosshair.x]);

  useEffect(() => {
    loadPlane('coronal', crosshair.y);
  }, [loadPlane, crosshair.y]);

  // Fetch 3D isosurface points when volume or threshold changes
  useEffect(() => {
    if (!volume || !showIsosurface) return;
    isoAbortRef.current?.abort();
    const ctrl = new AbortController();
    isoAbortRef.current = ctrl;

    const timer = window.setTimeout(() => {
      fetchIsosurfaceBinary(
        {
          id: volume.id,
          threshold: isoThreshold,
          stride: 2,
          maxPoints: 60000,
        },
        ctrl.signal
      )
        .then(setIsosurface)
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return;
          console.error('Failed loading isosurface:', err);
        });
    }, 60);

    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [volume, isoThreshold, showIsosurface]);

  // Run ONNX Runtime segmentation when AI Overlay is enabled (on active axial slice)
  useEffect(() => {
    if (!volume || !aiEnabled) return;
    aiAbortRef.current?.abort();
    const ctrl = new AbortController();
    aiAbortRef.current = ctrl;

    inferSliceMask(
      {
        volumeId: volume.id,
        plane: 'axial',
        index: crosshair.z,
        precision: aiPrecision,
        threshold: 0.5,
      },
      ctrl.signal
    )
      .then(setAiMask)
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        console.error('ONNX inference failed:', err);
      });

    return () => ctrl.abort();
  }, [volume, aiEnabled, aiPrecision, crosshair.z]);

  const handleUpdateCrosshair = useCallback(
    (next: Partial<CrosshairVoxel>) => {
      if (!volume) return;
      const [nx, ny, nz] = volume.dims;
      setCrosshair((prev) => ({
        x: next.x !== undefined ? clamp(next.x, 0, nx - 1) : prev.x,
        y: next.y !== undefined ? clamp(next.y, 0, ny - 1) : prev.y,
        z: next.z !== undefined ? clamp(next.z, 0, nz - 1) : prev.z,
      }));
    },
    [volume]
  );

  const handleScrollSlice = useCallback(
    (plane: Plane, delta: number) => {
      if (!volume) return;
      const [nx, ny, nz] = volume.dims;
      setCrosshair((prev) => {
        if (plane === 'axial') return { ...prev, z: clamp(prev.z + delta, 0, nz - 1) };
        if (plane === 'sagittal') return { ...prev, x: clamp(prev.x + delta, 0, nx - 1) };
        return { ...prev, y: clamp(prev.y + delta, 0, ny - 1) };
      });
    },
    [volume]
  );

  const handleChangeWindowLevel = useCallback(
    (nextWw: number, nextWl: number, presetName = 'Custom') => {
      setWw(nextWw);
      setWl(nextWl);
      setActivePreset(presetName);
    },
    []
  );

  return (
    <div className="workstation-shell">
      <TopControlBar
        volumes={volumes}
        activeVolume={volume}
        selectedVolumeId={selectedId}
        onSelectVolume={setSelectedId}
        ww={ww}
        wl={wl}
        onChangeWindowLevel={handleChangeWindowLevel}
        activePreset={activePreset}
        mipEnabled={mipEnabled}
        slabThickness={slabThickness}
        onToggleMip={setMipEnabled}
        onChangeSlab={setSlabThickness}
        toolMode={toolMode}
        onChangeTool={setToolMode}
        onClearRuler={() => setRuler(null)}
        hasRuler={ruler !== null}
        aiEnabled={aiEnabled}
        aiPrecision={aiPrecision}
        onToggleAi={setAiEnabled}
        onChangePrecision={setAiPrecision}
      />

      <main className="quad-grid">
        <SliceViewport
          plane="axial"
          volume={volume}
          slice={axialSlice}
          crosshair={crosshair}
          ww={ww}
          wl={wl}
          toolMode={toolMode}
          ruler={ruler}
          aiMask={aiMask}
          aiEnabled={aiEnabled}
          onUpdateCrosshair={handleUpdateCrosshair}
          onScrollSlice={handleScrollSlice}
          onSetRuler={setRuler}
        />
        <SliceViewport
          plane="sagittal"
          volume={volume}
          slice={sagittalSlice}
          crosshair={crosshair}
          ww={ww}
          wl={wl}
          toolMode={toolMode}
          ruler={ruler}
          aiMask={aiMask}
          aiEnabled={aiEnabled}
          onUpdateCrosshair={handleUpdateCrosshair}
          onScrollSlice={handleScrollSlice}
          onSetRuler={setRuler}
        />
        <SliceViewport
          plane="coronal"
          volume={volume}
          slice={coronalSlice}
          crosshair={crosshair}
          ww={ww}
          wl={wl}
          toolMode={toolMode}
          ruler={ruler}
          aiMask={aiMask}
          aiEnabled={aiEnabled}
          onUpdateCrosshair={handleUpdateCrosshair}
          onScrollSlice={handleScrollSlice}
          onSetRuler={setRuler}
        />
        <ThreeDViewport
          volume={volume}
          axialSlice={axialSlice}
          sagittalSlice={sagittalSlice}
          coronalSlice={coronalSlice}
          crosshair={crosshair}
          isosurface={isosurface}
          showPlanes={show3DPlanes}
          showIsosurface={showIsosurface}
          isoThreshold={isoThreshold}
          onTogglePlanes={setShow3DPlanes}
          onToggleIsosurface={setShowIsosurface}
          onChangeIsoThreshold={setIsoThreshold}
        />
      </main>

      <TelemetryBar
        volume={volume}
        crosshair={crosshair}
        axialSlice={axialSlice}
        sagittalSlice={sagittalSlice}
        coronalSlice={coronalSlice}
        isoComputeMs={isosurface?.computeMs ?? null}
        aiEnabled={aiEnabled}
        aiPrecision={aiPrecision}
        aiMask={aiMask}
        ruler={ruler}
      />
    </div>
  );
}

export default App;
