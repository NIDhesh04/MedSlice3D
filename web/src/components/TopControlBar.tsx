import React from 'react';
import { Crosshair, Layers, Ruler, Brain, RotateCcw } from 'lucide-react';
import {
  PrecisionMode,
  ToolMode,
  VolumeMetadata,
  VolumeSummary,
  WindowLevelPreset,
} from '../types/imaging';

interface TopControlBarProps {
  volumes: VolumeSummary[];
  activeVolume: VolumeMetadata | null;
  selectedVolumeId: string;
  onSelectVolume: (id: string) => void;
  ww: number;
  wl: number;
  onChangeWindowLevel: (ww: number, wl: number, presetName?: string) => void;
  activePreset: string;
  mipEnabled: boolean;
  slabThickness: number;
  onToggleMip: (enabled: boolean) => void;
  onChangeSlab: (slab: number) => void;
  toolMode: ToolMode;
  onChangeTool: (tool: ToolMode) => void;
  onClearRuler: () => void;
  hasRuler: boolean;
  aiEnabled: boolean;
  aiPrecision: PrecisionMode;
  onToggleAi: (enabled: boolean) => void;
  onChangePrecision: (p: PrecisionMode) => void;
}

export const TopControlBar: React.FC<TopControlBarProps> = ({
  volumes,
  activeVolume,
  selectedVolumeId,
  onSelectVolume,
  ww,
  wl,
  onChangeWindowLevel,
  activePreset,
  mipEnabled,
  slabThickness,
  onToggleMip,
  onChangeSlab,
  toolMode,
  onChangeTool,
  onClearRuler,
  hasRuler,
  aiEnabled,
  aiPrecision,
  onToggleAi,
  onChangePrecision,
}) => {
  const presets: WindowLevelPreset[] = activeVolume?.presets ?? [
    { name: 'Lung', ww: 1500, wl: -600 },
    { name: 'Bone', ww: 2000, wl: 300 },
    { name: 'Soft Tissue', ww: 400, wl: 40 },
    { name: 'Brain', ww: 80, wl: 40 },
  ];

  const minI = activeVolume ? activeVolume.intensity_range[0] : -1024;
  const maxI = activeVolume ? activeVolume.intensity_range[1] : 3071;
  const maxSpan = Math.max(200, maxI - minI);

  return (
    <header className="top-toolbar">
      <div className="brand-mark">
        <span>MEDSLICE</span>
        <span className="brand-tag">3D</span>
      </div>

      {/* Volume Selector */}
      <div className="toolbar-group">
        <select
          aria-label="Study Volume"
          className="clinical-select"
          value={selectedVolumeId}
          onChange={(e) => onSelectVolume(e.target.value)}
        >
          {volumes.map((v) => (
            <option key={v.id} value={v.id}>
              {v.name}
            </option>
          ))}
        </select>
      </div>

      {/* WW / WL Presets */}
      <div className="toolbar-group">
        {presets.map((p) => (
          <button
            key={p.name}
            type="button"
            className={`clinical-btn ${activePreset === p.name ? 'active' : ''}`}
            onClick={() => onChangeWindowLevel(p.ww, p.wl, p.name)}
          >
            {p.name}
          </button>
        ))}
      </div>

      {/* Real-time WW / WL Sliders */}
      <div className="toolbar-group">
        <div className="slider-pair">
          <span className="toolbar-label">WW</span>
          <input
            aria-label="Window Width"
            type="range"
            className="clinical-range"
            min={10}
            max={Math.max(3000, maxSpan)}
            step={1}
            value={ww}
            onChange={(e) => onChangeWindowLevel(Number(e.target.value), wl, 'Custom')}
          />
          <span className="mono-readout">{Math.round(ww)}</span>
        </div>
        <div className="slider-pair">
          <span className="toolbar-label">WL</span>
          <input
            aria-label="Window Level"
            type="range"
            className="clinical-range"
            min={minI}
            max={maxI}
            step={1}
            value={wl}
            onChange={(e) => onChangeWindowLevel(ww, Number(e.target.value), 'Custom')}
          />
          <span className="mono-readout">{Math.round(wl)}</span>
        </div>
      </div>

      {/* MPR / MIP Slab */}
      <div className="toolbar-group">
        <button
          type="button"
          className={`clinical-btn ${!mipEnabled ? 'active' : ''}`}
          onClick={() => onToggleMip(false)}
          title="Multi-Planar Reconstruction"
        >
          <Layers size={12} />
          MPR
        </button>
        <button
          type="button"
          className={`clinical-btn ${mipEnabled ? 'active' : ''}`}
          onClick={() => onToggleMip(true)}
          title="Maximum Intensity Projection Slab"
        >
          MIP
        </button>
        {mipEnabled && (
          <div className="slider-pair">
            <input
              aria-label="MIP Slab Thickness"
              type="range"
              className="clinical-range-sm"
              min={2}
              max={64}
              step={2}
              value={slabThickness}
              onChange={(e) => onChangeSlab(Number(e.target.value))}
            />
            <span className="mono-readout">{slabThickness}sl</span>
          </div>
        )}
      </div>

      {/* Navigation & Measurement Tools */}
      <div className="toolbar-group">
        <button
          type="button"
          className={`clinical-btn ${toolMode === 'crosshair' ? 'active' : ''}`}
          onClick={() => onChangeTool('crosshair')}
        >
          <Crosshair size={12} />
          Crosshair
        </button>
        <button
          type="button"
          className={`clinical-btn ${toolMode === 'ruler' ? 'active-amber' : ''}`}
          onClick={() => onChangeTool('ruler')}
        >
          <Ruler size={12} />
          Ruler
        </button>
        {hasRuler && (
          <button
            type="button"
            className="clinical-btn"
            onClick={onClearRuler}
            title="Clear Ruler"
          >
            <RotateCcw size={12} />
          </button>
        )}
      </div>

      {/* ONNX AI Segmentation Overlay */}
      <div className="toolbar-group">
        <button
          type="button"
          className={`clinical-btn ${aiEnabled ? 'active-red' : ''}`}
          onClick={() => onToggleAi(!aiEnabled)}
        >
          <Brain size={12} />
          AI Mask
        </button>
        <button
          type="button"
          className={`clinical-btn ${aiPrecision === 'fp32' ? 'active' : ''}`}
          onClick={() => onChangePrecision('fp32')}
        >
          FP32
        </button>
        <button
          type="button"
          className={`clinical-btn ${aiPrecision === 'int8' ? 'active' : ''}`}
          onClick={() => onChangePrecision('int8')}
        >
          INT8
        </button>
      </div>
    </header>
  );
};
