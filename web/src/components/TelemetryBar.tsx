import React from 'react';
import {
  CrosshairVoxel,
  MaskPayload,
  PrecisionMode,
  RulerLine,
  SlicePayload,
  VolumeMetadata,
} from '../types/imaging';

interface TelemetryBarProps {
  volume: VolumeMetadata | null;
  crosshair: CrosshairVoxel;
  axialSlice: SlicePayload | null;
  sagittalSlice: SlicePayload | null;
  coronalSlice: SlicePayload | null;
  isoComputeMs: number | null;
  aiEnabled: boolean;
  aiPrecision: PrecisionMode;
  aiMask: MaskPayload | null;
  ruler: RulerLine | null;
}

export const TelemetryBar: React.FC<TelemetryBarProps> = ({
  volume,
  crosshair,
  axialSlice,
  sagittalSlice,
  coronalSlice,
  isoComputeMs,
  aiEnabled,
  aiPrecision,
  aiMask,
  ruler,
}) => {
  const sx = volume?.spacing_mm[0] ?? 1;
  const sy = volume?.spacing_mm[1] ?? 1;
  const sz = volume?.spacing_mm[2] ?? 1;

  const cppTimes = [
    axialSlice?.computeMs,
    sagittalSlice?.computeMs,
    coronalSlice?.computeMs,
  ].filter((t): t is number => typeof t === 'number');
  const maxCppMs = cppTimes.length > 0 ? Math.max(...cppTimes) : null;

  return (
    <footer className="telemetry-bar">
      <div className="telemetry-section">
        <span className="telemetry-kv">
          <span>VOL:</span>
          <span className="telemetry-val">
            {volume ? `${volume.dims[0]}x${volume.dims[1]}x${volume.dims[2]}` : '--'}
          </span>
        </span>
        <span className="telemetry-kv">
          <span>SPACING:</span>
          <span className="telemetry-val">
            {volume ? `${sx.toFixed(2)}x${sy.toFixed(2)}x${sz.toFixed(2)} mm` : '--'}
          </span>
        </span>
        <span className="telemetry-kv">
          <span>POS(mm):</span>
          <span className="telemetry-val">
            {`${(crosshair.x * sx).toFixed(1)}, ${(crosshair.y * sy).toFixed(1)}, ${(
              crosshair.z * sz
            ).toFixed(1)}`}
          </span>
        </span>
        {ruler && (
          <span className="telemetry-kv">
            <span>RULER:</span>
            <span className="telemetry-amber">{`${ruler.distanceMm.toFixed(2)} mm`}</span>
          </span>
        )}
      </div>

      <div className="telemetry-section">
        <span className="telemetry-kv">
          <span>C++ MPR/WL:</span>
          <span className="telemetry-cyan">
            {maxCppMs !== null ? `${maxCppMs.toFixed(3)} ms` : '--'}
          </span>
        </span>
        <span className="telemetry-kv">
          <span>C++ ISO:</span>
          <span className="telemetry-cyan">
            {isoComputeMs !== null ? `${isoComputeMs.toFixed(2)} ms` : '--'}
          </span>
        </span>
        <span className="telemetry-kv">
          <span>ONNX({aiPrecision.toUpperCase()}):</span>
          <span className={aiEnabled ? 'telemetry-red' : 'telemetry-val'}>
            {aiEnabled && aiMask
              ? `${aiMask.inferMs.toFixed(1)}ms c:${aiMask.confidence.toFixed(
                  2
                )} (${aiMask.coveragePct.toFixed(1)}%)`
              : aiEnabled
              ? 'running...'
              : 'OFF'}
          </span>
        </span>
      </div>
    </footer>
  );
};
