import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  CrosshairVoxel,
  IsosurfacePayload,
  SlicePayload,
  VolumeMetadata,
} from '../types/imaging';

interface ThreeDViewportProps {
  volume: VolumeMetadata | null;
  axialSlice: SlicePayload | null;
  sagittalSlice: SlicePayload | null;
  coronalSlice: SlicePayload | null;
  crosshair: CrosshairVoxel;
  isosurface: IsosurfacePayload | null;
  showPlanes: boolean;
  showIsosurface: boolean;
  isoThreshold: number;
  onTogglePlanes: (v: boolean) => void;
  onToggleIsosurface: (v: boolean) => void;
  onChangeIsoThreshold: (v: number) => void;
}

function buildRgbaTexture(slice: SlicePayload): THREE.DataTexture {
  const n = slice.width * slice.height;
  const rgba = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const v = slice.pixels[i] ?? 0;
    const o = i * 4;
    rgba[o] = v;
    rgba[o + 1] = v;
    rgba[o + 2] = v;
    rgba[o + 3] = 255;
  }
  const tex = new THREE.DataTexture(rgba, slice.width, slice.height, THREE.RGBAFormat);
  tex.flipY = true;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export const ThreeDViewport: React.FC<ThreeDViewportProps> = ({
  volume,
  axialSlice,
  sagittalSlice,
  coronalSlice,
  crosshair,
  isosurface,
  showPlanes,
  showIsosurface,
  isoThreshold,
  onTogglePlanes,
  onToggleIsosurface,
  onChangeIsoThreshold,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 400, h: 300 });

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    volumeGroup: THREE.Group;
    axialMesh: THREE.Mesh | null;
    sagittalMesh: THREE.Mesh | null;
    coronalMesh: THREE.Mesh | null;
    boxHelper: THREE.LineSegments | null;
    isoPoints: THREE.Points | null;
  } | null>(null);

  useEffect(() => {
    const el = hostRef.current;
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

  // Initialize Three.js WebGLRenderer, Camera, Controls once
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 1);
    renderer.setSize(el.clientWidth || 400, el.clientHeight || 300);
    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      40,
      (el.clientWidth || 400) / Math.max(1, el.clientHeight || 300),
      1,
      5000
    );
    camera.position.set(280, 220, 320);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const volumeGroup = new THREE.Group();
    // Rotate medical Z-up into Three.js Y-up so X=right, Y=superior, Z=-anterior
    volumeGroup.rotation.x = -Math.PI / 2;
    scene.add(volumeGroup);

    sceneRef.current = {
      renderer,
      scene,
      camera,
      controls,
      volumeGroup,
      axialMesh: null,
      sagittalMesh: null,
      coronalMesh: null,
      boxHelper: null,
      isoPoints: null,
    };

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) {
        el.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
    };
  }, []);

  // Resize WebGL renderer on container size changes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    ctx.camera.aspect = size.w / Math.max(1, size.h);
    ctx.camera.updateProjectionMatrix();
    ctx.renderer.setSize(size.w, size.h);
  }, [size]);

  // Rebuild bounding box and slice plane geometries when volume changes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx || !volume) return;

    const { volumeGroup } = ctx;
    for (const mesh of [ctx.axialMesh, ctx.sagittalMesh, ctx.coronalMesh]) {
      if (mesh) {
        volumeGroup.remove(mesh);
        mesh.geometry.dispose();
        const mat = mesh.material as THREE.MeshBasicMaterial;
        mat.map?.dispose();
        mat.dispose();
      }
    }
    if (ctx.boxHelper) {
      volumeGroup.remove(ctx.boxHelper);
      ctx.boxHelper.geometry.dispose();
      (ctx.boxHelper.material as THREE.Material).dispose();
    }

    const [nx, ny, nz] = volume.dims;
    const [sx, sy, sz] = volume.spacing_mm;
    const physX = nx * sx;
    const physY = ny * sy;
    const physZ = nz * sz;

    const makePlane = (w: number, h: number) =>
      new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({
          color: 0xffffff,
          side: THREE.DoubleSide,
          transparent: false,
        })
      );

    const axialMesh = makePlane(physX, physY);
    const coronalMesh = makePlane(physX, physZ);
    coronalMesh.rotation.x = Math.PI / 2;

    const sagittalMesh = makePlane(physY, physZ);
    sagittalMesh.rotation.order = 'ZYX';
    sagittalMesh.rotation.x = Math.PI / 2;
    sagittalMesh.rotation.z = Math.PI / 2;

    volumeGroup.add(axialMesh, coronalMesh, sagittalMesh);
    ctx.axialMesh = axialMesh;
    ctx.coronalMesh = coronalMesh;
    ctx.sagittalMesh = sagittalMesh;

    const boxGeom = new THREE.BoxGeometry(physX, physY, physZ);
    const edges = new THREE.EdgesGeometry(boxGeom);
    boxGeom.dispose();
    const boxHelper = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: 0x334155 })
    );
    volumeGroup.add(boxHelper);
    ctx.boxHelper = boxHelper;

    const maxExtent = Math.max(physX, physY, physZ);
    ctx.camera.position.set(maxExtent * 0.95, maxExtent * 0.72, maxExtent * 1.05);
    ctx.controls.target.set(0, 0, 0);
    ctx.controls.update();
  }, [volume]);

  // Position 3 orthogonal planes at synced crosshair physical coordinates
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx || !volume) return;
    const [nx, ny, nz] = volume.dims;
    const [sx, sy, sz] = volume.spacing_mm;

    if (ctx.axialMesh) {
      ctx.axialMesh.visible = showPlanes;
      ctx.axialMesh.position.set(0, 0, (crosshair.z - (nz - 1) * 0.5) * sz);
    }
    if (ctx.coronalMesh) {
      ctx.coronalMesh.visible = showPlanes;
      ctx.coronalMesh.position.set(0, (crosshair.y - (ny - 1) * 0.5) * sy, 0);
    }
    if (ctx.sagittalMesh) {
      ctx.sagittalMesh.visible = showPlanes;
      ctx.sagittalMesh.position.set((crosshair.x - (nx - 1) * 0.5) * sx, 0, 0);
    }
  }, [volume, crosshair, showPlanes]);

  // Update DataTextures when live binary slices arrive
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    const applyTexture = (mesh: THREE.Mesh | null, slice: SlicePayload | null) => {
      if (!mesh || !slice || slice.pixels.length < slice.width * slice.height) return;
      const mat = mesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.map = buildRgbaTexture(slice);
      mat.needsUpdate = true;
    };

    applyTexture(ctx.axialMesh, axialSlice);
    applyTexture(ctx.sagittalMesh, sagittalSlice);
    applyTexture(ctx.coronalMesh, coronalSlice);
  }, [axialSlice, sagittalSlice, coronalSlice]);

  // Update 3D thresholded isosurface point cloud
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    if (ctx.isoPoints) {
      ctx.volumeGroup.remove(ctx.isoPoints);
      ctx.isoPoints.geometry.dispose();
      (ctx.isoPoints.material as THREE.Material).dispose();
      ctx.isoPoints = null;
    }

    if (!showIsosurface || !isosurface || isosurface.pointCount === 0) {
      return;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(isosurface.points, 3));
    const mat = new THREE.PointsMaterial({
      color: 0x38bdf8,
      size: 1.8,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.65,
    });
    const pts = new THREE.Points(geom, mat);
    ctx.volumeGroup.add(pts);
    ctx.isoPoints = pts;
  }, [isosurface, showIsosurface]);

  const minI = volume ? volume.intensity_range[0] : -500;
  const maxI = volume ? volume.intensity_range[1] : 2000;

  return (
    <div ref={hostRef} className="viewport-pane" data-plane="3d">
      <div className="viewport-hud hud-tl">
        <span className="hud-plane-tag hud-plane-3d">3D WEBGL</span>{' '}
        <span>MPR + ISOSURFACE</span>
      </div>
      <div className="viewport-hud hud-tr">
        {isosurface && showIsosurface
          ? `${isosurface.pointCount.toLocaleString()} pts | ${isosurface.computeMs.toFixed(1)}ms`
          : 'DRAG TO ORBIT'}
      </div>
      <div className="viewport-controls-overlay">
        <button
          type="button"
          className={`clinical-btn ${showPlanes ? 'active' : ''}`}
          onClick={() => onTogglePlanes(!showPlanes)}
        >
          Planes
        </button>
        <button
          type="button"
          className={`clinical-btn ${showIsosurface ? 'active' : ''}`}
          onClick={() => onToggleIsosurface(!showIsosurface)}
        >
          Iso
        </button>
        {showIsosurface && (
          <div className="slider-pair">
            <span className="toolbar-label">THR</span>
            <input
              aria-label="Isosurface Threshold"
              type="range"
              className="clinical-range-sm"
              min={minI}
              max={maxI}
              step={10}
              value={isoThreshold}
              onChange={(e) => onChangeIsoThreshold(Number(e.target.value))}
            />
            <span className="mono-readout">{Math.round(isoThreshold)}</span>
          </div>
        )}
      </div>
    </div>
  );
};
