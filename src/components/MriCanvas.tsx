import React, { useEffect, useRef, useState } from 'react';
import { IMG_SIZE } from '../math/syntheticMri';

export type Colormap = 'gray' | 'diverging' | 'inferno' | 'viridis';

interface MriCanvasProps {
  data: Float64Array | number[];
  size?: number;
  colormap?: Colormap;
  symmetric?: boolean;
  label?: string;
  sublabel?: string;
  onPixelHover?: (x: number, y: number, value: number) => void;
  className?: string;
  testId?: string;
}

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function sampleColormap(t: number, cmap: Colormap): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (cmap === 'gray') {
    const v = Math.round(x * 255);
    return [v, v, v];
  }
  if (cmap === 'diverging') {
    // Cool blue -> crisp white -> warm crimson
    if (x < 0.5) {
      const k = x * 2;
      return [lerp(29, 248, k), lerp(78, 250, k), lerp(216, 252, k)];
    }
    const k = (x - 0.5) * 2;
    return [lerp(248, 185, k), lerp(250, 28, k), lerp(252, 28, k)];
  }
  if (cmap === 'inferno') {
    // Clinical dark slate -> cobalt -> amber -> bright ivory
    if (x < 0.35) {
      const k = x / 0.35;
      return [lerp(15, 76, k), lerp(23, 29, k), lerp(42, 149, k)];
    }
    if (x < 0.7) {
      const k = (x - 0.35) / 0.35;
      return [lerp(76, 217, k), lerp(29, 119, k), lerp(149, 6, k)];
    }
    const k = (x - 0.7) / 0.3;
    return [lerp(217, 254, k), lerp(119, 243, k), lerp(6, 199, k)];
  }
  // viridis-like scientific ramp
  if (x < 0.5) {
    const k = x * 2;
    return [lerp(15, 13, k), lerp(23, 148, k), lerp(42, 136, k)];
  }
  const k = (x - 0.5) * 2;
  return [lerp(13, 250, k), lerp(148, 204, k), lerp(136, 21, k)];
}

export const MriCanvas: React.FC<MriCanvasProps> = ({
  data,
  size = 128,
  colormap = 'gray',
  symmetric = false,
  label,
  sublabel,
  className = '',
  testId,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ x: number; y: number; val: number } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(IMG_SIZE, IMG_SIZE);
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < minV) minV = data[i];
      if (data[i] > maxV) maxV = data[i];
    }

    if (symmetric) {
      const absMax = Math.max(Math.abs(minV), Math.abs(maxV), 1e-6);
      minV = -absMax;
      maxV = absMax;
    } else if (colormap === 'gray' && minV >= -0.05 && maxV <= 1.05) {
      minV = 0;
      maxV = 1;
    }
    const span = Math.max(1e-6, maxV - minV);

    for (let i = 0; i < IMG_SIZE * IMG_SIZE; i++) {
      const t = (data[i] - minV) / span;
      const [r, g, b] = sampleColormap(t, colormap);
      const p = i * 4;
      imgData.data[p] = r;
      imgData.data[p + 1] = g;
      imgData.data[p + 2] = b;
      imgData.data[p + 3] = 255;
    }

    ctx.putImageData(imgData, 0, 0);
  }, [data, colormap, symmetric]);

  const handleMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(IMG_SIZE - 1, Math.floor(((e.clientX - rect.left) / rect.width) * IMG_SIZE)));
    const y = Math.max(0, Math.min(IMG_SIZE - 1, Math.floor(((e.clientY - rect.top) / rect.height) * IMG_SIZE)));
    setHoverInfo({ x, y, val: data[y * IMG_SIZE + x] });
  };

  return (
    <figure className={`flex flex-col gap-1.5 ${className}`}>
      <div
        className="relative overflow-hidden border border-slate-200 bg-slate-950"
        style={{ width: size, height: size, maxWidth: '100%', aspectRatio: '1 / 1' }}
      >
        <canvas
          ref={canvasRef}
          width={IMG_SIZE}
          height={IMG_SIZE}
          data-testid={testId}
          onMouseMove={handleMove}
          onMouseLeave={() => setHoverInfo(null)}
          className="h-full w-full cursor-crosshair block"
          style={{ imageRendering: 'pixelated' }}
        />
        {hoverInfo && (
          <div className="pointer-events-none absolute bottom-0 inset-x-0 bg-slate-950/80 px-1.5 py-0.5 text-[10px] font-mono tabular-nums text-white flex justify-between">
            <span>({hoverInfo.x},{hoverInfo.y})</span>
            <span>{hoverInfo.val.toFixed(3)}</span>
          </div>
        )}
      </div>
      {(label || sublabel) && (
        <figcaption className="flex flex-col leading-tight">
          {label && <span className="text-xs font-medium text-slate-800 truncate">{label}</span>}
          {sublabel && <span className="text-[11px] font-mono tabular-nums text-slate-500 truncate">{sublabel}</span>}
        </figcaption>
      )}
    </figure>
  );
};
