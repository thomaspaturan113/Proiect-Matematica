import React, { useMemo, useState } from 'react';
import { EigenModel, classifyImage } from '../math/eigenProstate';
import { computePSNR, computeRelativeError } from '../math/linalg';
import { MriSample, corruptImage } from '../math/syntheticMri';
import { MriCanvas } from './MriCanvas';

interface EigenSubspaceTabProps {
  model: EigenModel;
  testSamples: MriSample[];
  k: number;
  setK: (k: number) => void;
  thetaSubspace: number;
  thetaId: number;
  customSample: MriSample | null;
}

export const EigenSubspaceTab: React.FC<EigenSubspaceTabProps> = ({
  model,
  testSamples,
  k,
  setK,
  thetaSubspace,
  thetaId,
  customSample,
}) => {
  const allSelectable = useMemo(() => {
    const base = testSamples.filter((s) => s.category !== 'non_prostate');
    return customSample ? [customSample, ...base] : base;
  }, [testSamples, customSample]);

  const [selectedId, setSelectedId] = useState<string>(allSelectable[0]?.id ?? '');
  const [corruptionMode, setCorruptionMode] = useState<'clean' | 'occlusion' | 'noise'>('clean');

  const activeSample = useMemo(() => {
    return allSelectable.find((s) => s.id === selectedId) ?? allSelectable[0];
  }, [allSelectable, selectedId]);

  const corrupted = useMemo(
    () => corruptImage(activeSample.image, corruptionMode, 2026),
    [activeSample, corruptionMode]
  );

  const prediction = useMemo(
    () =>
      classifyImage(
        model,
        activeSample.id,
        corrupted,
        k,
        thetaSubspace,
        thetaId,
        activeSample.groundTruthClass
      ),
    [model, activeSample, corrupted, k, thetaSubspace, thetaId]
  );

  const psnrVsClean = useMemo(
    () => computePSNR(activeSample.image, prediction.reconstructed, 1.0),
    [activeSample, prediction]
  );
  const relErr = useMemo(
    () => computeRelativeError(activeSample.image, prediction.reconstructed),
    [activeSample, prediction]
  );

  const cumEvrAtK = (model.cumEvr[Math.min(k - 1, model.cumEvr.length - 1)] ?? 1) * 100;
  const maxSigma = model.S[0] || 1;
  const nBars = model.S.length;

  return (
    <div className="space-y-8">
      {/* Header summary strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 border border-slate-200 bg-white divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-4">
          <div className="text-xs text-slate-500">Dimensiune intrare / rang activ</div>
          <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-slate-900">
            1024 <span className="text-xs font-normal text-slate-500">→ k = {k}</span>
          </div>
          <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
            compresie {((1 - k / 1024) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Varianță explicată cumulată</div>
          <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-blue-700">
            {cumEvrAtK.toFixed(2)}%
          </div>
          <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
            95% la k = {model.k95} · 99% la k = {model.k99}
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Calitate reconstrucție (PSNR)</div>
          <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-slate-900">
            {psnrVsClean.toFixed(1)} <span className="text-xs font-normal text-slate-500">dB</span>
          </div>
          <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
            eroare rel. {(relErr * 100).toFixed(2)}%
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Clasificare subspațiu curent</div>
          <div className="mt-1 text-base font-semibold text-slate-900 truncate" title={prediction.label}>
            {prediction.label}
          </div>
          <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-500">
            d_sub = {prediction.dSubspace.toFixed(2)} · ε = {prediction.epsMin.toFixed(2)}
          </div>
        </div>
      </div>

      {/* Main Workspace: Control Column + Reconstruction & Basis */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Control Rail */}
        <aside className="lg:col-span-4 border border-slate-200 bg-white p-5 space-y-6">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Parametri Subspațiu Eigen-Leziuni</h2>
            <p className="mt-1 text-xs text-slate-500">
              Ajustați rangul k al proiectorului ortogonal P = V_k V_k^T (Eckart–Young–Mirsky).
            </p>
          </div>

          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <label htmlFor="rank-k-slider" className="font-medium text-slate-700">
                Număr de vectori proprii (k)
              </label>
              <span className="font-mono tabular-nums font-semibold text-blue-700">k = {k}</span>
            </div>
            <input
              id="rank-k-slider"
              type="range"
              min={1}
              max={model.eigenImages.length}
              value={k}
              onChange={(e) => setK(Number(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400">
              <span>1</span>
              <button
                type="button"
                onClick={() => setK(model.k90)}
                className="hover:text-blue-700 underline-offset-2 hover:underline"
              >
                90% ({model.k90})
              </button>
              <button
                type="button"
                onClick={() => setK(model.k95)}
                className="hover:text-blue-700 underline-offset-2 hover:underline"
              >
                95% ({model.k95})
              </button>
              <button
                type="button"
                onClick={() => setK(model.k99)}
                className="hover:text-blue-700 underline-offset-2 hover:underline"
              >
                99% ({model.k99})
              </button>
              <span>{model.eigenImages.length}</span>
            </div>
          </div>

          <div className="space-y-2 pt-4 border-t border-slate-100">
            <label htmlFor="sample-select" className="block text-xs font-medium text-slate-700">
              Caz RMN testat
            </label>
            <select
              id="sample-select"
              value={activeSample.id}
              onChange={(e) => setSelectedId(e.target.value)}
              className="w-full border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900 focus:outline-none focus:border-blue-600"
            >
              {allSelectable.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
            <p className="text-[11px] text-slate-500">{activeSample.note}</p>
          </div>

          <div className="space-y-2 pt-4 border-t border-slate-100">
            <div className="text-xs font-medium text-slate-700">Memorie asociativă (Curs 9 §9.8)</div>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100">
              {(
                [
                  { id: 'clean', label: 'Original' },
                  { id: 'occlusion', label: 'Ocluzie' },
                  { id: 'noise', label: 'Zgomot σ=0.16' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setCorruptionMode(m.id)}
                  className={`py-1.5 px-2 text-xs font-medium whitespace-nowrap transition-colors ${
                    corruptionMode === m.id
                      ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <p className="text-[11px] text-slate-500">
              Artefactele de ocluzie și zgomotul gaussian nu aparțin lui Span(v₁,…,vₖ), deci P = VₖVₖᵀ le elimină la reconstrucție.
            </p>
          </div>

          <div className="pt-4 border-t border-slate-100 space-y-1.5 text-xs">
            <div className="font-medium text-slate-700">Distanțe minime pe clase (în ℝᵏ)</div>
            <div className="flex justify-between font-mono tabular-nums text-slate-600">
              <span>Benign (BPH)</span>
              <span>{prediction.classDistances.benign.toFixed(3)}</span>
            </div>
            <div className="flex justify-between font-mono tabular-nums text-slate-600">
              <span>Inflamație</span>
              <span>{prediction.classDistances.inflammation.toFixed(3)}</span>
            </div>
            <div className="flex justify-between font-mono tabular-nums text-slate-600">
              <span>Malign (PCa)</span>
              <span>{prediction.classDistances.malignant.toFixed(3)}</span>
            </div>
          </div>
        </aside>

        {/* Right Stage: Reconstruction + Mean & Eigen-Lesions */}
        <div className="lg:col-span-8 space-y-6">
          {/* Reconstruction Row */}
          <section className="border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
              <h2 className="text-sm font-semibold text-slate-900">
                Reconstrucție prin Proiecție Ortogonală: x̂ = μ + VₖVₖᵀ(x − μ)
              </h2>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                Vecin apropiat: {prediction.nearestTrainTitle}
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 justify-items-start">
              <MriCanvas
                data={activeSample.image}
                size={156}
                colormap="gray"
                label="Referință (x)"
                sublabel="RMN T2W 32×32"
              />
              <MriCanvas
                data={corrupted}
                size={156}
                colormap="gray"
                label={corruptionMode === 'clean' ? 'Intrare (x)' : 'Corupt (x̃)'}
                sublabel={corruptionMode === 'clean' ? 'fără artefacte' : corruptionMode === 'occlusion' ? 'bandă ocluzie' : 'zgomot gaussian'}
              />
              <MriCanvas
                data={prediction.reconstructed}
                size={156}
                colormap="gray"
                label={`Reconstrucție (k=${k})`}
                sublabel={`PSNR ${psnrVsClean.toFixed(1)} dB`}
              />
              <MriCanvas
                data={prediction.residual.map(Math.abs)}
                size={156}
                colormap="inferno"
                label="Reziduu |x − x̂|"
                sublabel={`d_sub = ${prediction.dSubspace.toFixed(2)}`}
              />
            </div>
          </section>

          {/* Mean + Top 8 Eigen-prostates */}
          <section className="border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
              <h2 className="text-sm font-semibold text-slate-900">
                Baza Ortonormală: Anatomia Medie (μ) și Primele 9 Eigen-Leziuni (v₁…v₉)
              </h2>
              <span className="text-xs text-slate-500">
                Scală divergentă: albastru (−) · alb (0) · roșu (+)
              </span>
            </div>
            <div className="grid grid-cols-3 sm:grid-cols-5 gap-4">
              <MriCanvas
                data={model.mean}
                size={112}
                colormap="gray"
                label="Media μ"
                sublabel="M = 24 cazuri"
              />
              {model.eigenImages.slice(0, 9).map((ei, idx) => (
                <div
                  key={idx}
                  className={idx < k ? 'opacity-100' : 'opacity-45'}
                >
                  <MriCanvas
                    data={ei}
                    size={112}
                    colormap="diverging"
                    symmetric
                    label={`v${idx + 1} ${idx < k ? '· activ' : ''}`}
                    sublabel={`EVR ${(model.evr[idx] * 100).toFixed(1)}%`}
                  />
                </div>
              ))}
            </div>
          </section>
        </div>
      </div>

      {/* Scree & Cumulative EVR Charts (inline crisp SVG) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="border border-slate-200 bg-white p-5">
          <div className="flex items-baseline justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Spectrul Valorilor Singulare (Scree Plot)</h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">σ₁ = {maxSigma.toFixed(2)}</span>
          </div>
          <svg viewBox="0 0 460 190" className="w-full h-48" role="img" aria-label="Grafic scree cu valorile singulare">
            {[0, 0.25, 0.5, 0.75, 1].map((t) => {
              const y = 160 - t * 135;
              return (
                <g key={t}>
                  <line x1={38} y1={y} x2={445} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                  <text x={32} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                    {(maxSigma * t).toFixed(1)}
                  </text>
                </g>
              );
            })}
            <polyline
              fill="none"
              stroke="#1d4ed8"
              strokeWidth={1.8}
              points={Array.from(model.S)
                .map((s, i) => {
                  const x = 44 + (i / Math.max(1, nBars - 1)) * 392;
                  const y = 160 - (s / maxSigma) * 135;
                  return `${x},${y}`;
                })
                .join(' ')}
            />
            {Array.from(model.S).map((s, i) => {
              const x = 44 + (i / Math.max(1, nBars - 1)) * 392;
              const y = 160 - (s / maxSigma) * 135;
              const active = i < k;
              return (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={i + 1 === k ? 4.5 : 2.6}
                  fill={active ? '#1d4ed8' : '#cbd5e1'}
                  className="cursor-pointer"
                  onClick={() => setK(i + 1)}
                />
              );
            })}
            <line
              x1={44 + ((k - 1) / Math.max(1, nBars - 1)) * 392}
              y1={20}
              x2={44 + ((k - 1) / Math.max(1, nBars - 1)) * 392}
              y2={160}
              stroke="#1d4ed8"
              strokeDasharray="3 3"
              strokeWidth={1}
            />
            <text x={240} y={182} textAnchor="middle" className="fill-slate-500 text-[10px]">
              Index componentă singulară (i) — click pe punct pentru selectare k
            </text>
          </svg>
        </section>

        <section className="border border-slate-200 bg-white p-5">
          <div className="flex items-baseline justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Varianța Explicată Acumulată (EVR)</h3>
            <span className="text-xs font-mono tabular-nums text-blue-700">k = {k} → {cumEvrAtK.toFixed(1)}%</span>
          </div>
          <svg viewBox="0 0 460 190" className="w-full h-48" role="img" aria-label="Grafic varianță cumulată EVR">
            {[0, 0.5, 0.9, 0.95, 1].map((t) => {
              const y = 160 - t * 135;
              const isThresh = t === 0.9 || t === 0.95;
              return (
                <g key={t}>
                  <line
                    x1={38}
                    y1={y}
                    x2={445}
                    y2={y}
                    stroke={t === 0.95 ? '#059669' : t === 0.9 ? '#d97706' : '#e2e8f0'}
                    strokeDasharray={isThresh ? '4 3' : undefined}
                    strokeWidth={1}
                  />
                  <text x={32} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                    {Math.round(t * 100)}%
                  </text>
                </g>
              );
            })}
            <polyline
              fill="none"
              stroke="#0f766e"
              strokeWidth={2}
              points={Array.from(model.cumEvr)
                .map((c, i) => {
                  const x = 44 + (i / Math.max(1, nBars - 1)) * 392;
                  const y = 160 - c * 135;
                  return `${x},${y}`;
                })
                .join(' ')}
            />
            {Array.from(model.cumEvr).map((c, i) => {
              const x = 44 + (i / Math.max(1, nBars - 1)) * 392;
              const y = 160 - c * 135;
              return (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={i + 1 === k ? 4.5 : 2.3}
                  fill={i + 1 === k ? '#1d4ed8' : '#0f766e'}
                  className="cursor-pointer"
                  onClick={() => setK(i + 1)}
                />
              );
            })}
            <text x={240} y={182} textAnchor="middle" className="fill-slate-500 text-[10px]">
              Număr de componente reținute (k) · praguri: 90% (k={model.k90}), 95% (k={model.k95})
            </text>
          </svg>
        </section>
      </div>
    </div>
  );
};
