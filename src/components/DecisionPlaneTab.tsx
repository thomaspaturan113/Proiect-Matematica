import React, { useMemo, useState } from 'react';
import {
  EigenModel,
  classifyImage,
  evaluateModel,
} from '../math/eigenProstate';
import { MriSample } from '../math/syntheticMri';
import { MriCanvas } from './MriCanvas';

interface DecisionPlaneTabProps {
  model: EigenModel;
  testSamples: MriSample[];
  k: number;
  thetaSubspace: number;
  setThetaSubspace: (v: number) => void;
  thetaId: number;
  setThetaId: (v: number) => void;
  customSample: MriSample | null;
}

function getCategoryColor(cat: MriSample['category']): string {
  switch (cat) {
    case 'benign':
      return '#059669';
    case 'inflammation':
      return '#d97706';
    case 'malignant':
      return '#dc2626';
    case 'unknown_pirads4':
      return '#1d4ed8';
    case 'non_prostate':
      return '#475569';
  }
}

export const DecisionPlaneTab: React.FC<DecisionPlaneTabProps> = ({
  model,
  testSamples,
  k,
  thetaSubspace,
  setThetaSubspace,
  thetaId,
  setThetaId,
  customSample,
}) => {
  const allSamples = useMemo(
    () => (customSample ? [customSample, ...testSamples] : testSamples),
    [customSample, testSamples]
  );

  const predictions = useMemo(
    () =>
      allSamples.map((s) => ({
        sample: s,
        pred: classifyImage(model, s.id, s.image, k, thetaSubspace, thetaId, s.groundTruthClass),
      })),
    [allSamples, model, k, thetaSubspace, thetaId]
  );

  const [selectedId, setSelectedId] = useState<string>(allSamples[0]?.id ?? '');
  const [zoomSubspace, setZoomSubspace] = useState<boolean>(false);
  const selectedEntry = useMemo(
    () => predictions.find((p) => p.sample.id === selectedId) ?? predictions[0],
    [predictions, selectedId]
  );

  const evalSummary = useMemo(
    () => evaluateModel(model, testSamples, k, thetaSubspace, thetaId),
    [model, testSamples, k, thetaSubspace, thetaId]
  );

  // Dynamic plot bounds (full view shows artifacts, zoomed view inspects prostate classes)
  const maxX = zoomSubspace
    ? Math.max(2.2, ...predictions.filter((p) => p.sample.category !== 'non_prostate').map((p) => p.pred.dSubspace * 1.25))
    : Math.max(thetaSubspace * 1.35, ...predictions.map((p) => p.pred.dSubspace * 1.08), 8);
  const maxY = zoomSubspace
    ? Math.max(thetaId * 1.4, ...predictions.filter((p) => p.sample.category !== 'non_prostate').map((p) => p.pred.epsMin * 1.25), 2.0)
    : Math.max(thetaId * 1.35, ...predictions.map((p) => p.pred.epsMin * 1.08), 4.0);

  const plotW = 540;
  const plotH = 310;
  const padL = 50;
  const padR = 20;
  const padT = 20;
  const padB = 42;
  const innerW = plotW - padL - padR;
  const innerH = plotH - padT - padB;

  const toX = (d: number) => padL + (Math.min(d, maxX) / maxX) * innerW;
  const toY = (e: number) => padT + innerH - (Math.min(e, maxY) / maxY) * innerH;

  return (
    <div className="space-y-6">
      {/* Top metrics & thresholds */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-8 border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Planul de Decizie Tripartit (Turk & Pentland, Curs 9 §9.9)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Axa X: distanța față de subspațiu d_sub = ‖x − x̂‖₂ · Axa Y: distanța de clasificare ε_min = min‖z − zᵢ‖₂
              </p>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex items-center p-0.5 bg-slate-100 text-xs">
                <button
                  type="button"
                  onClick={() => setZoomSubspace(false)}
                  className={`px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
                    !zoomSubspace ? 'bg-white text-slate-900 border border-slate-200' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Complet
                </button>
                <button
                  type="button"
                  onClick={() => setZoomSubspace(true)}
                  className={`px-2.5 py-1 font-medium transition-colors whitespace-nowrap ${
                    zoomSubspace ? 'bg-white text-blue-700 border border-slate-200' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Zoom Clase
                </button>
              </div>
              <span className="text-xs font-mono tabular-nums text-blue-700 whitespace-nowrap">
                Test (k={k}): {evalSummary.labeledCorrect}/{evalSummary.labeledTotal} ({evalSummary.labeledAccuracy.toFixed(0)}%)
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${plotW} ${plotH}`} className="w-full h-auto border border-slate-100 bg-slate-50/40" role="img" aria-label="Plan de decizie Turk și Pentland">
            {/* Region shading */}
            <rect
              x={toX(thetaSubspace)}
              y={padT}
              width={Math.max(0, padL + innerW - toX(thetaSubspace))}
              height={innerH}
              fill="#f1f5f9"
              opacity={0.9}
            />
            <rect
              x={padL}
              y={padT}
              width={Math.max(0, toX(thetaSubspace) - padL)}
              height={Math.max(0, toY(thetaId) - padT)}
              fill="#eff6ff"
              opacity={0.75}
            />
            <rect
              x={padL}
              y={toY(thetaId)}
              width={Math.max(0, toX(thetaSubspace) - padL)}
              height={Math.max(0, padT + innerH - toY(thetaId))}
              fill="#ecfdf5"
              opacity={0.55}
            />

            {/* Gridlines */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <line
                  x1={padL}
                  y1={padT + innerH * t}
                  x2={padL + innerW}
                  y2={padT + innerH * t}
                  stroke="#e2e8f0"
                  strokeWidth={1}
                />
                <text x={padL - 8} y={padT + innerH * t + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                  {(maxY * (1 - t)).toFixed(1)}
                </text>
                <line
                  x1={padL + innerW * t}
                  y1={padT}
                  x2={padL + innerW * t}
                  y2={padT + innerH}
                  stroke="#e2e8f0"
                  strokeWidth={1}
                />
                <text x={padL + innerW * t} y={padT + innerH + 15} textAnchor="middle" className="fill-slate-400 text-[10px] font-mono">
                  {(maxX * t).toFixed(1)}
                </text>
              </g>
            ))}

            {/* Threshold lines */}
            <line
              x1={toX(thetaSubspace)}
              y1={padT}
              x2={toX(thetaSubspace)}
              y2={padT + innerH}
              stroke="#334155"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />
            <line
              x1={padL}
              y1={toY(thetaId)}
              x2={toX(thetaSubspace)}
              y2={toY(thetaId)}
              stroke="#1d4ed8"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />

            {/* Region labels (positioned clear of data clusters) */}
            <text x={padL + 8} y={padT + 15} className="fill-blue-800 text-[10px] font-medium">
              Ambiguu / Necunoscut (PIRADS 4)
            </text>
            <text
              x={Math.min(padL + innerW - 8, toX(thetaSubspace) - 8)}
              y={Math.min(padT + innerH - 10, toY(thetaId) + 16)}
              textAnchor="end"
              className="fill-emerald-800 text-[10px] font-medium"
            >
              Clasă Recunoscută
            </text>
            {!zoomSubspace && (
              <text x={padL + innerW - 8} y={padT + 15} textAnchor="end" className="fill-slate-600 text-[10px] font-medium">
                Non-Prostată / Artefact
              </text>
            )}

            {/* Points */}
            {predictions
              .filter(({ sample }) => !zoomSubspace || sample.category !== 'non_prostate')
              .map(({ sample, pred }) => {
              const cx = toX(pred.dSubspace);
              const cy = toY(pred.epsMin);
              const color = getCategoryColor(sample.category);
              const isSelected = sample.id === selectedEntry.sample.id;
              return (
                <g
                  key={sample.id}
                  onClick={() => setSelectedId(sample.id)}
                  className="cursor-pointer"
                  role="button"
                  tabIndex={0}
                  aria-label={`Selectează ${sample.title}`}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') setSelectedId(sample.id);
                  }}
                >
                  {isSelected && <circle cx={cx} cy={cy} r={9.5} fill="none" stroke="#0f172a" strokeWidth={1.5} />}
                  <circle cx={cx} cy={cy} r={5.5} fill={color} stroke="#ffffff" strokeWidth={1.2} />
                </g>
              );
            })}

            <text x={padL + innerW / 2} y={plotH - 8} textAnchor="middle" className="fill-slate-600 text-[11px]">
              Distanța față de subspațiu d_subspace (prag θ_sub = {thetaSubspace.toFixed(1)})
            </text>
            <text
              x={14}
              y={padT + innerH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${padT + innerH / 2})`}
              className="fill-slate-600 text-[11px]"
            >
              Distanța NN ε_min (prag θ_id = {thetaId.toFixed(1)})
            </text>
          </svg>

          {/* Unboxed legend */}
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-600 pt-1">
            <span><strong className="text-emerald-700">●</strong> Benign (BPH)</span>
            <span><strong className="text-amber-600">●</strong> Inflamație</span>
            <span><strong className="text-red-600">●</strong> Malign (PCa)</span>
            <span><strong className="text-blue-700">●</strong> PIRADS 4 Ambiguu</span>
            <span><strong className="text-slate-600">●</strong> Non-Prostată / Artefact</span>
          </div>

          {/* Threshold Sliders */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 pt-4 border-t border-slate-100">
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="theta-sub-slider" className="font-medium text-slate-700">
                  Prag respingere artefacte (θ_sub)
                </label>
                <span className="font-mono tabular-nums text-slate-900">{thetaSubspace.toFixed(2)}</span>
              </div>
              <input
                id="theta-sub-slider"
                type="range"
                min={1.0}
                max={12.0}
                step={0.1}
                value={thetaSubspace}
                onChange={(e) => setThetaSubspace(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <label htmlFor="theta-id-slider" className="font-medium text-slate-700">
                  Prag caz necunoscut / ambiguu (θ_id)
                </label>
                <span className="font-mono tabular-nums text-blue-700">{thetaId.toFixed(2)}</span>
              </div>
              <input
                id="theta-id-slider"
                type="range"
                min={0.3}
                max={5.0}
                step={0.05}
                value={thetaId}
                onChange={(e) => setThetaId(Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>
        </section>

        {/* Inspector for selected sample */}
        <aside className="lg:col-span-4 border border-slate-200 bg-white p-5 space-y-4">
          <div>
            <div className="text-xs text-slate-500">Inspecție caz selectat</div>
            <h3 className="text-base font-semibold text-slate-900 mt-0.5">{selectedEntry.sample.title}</h3>
            <p className="text-xs text-slate-600 mt-1">{selectedEntry.sample.note}</p>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <MriCanvas
              data={selectedEntry.sample.image}
              size={128}
              colormap="gray"
              label="Original (x)"
              sublabel={selectedEntry.sample.category.replace('_', ' ')}
            />
            <MriCanvas
              data={selectedEntry.pred.reconstructed}
              size={128}
              colormap="gray"
              label="Proiecție (x̂)"
              sublabel={`PSNR ${selectedEntry.pred.psnr.toFixed(1)} dB`}
            />
          </div>

          <div className="border-t border-slate-100 pt-3 space-y-2 text-xs">
            <div className="flex justify-between gap-2">
              <span className="text-slate-500">Decizie algoritm</span>
              <span className="font-semibold text-slate-900 text-right">{selectedEntry.pred.label}</span>
            </div>
            <div className="flex justify-between font-mono tabular-nums">
              <span className="text-slate-500 font-sans">Vecin apropiat</span>
              <span className="text-slate-800">{selectedEntry.pred.nearestTrainTitle}</span>
            </div>
            <div className="flex justify-between font-mono tabular-nums">
              <span className="text-slate-500 font-sans">d_subspace = ‖x − x̂‖₂</span>
              <span className={selectedEntry.pred.dSubspace >= thetaSubspace ? 'text-slate-900 font-semibold' : 'text-emerald-700'}>
                {selectedEntry.pred.dSubspace.toFixed(3)}
              </span>
            </div>
            <div className="flex justify-between font-mono tabular-nums">
              <span className="text-slate-500 font-sans">ε_min = min‖z − zᵢ‖₂</span>
              <span className={selectedEntry.pred.epsMin >= thetaId ? 'text-blue-700 font-semibold' : 'text-emerald-700'}>
                {selectedEntry.pred.epsMin.toFixed(3)}
              </span>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-3 space-y-1.5">
            <div className="text-xs font-medium text-slate-700">Distanțe pe clase</div>
            {(
              [
                ['Benign (BPH)', selectedEntry.pred.classDistances.benign, 'bg-emerald-600'],
                ['Inflamație', selectedEntry.pred.classDistances.inflammation, 'bg-amber-500'],
                ['Malign (PCa)', selectedEntry.pred.classDistances.malignant, 'bg-red-600'],
              ] as const
            ).map(([label, d, barColor]) => {
              const pct = Math.min(100, (d / Math.max(maxY, 1)) * 100);
              return (
                <div key={label} className="space-y-0.5">
                  <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-600">
                    <span className="font-sans">{label}</span>
                    <span>{d.toFixed(3)}</span>
                  </div>
                  <div className="h-1.5 w-full bg-slate-100 overflow-hidden">
                    <div className={`h-full ${barColor}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </aside>
      </div>

      {/* Bottom Row: Accuracy vs k & Confusion Matrix (Course 9 §9.10) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="border border-slate-200 bg-white p-5">
          <div className="flex items-baseline justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Acuratețea Clasificării în Funcție de k</h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">9 cazuri test etichetate</span>
          </div>
          <svg viewBox="0 0 460 180" className="w-full h-44" role="img" aria-label="Acuratețe în funcție de numărul de componente k">
            {[0, 25, 50, 75, 100].map((v) => {
              const y = 148 - (v / 100) * 124;
              return (
                <g key={v}>
                  <line x1={38} y1={y} x2={442} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                  <text x={32} y={y + 4} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
                    {v}%
                  </text>
                </g>
              );
            })}
            <polyline
              fill="none"
              stroke="#dc2626"
              strokeWidth={1.8}
              points={evalSummary.accuracyVsK
                .map((pt, idx) => {
                  const x = 44 + (idx / Math.max(1, evalSummary.accuracyVsK.length - 1)) * 392;
                  const y = 148 - (pt.accuracy / 100) * 124;
                  return `${x},${y}`;
                })
                .join(' ')}
            />
            {evalSummary.accuracyVsK.map((pt, idx) => {
              const x = 44 + (idx / Math.max(1, evalSummary.accuracyVsK.length - 1)) * 392;
              const y = 148 - (pt.accuracy / 100) * 124;
              return (
                <circle
                  key={pt.k}
                  cx={x}
                  cy={y}
                  r={pt.k === k ? 4.5 : 2.6}
                  fill={pt.k === k ? '#1d4ed8' : '#dc2626'}
                />
              );
            })}
            <text x={240} y={170} textAnchor="middle" className="fill-slate-500 text-[10px]">
              Număr de vectori proprii reținuți (k = 1…{evalSummary.accuracyVsK.length})
            </text>
          </svg>
        </section>

        <section className="border border-slate-200 bg-white p-5">
          <div className="flex items-baseline justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900">Matricea de Confuzie (k = {k})</h3>
            <span className="text-xs font-mono tabular-nums text-emerald-700">
              Acuratețe: {evalSummary.labeledAccuracy.toFixed(1)}%
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse text-center">
              <thead>
                <tr className="text-slate-600">
                  <th className="py-2 px-2 text-left font-medium">Real \ Prezis</th>
                  <th className="py-2 px-2 font-semibold">BPH</th>
                  <th className="py-2 px-2 font-semibold">Inflamație</th>
                  <th className="py-2 px-2 font-semibold">Malign</th>
                </tr>
              </thead>
              <tbody>
                {['BPH', 'Inflamație', 'Malign'].map((rowLabel, rIdx) => (
                  <tr key={rowLabel}>
                    <td className="py-3 px-2 text-left font-semibold text-slate-700 border-t border-slate-100">
                      {rowLabel}
                    </td>
                    {evalSummary.confusionMatrix[rIdx].map((val, cIdx) => {
                      const isDiag = rIdx === cIdx;
                      const bg =
                        val === 0
                          ? 'bg-slate-50 text-slate-400'
                          : isDiag
                          ? 'bg-blue-700 text-white font-semibold'
                          : 'bg-red-100 text-red-900 font-semibold';
                      return (
                        <td
                          key={cIdx}
                          className={`py-3 px-4 border border-white font-mono tabular-nums ${bg}`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
