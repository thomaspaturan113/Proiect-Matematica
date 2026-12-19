import React, { useMemo, useState } from 'react';
import { computePearsonCorr, computeRelativeError } from '../math/linalg';
import {
  separateNMF,
  separateRobustPCA,
  separateSVD,
  separateTensorHOSVD,
} from '../math/separations';
import {
  MriSequence,
  SEQUENCE_INFO,
  generateMriSample,
} from '../math/syntheticMri';
import { MriCanvas } from './MriCanvas';

export const SeparationLabTab: React.FC = () => {
  const [sequence, setSequence] = useState<MriSequence>('T2');
  const [inflStrength, setInflStrength] = useState(1.0);
  const [tumorStrength, setTumorStrength] = useState(1.1);
  const [noiseSigma, setNoiseSigma] = useState(0.025);
  const [svdRank, setSvdRank] = useState(3);
  const [lambdaScale, setLambdaScale] = useState(1.35);
  const [nmfRank, setNmfRank] = useState(3);

  const sample = useMemo(
    () =>
      generateMriSample({
        id: 'pirads4-sim',
        title: 'PIRADS 4 Suprapus (A = I + H + E)',
        category: 'malignant',
        seed: 2026,
        overlap: true,
        inflStrength,
        tumorStrength,
        noiseSigma,
      }),
    [inflStrength, tumorStrength, noiseSigma]
  );

  const activeImage = sample.sequences[sequence];

  const svdRes = useMemo(() => separateSVD(activeImage, svdRank), [activeImage, svdRank]);
  const rpcaRes = useMemo(
    () => separateRobustPCA(activeImage, lambdaScale, 36, 1.5e-4),
    [activeImage, lambdaScale]
  );
  const nmfRes = useMemo(() => separateNMF(activeImage, nmfRank, 75), [activeImage, nmfRank]);
  const hosvdRes = useMemo(() => separateTensorHOSVD(sample.sequences), [sample.sequences]);

  // Correlation with true lesion+inflammation intensity map (for T2 reference)
  const lesionMagnitudeGT = useMemo(() => {
    const out = new Float64Array(sample.image.length);
    for (let i = 0; i < out.length; i++) {
      out[i] = Math.abs(sample.components.inflammation[i]) + Math.abs(sample.components.hyperplasiaOrTumor[i]);
    }
    return out;
  }, [sample]);

  const svdCorr = Math.abs(computePearsonCorr(svdRes.residual.map(Math.abs), lesionMagnitudeGT));
  const rpcaCorr = Math.abs(computePearsonCorr(rpcaRes.sparseAbs, lesionMagnitudeGT));
  const hosvdAnomalyCorr = Math.max(
    ...hosvdRes.modeMaps.slice(1).map((m) => Math.abs(computePearsonCorr(m, lesionMagnitudeGT)))
  );
  const bestHosvdIdx = (() => {
    let bestI = 1;
    let bestC = -1;
    for (let i = 1; i < hosvdRes.modeMaps.length; i++) {
      const c = Math.abs(computePearsonCorr(hosvdRes.modeMaps[i], lesionMagnitudeGT));
      if (c > bestC) {
        bestC = c;
        bestI = i;
      }
    }
    return bestI;
  })();

  const combinedSvdRec = useMemo(() => {
    const out = new Float64Array(activeImage.length);
    for (let i = 0; i < out.length; i++) out[i] = svdRes.dominant[i] + svdRes.residual[i];
    return out;
  }, [activeImage.length, svdRes]);

  const combinedRpcaRec = useMemo(() => {
    const out = new Float64Array(activeImage.length);
    for (let i = 0; i < out.length; i++) out[i] = rpcaRes.lowRank[i] + rpcaRes.sparse[i];
    return out;
  }, [activeImage.length, rpcaRes]);

  return (
    <div className="space-y-6">
      {/* Parameter Console */}
      <section className="border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Separarea Matematică a Semnalelor RMN: A = I + H + E (Curs 9 §Temă de Cercetare)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {SEQUENCE_INFO[sequence].clinicalNote}
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100">
            {(['T2', 'DWI', 'ADC', 'DCE'] as MriSequence[]).map((seq) => (
              <button
                key={seq}
                type="button"
                onClick={() => setSequence(seq)}
                className={`px-3 py-1.5 text-xs font-mono font-medium transition-colors ${
                  sequence === seq
                    ? 'bg-white text-blue-700 border border-slate-200'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {seq}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-5 pt-4">
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <label htmlFor="infl-slider" className="text-slate-700">Inflamație (α_I)</label>
              <span className="font-mono tabular-nums text-slate-900">{inflStrength.toFixed(2)}</span>
            </div>
            <input
              id="infl-slider"
              type="range"
              min={0}
              max={1.8}
              step={0.05}
              value={inflStrength}
              onChange={(e) => setInflStrength(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <label htmlFor="tumor-slider" className="text-slate-700">Tumoră / PCa (α_H)</label>
              <span className="font-mono tabular-nums text-slate-900">{tumorStrength.toFixed(2)}</span>
            </div>
            <input
              id="tumor-slider"
              type="range"
              min={0}
              max={1.8}
              step={0.05}
              value={tumorStrength}
              onChange={(e) => setTumorStrength(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <label htmlFor="noise-slider" className="text-slate-700">Zgomot (σ_E)</label>
              <span className="font-mono tabular-nums text-slate-900">{noiseSigma.toFixed(3)}</span>
            </div>
            <input
              id="noise-slider"
              type="range"
              min={0}
              max={0.08}
              step={0.005}
              value={noiseSigma}
              onChange={(e) => setNoiseSigma(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <label htmlFor="svd-split" className="text-slate-700">Prag moduri SVD (r₀)</label>
              <span className="font-mono tabular-nums text-blue-700">r₀ = {svdRank}</span>
            </div>
            <input
              id="svd-split"
              type="range"
              min={1}
              max={10}
              step={1}
              value={svdRank}
              onChange={(e) => setSvdRank(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <label htmlFor="rpca-lam" className="text-slate-700">RPCA λ / (1/√n)</label>
              <span className="font-mono tabular-nums text-blue-700">{lambdaScale.toFixed(2)}</span>
            </div>
            <input
              id="rpca-lam"
              type="range"
              min={0.5}
              max={1.8}
              step={0.05}
              value={lambdaScale}
              onChange={(e) => setLambdaScale(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>
      </section>

      {/* Row 1: Ground Truth Additive Decomposition */}
      <section className="border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
          <h3 className="text-sm font-semibold text-slate-900">
            Referință Fizică Sintetică: Secțiunea Observată ({sequence}) și Componentele Ground Truth
          </h3>
          <span className="text-xs text-slate-500">
            Model generativ cunoscut exact pentru validare cantitativă
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-4">
          <MriCanvas data={sample.sequences.T2} size={132} colormap="gray" label="T2W (Anatomie)" sublabel="hiposemnal tumoră" />
          <MriCanvas data={sample.sequences.DWI} size={132} colormap="inferno" label="DWI (Difuzie)" sublabel="hipersemnal focal" />
          <MriCanvas data={sample.sequences.ADC} size={132} colormap="gray" label="ADC (Harta D)" sublabel="restricție întunecată" />
          <MriCanvas data={sample.sequences.DCE} size={132} colormap="inferno" label="DCE (Contrast)" sublabel="captare dinamică" />
          <MriCanvas
            data={sample.components.inflammation}
            size={132}
            colormap="diverging"
            symmetric
            label="Ground Truth I"
            sublabel="proces inflamator"
          />
          <MriCanvas
            data={sample.components.hyperplasiaOrTumor}
            size={132}
            colormap="diverging"
            symmetric
            label="Ground Truth H"
            sublabel="tumoră + BPH"
          />
        </div>
      </section>

      {/* Row 2: The 4 Course 9 Methods Side by Side */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* 1. SVD Mode Partitioning */}
        <section className="border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">01. Descompunerea SVD (Moduri Singulare)</h3>
              <p className="text-xs text-slate-500 font-mono">A = Σ(k≤{svdRank}) σₖuₖvₖᵀ + Σ(k&gt;{svdRank}) σₖuₖvₖᵀ</p>
            </div>
            <span className="text-xs font-mono tabular-nums text-blue-700">
              EVR {(svdRes.energyRetained * 100).toFixed(1)}%
            </span>
          </div>
          <div className="grid grid-cols-3 gap-4">
            <MriCanvas data={activeImage} size={136} colormap="gray" label={`Observat (${sequence})`} sublabel="matrice 32×32" />
            <MriCanvas data={svdRes.dominant} size={136} colormap="gray" label={`Dominant (k≤${svdRank})`} sublabel="anatomie globală" />
            <MriCanvas
              data={svdRes.residual.map(Math.abs)}
              size={136}
              colormap="inferno"
              label={`Reziduu |k>${svdRank}|`}
              sublabel={`corelație r = ${svdCorr.toFixed(2)}`}
            />
          </div>
        </section>

        {/* 2. Robust PCA (IALM) */}
        <section className="border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">02. Robust PCA (IALM: Low-Rank + Sparse)</h3>
              <p className="text-xs text-slate-500 font-mono">min ‖L‖* + λ‖S‖₁ s.t. A = L + S</p>
            </div>
            <span className="text-xs font-mono tabular-nums text-blue-700">
              rang(L)={rpcaRes.effectiveRankL} · {rpcaRes.iterations} it.
            </span>
          </div>
          <div className="grid grid-cols-3 gap-4">
            <MriCanvas data={rpcaRes.lowRank} size={136} colormap="gray" label="Rang Redus (L)" sublabel="fond benign neted" />
            <MriCanvas
              data={rpcaRes.sparseAbs}
              size={136}
              colormap="inferno"
              label="Componenta Rară |S|"
              sublabel={`sparsity ${(rpcaRes.sparseRatio * 100).toFixed(1)}%`}
            />
            <MriCanvas
              data={rpcaRes.sparse}
              size={136}
              colormap="diverging"
              symmetric
              label="Semn S (+ / −)"
              sublabel={`corelație r = ${rpcaCorr.toFixed(2)}`}
            />
          </div>
        </section>

        {/* 3. Tensor HOSVD */}
        <section className="border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">03. Model Tensorial HOSVD (Mod-3: Secvențe)</h3>
              <p className="text-xs text-slate-500 font-mono">𝒳 ∈ ℝ^(32×32×4) · [T2, DWI, ADC, DCE]</p>
            </div>
            <span className="text-xs font-mono tabular-nums text-blue-700">
              mod {bestHosvdIdx + 1} · r = {hosvdAnomalyCorr.toFixed(2)}
            </span>
          </div>
          <div className="grid grid-cols-4 gap-3">
            {hosvdRes.modeMaps.map((m, idx) => (
              <MriCanvas
                key={idx}
                data={m}
                size={110}
                colormap={idx === 0 ? 'gray' : 'diverging'}
                symmetric={idx > 0}
                label={`Mod ${idx + 1}`}
                sublabel={`EVR ${(hosvdRes.mode3Evr[idx] * 100).toFixed(1)}%`}
              />
            ))}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-slate-500">
            Valori singulare mod-3: [{Array.from(hosvdRes.mode3SingularValues).map((s) => s.toFixed(2)).join(', ')}]
          </div>
        </section>

        {/* 4. NMF (Lee-Seung) */}
        <section className="border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">04. Factorizare Nenegativă (NMF: Lee–Seung)</h3>
              <p className="text-xs text-slate-500 font-mono">A ≈ WH, W ≥ 0, H ≥ 0 (rang = {nmfRank})</p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              <label htmlFor="nmf-rank" className="text-slate-600">Rang</label>
              <select
                id="nmf-rank"
                value={nmfRank}
                onChange={(e) => setNmfRank(Number(e.target.value))}
                className="border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-xs"
              >
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
              </select>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-4">
            {nmfRes.components.slice(0, 3).map((comp, idx) => (
              <MriCanvas
                key={idx}
                data={comp}
                size={136}
                colormap="viridis"
                label={`Factor NMF #${idx + 1}`}
                sublabel="≥ 0 (fără anulări)"
              />
            ))}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-slate-500">
            Eroare relativă: {(nmfRes.relativeError * 100).toFixed(2)}% · min(W)={nmfRes.minW.toExponential(1)}, min(H)={nmfRes.minH.toExponential(1)}
          </div>
        </section>
      </div>

      {/* Comparative Quantitative Metrics Table */}
      <section className="border border-slate-200 bg-white overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
              <th className="py-2.5 px-4 font-semibold">Metodă Matematică</th>
              <th className="py-2.5 px-4 font-semibold">Constrângere / Regularizare</th>
              <th className="py-2.5 px-4 font-semibold text-right">Eroare Reconstrucție</th>
              <th className="py-2.5 px-4 font-semibold text-right">Corelație cu |I|+|H|</th>
              <th className="py-2.5 px-4 font-semibold">Observație Clinică</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            <tr>
              <td className="py-2.5 px-4 font-medium text-slate-900">SVD (k = {svdRank})</td>
              <td className="py-2.5 px-4 font-mono text-slate-600">ortogonalitate U, V</td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">
                {(computeRelativeError(activeImage, combinedSvdRec) * 100).toExponential(1)}%
              </td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">{svdCorr.toFixed(3)}</td>
              <td className="py-2.5 px-4 text-slate-600">Permite anulări negative; bun pentru compresie globală.</td>
            </tr>
            <tr>
              <td className="py-2.5 px-4 font-medium text-slate-900">Robust PCA (IALM)</td>
              <td className="py-2.5 px-4 font-mono text-slate-600">‖L‖* + λ‖S‖₁</td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">
                {(computeRelativeError(activeImage, combinedRpcaRec) * 100).toFixed(3)}%
              </td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right font-semibold text-blue-700">{rpcaCorr.toFixed(3)}</td>
              <td className="py-2.5 px-4 text-slate-600">Izolează eficient focare compacte de fondul anatomic.</td>
            </tr>
            <tr>
              <td className="py-2.5 px-4 font-medium text-slate-900">Tensor HOSVD (Mod-3)</td>
              <td className="py-2.5 px-4 font-mono text-slate-600">cuplaj T2/DWI/ADC/DCE</td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">0.000% (complet)</td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right font-semibold text-blue-700">{hosvdAnomalyCorr.toFixed(3)}</td>
              <td className="py-2.5 px-4 text-slate-600">Exploatează contrastul complementar dintre 4 secvențe.</td>
            </tr>
            <tr>
              <td className="py-2.5 px-4 font-medium text-slate-900">NMF (Lee–Seung)</td>
              <td className="py-2.5 px-4 font-mono text-slate-600">W ≥ 0, H ≥ 0</td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">
                {(nmfRes.relativeError * 100).toFixed(2)}%
              </td>
              <td className="py-2.5 px-4 font-mono tabular-nums text-right text-slate-900">— (aditiv)</td>
              <td className="py-2.5 px-4 text-slate-600">Factori strict pozitivi, interpretabile ca fracții tisulare.</td>
            </tr>
          </tbody>
        </table>
      </section>
    </div>
  );
};
