/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useMemo, useState } from 'react';
import { Menu, X } from 'lucide-react';
import { buildDefaultDataset, MriSample } from './math/syntheticMri';
import { fitEigenModel } from './math/eigenProstate';
import { EigenSubspaceTab } from './components/EigenSubspaceTab';
import { SeparationLabTab } from './components/SeparationLabTab';
import { DecisionPlaneTab } from './components/DecisionPlaneTab';
import { AlgebraLabTab } from './components/AlgebraLabTab';
import { RepositoryTab } from './components/RepositoryTab';
import { UploadMriModal } from './components/UploadMriModal';

type TabId = 'eigen' | 'separation' | 'decision' | 'algebra' | 'repo';

const NAV_ITEMS: { id: TabId; label: string }[] = [
  { id: 'eigen', label: 'Eigen-Leziuni' },
  { id: 'separation', label: 'Separare RMN' },
  { id: 'decision', label: 'Plan Decizie' },
  { id: 'algebra', label: 'Algebră & SVD' },
  { id: 'repo', label: 'Repository' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('eigen');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [customSample, setCustomSample] = useState<MriSample | null>(null);

  // Deterministic dataset & fitted Eigen-lesions subspace
  const dataset = useMemo(() => buildDefaultDataset(), []);
  const model = useMemo(() => fitEigenModel(dataset.train), [dataset.train]);

  const [k, setK] = useState<number>(() => Math.min(model.k95, 8));
  const [thetaSubspace, setThetaSubspace] = useState<number>(4.5);
  const [thetaId, setThetaId] = useState<number>(1.05);

  const handleSelectTab = (id: TabId) => {
    setActiveTab(id);
    setMobileMenuOpen(false);
  };

  const handleUploadSample = (sample: MriSample) => {
    setCustomSample(sample);
    setActiveTab('decision');
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-8 px-4 sm:px-6">
          {/* Zone 1: Single wordmark */}
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              handleSelectTab('eigen');
            }}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            EigenProstate
          </a>

          {/* Zone 2: 5 concise single-line nav links */}
          <nav className="hidden md:flex items-center gap-6" aria-label="Navigație principală">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectTab(item.id)}
                  className={`py-1 text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                    active
                      ? 'border-blue-700 text-blue-700'
                      : 'border-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action + mobile menu button */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              className="px-4 py-2 text-xs font-medium text-white bg-blue-700 hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0"
            >
              Încarcă RMN
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Deschide meniul"
              aria-expanded={mobileMenuOpen}
              className="md:hidden p-2 text-slate-600 hover:text-slate-900 border border-slate-200"
            >
              {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile navigation drawer */}
        {mobileMenuOpen && (
          <nav className="md:hidden border-t border-slate-200 bg-white px-4 py-2 flex flex-col gap-1" aria-label="Meniu mobil">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelectTab(item.id)}
                  className={`py-2.5 px-2 text-left text-sm font-medium border-b border-slate-100 last:border-b-0 ${
                    active ? 'text-blue-700 font-semibold' : 'text-slate-700'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        )}
      </header>

      {/* Main Content Container */}
      <main id="top" className="mx-auto w-full max-w-[1360px] flex-1 px-4 sm:px-6 py-6 sm:py-8">
        {/* Quiet editorial heading */}
        <div className="mb-6 flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-slate-200">
          <div>
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-slate-900 text-balance">
              Analiză spectrală și separarea semnalelor RMN prostatice (PIRADS 4)
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-500">
              Turk & Pentland (Eigenfaces, 1991) · Cursul 9: Pseudoinversa Moore–Penrose, PCA/SVD, Robust PCA, NMF și HOSVD
            </p>
          </div>
          {customSample && (
            <button
              type="button"
              onClick={() => setCustomSample(null)}
              className="self-start sm:self-auto text-xs text-slate-600 hover:text-red-700 underline underline-offset-2 whitespace-nowrap shrink-0"
            >
              Elimină imaginea încărcată
            </button>
          )}
        </div>

        {activeTab === 'eigen' && (
          <EigenSubspaceTab
            model={model}
            testSamples={dataset.test}
            k={k}
            setK={setK}
            thetaSubspace={thetaSubspace}
            thetaId={thetaId}
            customSample={customSample}
          />
        )}
        {activeTab === 'separation' && <SeparationLabTab />}
        {activeTab === 'decision' && (
          <DecisionPlaneTab
            model={model}
            testSamples={dataset.test}
            k={k}
            thetaSubspace={thetaSubspace}
            setThetaSubspace={setThetaSubspace}
            thetaId={thetaId}
            setThetaId={setThetaId}
            customSample={customSample}
          />
        )}
        {activeTab === 'algebra' && <AlgebraLabTab model={model} />}
        {activeTab === 'repo' && <RepositoryTab />}
      </main>

      {/* Quiet Academic Footer */}
      <footer className="border-t border-slate-200 bg-white mt-auto">
        <div className="mx-auto max-w-[1360px] px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Proiect academic de algebră liniară (fantome RMN sintetice pentru validare numerică — nu constituie instrument clinic de diagnostic).
          </span>
          <span className="font-mono text-slate-400">
            M = {dataset.train.length} · n = 1024 · T2 / DWI / ADC / DCE
          </span>
        </div>
      </footer>

      <UploadMriModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploadSample={handleUploadSample}
      />
    </div>
  );
}
