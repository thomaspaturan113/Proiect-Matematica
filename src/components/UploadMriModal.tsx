import React, { useRef, useState } from 'react';
import { Upload, X } from 'lucide-react';
import { IMG_SIZE, MriSample, NUM_PIXELS } from '../math/syntheticMri';

interface UploadMriModalProps {
  open: boolean;
  onClose: () => void;
  onUploadSample: (sample: MriSample) => void;
}

export const UploadMriModal: React.FC<UploadMriModalProps> = ({ open, onClose, onUploadSample }) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    setError(null);
    if (!file.type.startsWith('image/')) {
      setError('Selectați un fișier imagine valid (PNG, JPG, WebP).');
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = IMG_SIZE;
        canvas.height = IMG_SIZE;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          setError('Nu s-a putut procesa imaginea în browser.');
          return;
        }
        ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);
        const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
        const gray = new Float64Array(NUM_PIXELS);
        for (let i = 0; i < NUM_PIXELS; i++) {
          const r = rgba[i * 4];
          const g = rgba[i * 4 + 1];
          const b = rgba[i * 4 + 2];
          gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
        }

        const sample: MriSample = {
          id: `uploaded-${Date.now()}`,
          title: `RMN Încărcat: ${file.name.slice(0, 20)}`,
          category: 'unknown_pirads4',
          image: gray,
          sequences: { T2: gray, DWI: gray, ADC: gray, DCE: gray },
          components: {
            base: gray,
            inflammation: new Float64Array(NUM_PIXELS),
            hyperplasiaOrTumor: new Float64Array(NUM_PIXELS),
            noise: new Float64Array(NUM_PIXELS),
          },
          note: `Imagine externă redimensionată la ${IMG_SIZE}×${IMG_SIZE} grayscale pentru proiecție în subspațiul Eigen-leziuni.`,
        };
        onUploadSample(sample);
        onClose();
      };
      img.onerror = () => setError('Fișierul nu a putut fi decodat ca imagine.');
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="upload-mri-title"
    >
      <div className="w-full max-w-md border border-slate-200 bg-white p-6 space-y-5 shadow-lg">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 id="upload-mri-title" className="text-base font-semibold text-slate-900">
              Încarcă o secțiune RMN reală
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Imaginea (PNG/JPG) este convertită local în browser la 32×32 grayscale și proiectată imediat în subspațiul Eigen-leziuni. Nu se trimite niciun fișier pe server.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Închide fereastra"
            className="text-slate-400 hover:text-slate-700 p-1"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="w-full border border-dashed border-slate-300 bg-slate-50 hover:bg-blue-50 hover:border-blue-400 transition-colors p-8 flex flex-col items-center gap-2 text-center"
        >
          <Upload className="w-6 h-6 text-blue-700" />
          <span className="text-sm font-medium text-slate-800">Selectați un fișier PNG, JPG sau WebP</span>
          <span className="text-xs text-slate-500">Procesare exclusiv client-side</span>
        </button>

        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />

        {error && (
          <div className="border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
            {error}
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 text-xs font-medium text-slate-600 hover:text-slate-900 border border-slate-200"
          >
            Anulează
          </button>
        </div>
      </div>
    </div>
  );
};
