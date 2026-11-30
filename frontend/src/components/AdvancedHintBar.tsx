import React from 'react';
import { Settings, SlidersHorizontal } from 'lucide-react';
import { useUiPreferences } from '../context/UiPreferencesContext';

interface AdvancedHintBarProps {
  /** Concise list of what advanced tools are available on this page */
  summary: string;
}

export const AdvancedHintBar: React.FC<AdvancedHintBarProps> = ({ summary }) => {
  const { prefs, setShowAdvancedDetails, openSettings } = useUiPreferences();

  if (prefs.showAdvancedDetails) return null;

  return (
    <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between rounded-2xl border border-slate-200/80 bg-white/80 px-4 py-3 text-xs text-slate-600">
      <div className="flex items-center gap-2 min-w-0">
        <SlidersHorizontal className="h-3.5 w-3.5 text-teal-600 shrink-0" />
        <span className="truncate">
          <strong className="font-semibold text-slate-800">Simplified view</strong>
          <span className="mx-1.5 text-slate-300">•</span>
          <span>{summary}</span>
        </span>
      </div>
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={() => setShowAdvancedDetails(true)}
          className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 hover:text-slate-900 transition-colors cursor-pointer"
        >
          Show advanced view
        </button>
        <button
          type="button"
          onClick={openSettings}
          className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold text-teal-700 hover:bg-teal-50 transition-colors cursor-pointer"
        >
          <Settings className="h-3.5 w-3.5" />
          <span>Settings</span>
        </button>
      </div>
    </div>
  );
};
