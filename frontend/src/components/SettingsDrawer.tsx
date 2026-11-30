import React, { useEffect } from 'react';
import {
  X,
  Settings,
  Sliders,
  Scale,
  Sparkles,
  Eye,
  Layers,
  ExternalLink,
  RotateCcw,
  Check,
} from 'lucide-react';
import {
  useUiPreferences,
  type AdvancedNavTab,
  type NavTab,
} from '../context/UiPreferencesContext';
import { Badge, Button } from './ui/primitives';

interface SettingsDrawerProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
}

const ADVANCED_TABS_META: {
  id: AdvancedNavTab;
  label: string;
  description: string;
  icon: React.ReactNode;
}[] = [
  {
    id: 'explorer',
    label: 'Forecast Explorer',
    description: 'Interactive what-if scenario lab for enrolment, attendance & teaching days.',
    icon: <Sliders className="h-4 w-4 text-teal-600" />,
  },
  {
    id: 'comparison',
    label: 'Model Comparison',
    description: 'Rolling-origin backtests, MAE/WAPE accuracy matrix & weekly count benchmarks.',
    icon: <Scale className="h-4 w-4 text-blue-600" />,
  },
  {
    id: 'esoteric_forecast',
    label: 'Esoteric Forecasting',
    description: 'Higher-order rough-path, Hilbert phase & Hawkes recursive multi-step rollouts.',
    icon: <Sparkles className="h-4 w-4 text-purple-600" />,
  },
];

const PAGE_ADVANCED_HINTS: Record<NavTab, { title: string; items: string[] }> = {
  overview: {
    title: 'Overview',
    items: [
      'Forecasting model switcher (LightGBM, GLM, Seasonal Naive, TimesFM)',
      '80% / 95% interval toggle, 2Y–6Y window & quarterly aggregation',
      'Academic-year filter, monthly term bar chart & multi-year comparison chart',
    ],
  },
  data_explorer: {
    title: 'Data Explorer',
    items: [
      'Model family selector (Logistic MLE, Binomial, L1 Lasso, NegBin IRR) & P50/P75/P90 cutoff',
      'Full statistical regression table (β, Wald z, FDR q, AME, VIF) & CV ROC-AUC metrics',
      'Counterfactual log-odds simulator, ROC/calibration diagnostics & CSV export',
    ],
  },
  trends: {
    title: 'Trends & Insights',
    items: [
      'Side-by-side Provision & Category trend charts simultaneously',
      'LightGBM + MLForecast feature importance gain chart & predictor table',
    ],
  },
  telemetry: {
    title: 'Early-Warning Telemetry',
    items: [
      'All three monitors stacked simultaneously with mathematical module badges',
      'Rollout mode selector & Post-Hoc Residual Stacking Overlay (SHA-256 baseline)',
      'Sheaf Dirichlet energy strip & Retrospective Backfill / Vintage Causality Audit',
    ],
  },
  data: {
    title: 'Data Management',
    items: [
      'Synthetic Demonstration Data Generator (seed, years, volume, step-change)',
      'Model Governance, TimesFM license gate & small-group suppression controls',
      'Engine backend status, PII guardrail tester & reproducible run audit log',
    ],
  },
  explorer: {
    title: 'Forecast Explorer',
    items: ['Expanded month-by-month scenario comparison & parameter table'],
  },
  comparison: {
    title: 'Model Comparison',
    items: ['Weekly Count-Forecasting Benchmark Suite, NB2 IRR audit & DSL triage schedule'],
  },
  esoteric_forecast: {
    title: 'Esoteric Forecasting',
    items: [
      'Individual 13-module (f01–f13) toggle matrix & anti-bloat quarantine ledger',
      'Forward rough-path manifold charts & step-by-step diagnostic table',
    ],
  },
};

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({ activeTab, onSelectTab }) => {
  const {
    prefs,
    mode,
    isSettingsOpen,
    closeSettings,
    setShowAdvancedDetails,
    toggleAdvancedTab,
    applyPreset,
  } = useUiPreferences();

  useEffect(() => {
    if (!isSettingsOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeSettings();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isSettingsOpen, closeSettings]);

  if (!isSettingsOpen) return null;

  const currentHint = PAGE_ADVANCED_HINTS[activeTab];

  const handleApplyPreset = (preset: 'simplified' | 'advanced') => {
    applyPreset(preset);
    if (
      preset === 'simplified' &&
      (activeTab === 'explorer' || activeTab === 'comparison' || activeTab === 'esoteric_forecast')
    ) {
      onSelectTab('overview');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-drawer-title"
    >
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-slate-950/45 backdrop-blur-[2px] transition-opacity"
        onClick={closeSettings}
      />

      {/* Drawer Panel */}
      <aside className="relative z-10 flex h-full w-full max-w-md flex-col bg-white shadow-2xl border-l border-slate-200">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-teal-400">
              <Settings className="h-4 w-4" />
            </div>
            <div>
              <h2
                id="settings-drawer-title"
                className="font-display text-base font-extrabold text-slate-900"
              >
                Interface &amp; Advanced Settings
              </h2>
              <p className="text-xs text-slate-500">
                Choose what appears in navigation and on each page.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={closeSettings}
            aria-label="Close settings"
            className="rounded-xl p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-900 transition-colors cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Content */}
        <div className="flex-1 overflow-y-auto px-5 py-5 space-y-6">
          {/* 1. Experience Preset */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                View Mode
              </span>
              {mode === 'custom' && (
                <Badge variant="blue">Custom</Badge>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <button
                type="button"
                data-testid="preset-simplified-btn"
                onClick={() => handleApplyPreset('simplified')}
                className={`relative rounded-2xl border p-3.5 text-left transition-all cursor-pointer ${
                  mode === 'simplified'
                    ? 'border-teal-600 bg-teal-50/50 ring-2 ring-teal-500/20'
                    : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-display text-sm font-bold text-slate-900">Simplified</span>
                  {mode === 'simplified' && (
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-teal-600 text-white">
                      <Check className="h-3 w-3 stroke-[3]" />
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-[11px] text-slate-600 leading-relaxed">
                  Clean 5-tab bar and streamlined operational views on every page.
                </p>
              </button>

              <button
                type="button"
                data-testid="preset-advanced-btn"
                onClick={() => handleApplyPreset('advanced')}
                className={`relative rounded-2xl border p-3.5 text-left transition-all cursor-pointer ${
                  mode === 'advanced'
                    ? 'border-slate-900 bg-slate-900 text-white ring-2 ring-slate-900/20'
                    : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span
                    className={`font-display text-sm font-bold ${
                      mode === 'advanced' ? 'text-white' : 'text-slate-900'
                    }`}
                  >
                    Advanced
                  </span>
                  {mode === 'advanced' && (
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-teal-400 text-slate-950">
                      <Check className="h-3 w-3 stroke-[3]" />
                    </span>
                  )}
                </div>
                <p
                  className={`mt-1.5 text-[11px] leading-relaxed ${
                    mode === 'advanced' ? 'text-slate-300' : 'text-slate-600'
                  }`}
                >
                  All specialist labs, statistical tables, model controls &amp; audits.
                </p>
              </button>
            </div>
          </section>

          {/* 2. Page-Level Advanced Diagnostics Toggle */}
          <section className="space-y-3 border-t border-slate-100 pt-5">
            <span className="block text-xs font-bold uppercase tracking-wider text-slate-500">
              In-Page Features
            </span>

            <div className="flex items-start justify-between gap-3 rounded-2xl border border-slate-200 bg-slate-50/60 p-3.5 hover:bg-slate-50 transition-colors">
              <div className="space-y-1">
                <div className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
                  <Eye className="h-4 w-4 text-teal-600" />
                  <span>Show advanced diagnostics &amp; controls</span>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Unlocks model selectors, deeper statistical tables, simulators, and audit panels on each page.
                </p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={prefs.showAdvancedDetails}
                aria-label="Show advanced diagnostics and controls on pages"
                data-testid="toggle-advanced-details"
                onClick={() => setShowAdvancedDetails(!prefs.showAdvancedDetails)}
                className={`mt-0.5 relative inline-flex h-6 w-11 shrink-0 items-center rounded-full transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:ring-offset-2 ${
                  prefs.showAdvancedDetails ? 'bg-teal-600' : 'bg-slate-300'
                }`}
              >
                <span
                  className={`inline-block h-5 w-5 rounded-full bg-white shadow-xs transition-transform ${
                    prefs.showAdvancedDetails ? 'translate-x-5.5' : 'translate-x-0.5'
                  }`}
                />
              </button>
            </div>

            {/* Contextual hint for current page */}
            {currentHint && (
              <div className="rounded-xl border border-slate-200/80 bg-white p-3.5 text-xs">
                <div className="font-bold text-slate-800 mb-1.5">
                  Advanced items on <span className="text-teal-700">{currentHint.title}</span>:
                </div>
                <ul className="space-y-1 text-slate-600 list-disc pl-4">
                  {currentHint.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {/* 3. Additional Specialist Navigation Tabs */}
          <section className="space-y-3 border-t border-slate-100 pt-5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5" />
                Additional Navigation Tabs
              </span>
              <span className="text-[11px] text-slate-400">Pin to top bar</span>
            </div>
            <p className="text-xs text-slate-500 leading-relaxed">
              Your 5 core tabs stay visible at all times. Enable any specialist modeling tab below to pin it to the navigation bar, or open it directly.
            </p>

            <div className="space-y-2.5">
              {ADVANCED_TABS_META.map((tab) => {
                const pinned = prefs.visibleAdvancedTabs[tab.id];
                const isCurrent = activeTab === tab.id;
                return (
                  <div
                    key={tab.id}
                    className={`rounded-2xl border p-3.5 transition-all ${
                      pinned || isCurrent
                        ? 'border-teal-200 bg-teal-50/30'
                        : 'border-slate-200 bg-white'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex items-start gap-2.5 min-w-0">
                        <div className="mt-0.5 rounded-lg bg-slate-100 p-1.5 shrink-0">
                          {tab.icon}
                        </div>
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span className="text-xs sm:text-sm font-bold text-slate-900">
                              {tab.label}
                            </span>
                            {isCurrent && <Badge variant="teal">Active</Badge>}
                          </div>
                          <p className="mt-0.5 text-[11px] text-slate-600 leading-snug">
                            {tab.description}
                          </p>
                        </div>
                      </div>

                      <button
                        type="button"
                        role="switch"
                        aria-checked={pinned}
                        aria-label={`Show ${tab.label} in navigation bar`}
                        data-testid={`pin-tab-${tab.id}`}
                        onClick={() => toggleAdvancedTab(tab.id)}
                        title={`Show ${tab.label} in navigation bar`}
                        className={`mt-0.5 relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-500 focus-visible:ring-offset-2 ${
                          pinned ? 'bg-teal-600' : 'bg-slate-300'
                        }`}
                      >
                        <span
                          className={`inline-block h-4 w-4 rounded-full bg-white shadow-xs transition-transform ${
                            pinned ? 'translate-x-4.5' : 'translate-x-0.5'
                          }`}
                        />
                      </button>
                    </div>

                    <div className="mt-2.5 flex items-center justify-between border-t border-slate-100 pt-2">
                      <span className="text-[11px] text-slate-500">
                        {pinned ? 'Pinned in top navigation' : 'Hidden from top navigation'}
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          onSelectTab(tab.id);
                          closeSettings();
                        }}
                        className="inline-flex items-center gap-1 text-[11px] font-bold text-teal-700 hover:text-teal-900 cursor-pointer"
                      >
                        <span>Open tab</span>
                        <ExternalLink className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50/80 px-5 py-3.5">
          {mode !== 'simplified' ? (
            <button
              type="button"
              onClick={() => handleApplyPreset('simplified')}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600 hover:text-slate-900 cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset to Simplified
            </button>
          ) : (
            <span className="text-[11px] text-slate-500">Saved locally in browser</span>
          )}
          <Button variant="primary" size="sm" onClick={closeSettings}>
            Done
          </Button>
        </div>
      </aside>
    </div>
  );
};
