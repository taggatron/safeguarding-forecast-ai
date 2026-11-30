import React, { useEffect, useState, useCallback, useMemo } from 'react';
import {
  Shield,
  LayoutDashboard,
  Sliders,
  Scale,
  TrendingUp,
  Database,
  Activity,
  AlertTriangle,
  Lock,
  Sparkles,
  Search,
  Settings,
  Pin,
  ArrowLeft,
} from 'lucide-react';
import { apiClient } from './lib/api';
import {
  UiPreferencesProvider,
  useUiPreferences,
  type AdvancedNavTab,
  type CoreNavTab,
  type NavTab,
} from './context/UiPreferencesContext';
import { SettingsDrawer } from './components/SettingsDrawer';
import { OverviewPage } from './pages/OverviewPage';
import { ForecastExplorerPage } from './pages/ForecastExplorerPage';
import { EsotericForecastPage } from './pages/EsotericForecastPage';
import { ModelComparisonPage } from './pages/ModelComparisonPage';
import { TrendsInsightsPage } from './pages/TrendsInsightsPage';
import { DataExplorerPage } from './pages/DataExplorerPage';
import { DataManagementPage } from './pages/DataManagementPage';
import { EsotericTelemetryPage } from './pages/EsotericTelemetryPage';
import type {
  BacktestResponse,
  DatasetSummaryResponse,
  ForecastResponse,
  HistoricalStatsResponse,
  ModelsAvailabilityResponse,
  ScenarioAssumptions,
  TrendsInsightsResponse,
} from './types/api';

const DEFAULT_SCENARIO: ScenarioAssumptions = {
  enrolment_growth_pct: 0,
  teaching_days_delta: 0,
  attendance_rate_delta_pp: 0,
  reporting_change_assumed: null,
};

const VALID_TABS: NavTab[] = [
  'overview',
  'data_explorer',
  'explorer',
  'esoteric_forecast',
  'comparison',
  'trends',
  'telemetry',
  'data',
];

const CORE_NAV_ITEMS: { id: CoreNavTab; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: 'data_explorer', label: 'Data Explorer', icon: <Search className="h-4 w-4" /> },
  { id: 'trends', label: 'Trends & Insights', icon: <TrendingUp className="h-4 w-4" /> },
  { id: 'telemetry', label: 'Early-Warning Telemetry', icon: <Activity className="h-4 w-4" /> },
  { id: 'data', label: 'Data Management', icon: <Database className="h-4 w-4" /> },
];

const ADVANCED_NAV_ITEMS: { id: AdvancedNavTab; label: string; icon: React.ReactNode }[] = [
  { id: 'explorer', label: 'Forecast Explorer', icon: <Sliders className="h-4 w-4" /> },
  { id: 'comparison', label: 'Model Comparison', icon: <Scale className="h-4 w-4" /> },
  { id: 'esoteric_forecast', label: 'Esoteric Forecasting', icon: <Sparkles className="h-4 w-4" /> },
];

function isAdvancedTab(tab: NavTab): tab is AdvancedNavTab {
  return tab === 'explorer' || tab === 'comparison' || tab === 'esoteric_forecast';
}

function getInitialTab(): NavTab {
  if (typeof window !== 'undefined') {
    const param = new URLSearchParams(window.location.search).get('tab') as NavTab | null;
    if (param && VALID_TABS.includes(param)) return param;
  }
  return 'overview';
}

function DashboardShell() {
  const { prefs, mode, activeAdvancedCount, openSettings, setAdvancedTabVisible } =
    useUiPreferences();
  const [activeTab, setActiveTab] = useState<NavTab>(getInitialTab);

  // Shared filter and model states
  const [selectedModel, setSelectedModel] = useState<string>('lightgbm_mlforecast');
  const [selectedHorizon, setSelectedHorizon] = useState<number>(12);
  const [selectedProvision, setSelectedProvision] = useState<string>('All');
  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [selectedPI, setSelectedPI] = useState<number>(80);
  const [selectedAcademicYearFilter, setSelectedAcademicYearFilter] = useState<string>('All');
  const [scenario, setScenario] = useState<ScenarioAssumptions>(DEFAULT_SCENARIO);
  const [backtestHorizon, setBacktestHorizon] = useState<number>(12);

  // API Data states
  const [datasetSummary, setDatasetSummary] = useState<DatasetSummaryResponse | null>(null);
  const [modelsAvailability, setModelsAvailability] = useState<ModelsAvailabilityResponse | null>(
    null
  );
  const [forecastData, setForecastData] = useState<ForecastResponse | null>(null);
  const [historicalStats, setHistoricalStats] = useState<HistoricalStatsResponse | null>(null);
  const [backtestData, setBacktestData] = useState<BacktestResponse | null>(null);
  const [trendsData, setTrendsData] = useState<TrendsInsightsResponse | null>(null);
  const [recentRuns, setRecentRuns] = useState<any[]>([]);

  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Initial metadata & dataset summary fetch
  const fetchCoreMetadata = useCallback(async () => {
    try {
      const [dsSum, modAvail, runsRes] = await Promise.all([
        apiClient.getDatasetSummary(),
        apiClient.getModelsAvailability(),
        apiClient.getRecentForecastRuns(15),
      ]);
      setDatasetSummary(dsSum);
      setModelsAvailability(modAvail);
      setRecentRuns(runsRes.runs || []);

      // If current selectedModel became unavailable (e.g. TimesFM disabled by governance toggle), fallback cleanly
      const currMod = modAvail.models.find((m) => m.model_id === selectedModel);
      if (currMod && !currMod.available) {
        setSelectedModel('lightgbm_mlforecast');
      }
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to connect to Safeguarding Forecast AI backend.');
    }
  }, [selectedModel]);

  // Fetch forecast + historical stats when controls change
  const fetchForecastAndHistory = useCallback(async () => {
    setIsLoading(true);
    setErrorMsg(null);
    try {
      const activeScenario = activeTab === 'explorer' ? scenario : DEFAULT_SCENARIO;
      const [fRes, hRes] = await Promise.all([
        apiClient.generateForecast({
          model_id: selectedModel,
          horizon: selectedHorizon,
          provision: selectedProvision,
          safeguarding_category: selectedCategory,
          prediction_interval: selectedPI,
          academic_year_filter: selectedAcademicYearFilter,
          timesfm_multivariate: true,
          scenario: activeScenario,
        }),
        apiClient.getHistoricalStats(
          selectedAcademicYearFilter,
          selectedProvision,
          selectedCategory
        ),
      ]);
      setForecastData(fRes);
      setHistoricalStats(hRes);
    } catch (err: any) {
      setErrorMsg(err.message || 'Error generating forecast.');
    } finally {
      setIsLoading(false);
    }
  }, [
    selectedModel,
    selectedHorizon,
    selectedProvision,
    selectedCategory,
    selectedPI,
    selectedAcademicYearFilter,
    scenario,
    activeTab,
  ]);

  // Fetch backtest and trends when slice changes
  const fetchBacktestAndTrends = useCallback(async () => {
    try {
      const [btRes, trRes] = await Promise.all([
        apiClient.getBacktestComparison(selectedProvision, selectedCategory, backtestHorizon),
        apiClient.getTrendsInsights(selectedProvision, selectedCategory),
      ]);
      setBacktestData(btRes);
      setTrendsData(trRes);
    } catch (err: any) {
      console.error('Backtest/Trends fetch error:', err);
    }
  }, [selectedProvision, selectedCategory, backtestHorizon]);

  useEffect(() => {
    fetchCoreMetadata();
  }, [fetchCoreMetadata]);

  useEffect(() => {
    fetchForecastAndHistory();
  }, [fetchForecastAndHistory]);

  useEffect(() => {
    fetchBacktestAndTrends();
  }, [fetchBacktestAndTrends]);

  const handleDatasetUpdated = async (newSummary: DatasetSummaryResponse) => {
    setDatasetSummary(newSummary);
    setSelectedProvision('All');
    setSelectedCategory('All');
    setSelectedAcademicYearFilter('All');
    await fetchCoreMetadata();
    await fetchForecastAndHistory();
    await fetchBacktestAndTrends();
  };

  const handleConfigUpdated = async () => {
    await fetchCoreMetadata();
    await fetchForecastAndHistory();
    await fetchBacktestAndTrends();
  };

  const visibleExtraNavItems = useMemo(
    () => ADVANCED_NAV_ITEMS.filter((item) => prefs.visibleAdvancedTabs[item.id]),
    [prefs.visibleAdvancedTabs]
  );

  const activeUnpinnedAdvancedMeta = useMemo(() => {
    if (!isAdvancedTab(activeTab)) return null;
    if (prefs.visibleAdvancedTabs[activeTab]) return null;
    return ADVANCED_NAV_ITEMS.find((item) => item.id === activeTab) || null;
  }, [activeTab, prefs.visibleAdvancedTabs]);

  const isSynthetic = datasetSummary?.is_synthetic ?? true;
  const bannerText =
    datasetSummary?.governance_banner ||
    'SYNTHETIC DEMONSTRATION DATA — NOT ACTUAL COLLEGE SAFEGUARDING RECORDS';

  return (
    <div className="min-h-dvh flex flex-col bg-slate-50 text-slate-900">
      {/* Mandatory Prominent Synthetic Data / Governance Banner */}
      <div
        role="status"
        aria-live="polite"
        className={`w-full px-4 py-1.5 text-center text-[11px] sm:text-xs font-bold tracking-wide uppercase border-b flex items-center justify-center gap-2 ${
          isSynthetic
            ? 'bg-amber-400/95 text-slate-950 border-amber-500/80'
            : 'bg-teal-900 text-teal-50 border-teal-800'
        }`}
      >
        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
        <span>{bannerText}</span>
        <span className="hidden lg:inline font-semibold opacity-80">
          • Aggregate Counts Only — Never Scores Individual Students
        </span>
      </div>

      {/* Streamlined Deep Navy Top Navigation Header */}
      <header className="sticky top-0 z-30 bg-slate-900 text-white shadow-sm border-b border-slate-800">
        <div className="mx-auto max-w-[1440px] px-4 sm:px-6">
          <div className="flex flex-col gap-3 py-3 xl:flex-row xl:items-center xl:justify-between">
            {/* Brand Identity */}
            <div className="flex items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setActiveTab('overview')}
                className="flex items-center gap-3 text-left cursor-pointer group"
              >
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-teal-400 to-blue-600 text-slate-950 shadow-xs shrink-0">
                  <Shield className="h-5 w-5 stroke-[2.2]" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-display text-base sm:text-lg font-extrabold tracking-tight text-white group-hover:text-teal-200 transition-colors">
                      Safeguarding Forecast AI
                    </span>
                    <span className="hidden sm:inline rounded-md bg-teal-500/15 px-2 py-0.5 text-[11px] font-semibold text-teal-300 border border-teal-400/25">
                      South Devon College
                    </span>
                  </div>
                </div>
              </button>

              {/* Mobile Settings Button */}
              <button
                type="button"
                onClick={openSettings}
                aria-label="Open interface and advanced settings"
                className={`xl:hidden inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  mode !== 'simplified'
                    ? 'border-teal-400/50 bg-teal-500/15 text-teal-200 hover:bg-teal-500/25'
                    : 'border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-800 hover:text-white'
                }`}
              >
                <Settings className="h-3.5 w-3.5" />
                <span>Settings</span>
                {activeAdvancedCount > 0 && (
                  <span className="rounded-full bg-teal-400 px-1.5 py-0.5 text-[10px] leading-none font-extrabold text-slate-950">
                    {mode === 'advanced' ? 'Adv' : activeAdvancedCount}
                  </span>
                )}
              </button>
            </div>

            {/* Navigation Tabs + Desktop Settings Trigger */}
            <div className="flex flex-wrap items-center justify-between gap-2 xl:justify-end">
              <nav
                aria-label="Main Dashboard Navigation"
                data-testid="main-nav"
                className="flex flex-wrap items-center gap-1"
              >
                {CORE_NAV_ITEMS.map((item) => {
                  const isActive = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      data-testid={`nav-tab-${item.id}`}
                      onClick={() => setActiveTab(item.id)}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs sm:text-sm font-semibold transition-all cursor-pointer ${
                        isActive
                          ? 'bg-teal-500 text-slate-950 shadow-xs'
                          : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                      }`}
                    >
                      {item.icon}
                      <span>{item.label}</span>
                    </button>
                  );
                })}

                {/* Optional Specialist Tabs (Controlled via Settings) */}
                {visibleExtraNavItems.length > 0 && (
                  <>
                    <div
                      aria-hidden="true"
                      className="mx-1 hidden sm:block h-5 w-px bg-slate-700/80"
                    />
                    {visibleExtraNavItems.map((item) => {
                      const isActive = activeTab === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          data-testid={`nav-tab-${item.id}`}
                          onClick={() => setActiveTab(item.id)}
                          className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs sm:text-sm font-semibold transition-all cursor-pointer ${
                            isActive
                              ? 'bg-purple-500 text-white shadow-xs'
                              : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                          }`}
                        >
                          {item.icon}
                          <span>{item.label}</span>
                        </button>
                      );
                    })}
                  </>
                )}
              </nav>

              {/* Desktop Settings Button */}
              <button
                type="button"
                data-testid="open-settings-btn"
                onClick={openSettings}
                aria-label="Open interface and advanced settings"
                className={`hidden xl:inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition-all cursor-pointer ml-1 ${
                  mode !== 'simplified'
                    ? 'border-teal-400/50 bg-teal-500/15 text-teal-200 hover:bg-teal-500/25'
                    : 'border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-800 hover:text-white'
                }`}
              >
                <Settings className="h-3.5 w-3.5" />
                <span>Settings</span>
                {activeAdvancedCount > 0 && (
                  <span className="rounded-full bg-teal-400 px-1.5 py-0.5 text-[10px] leading-none font-extrabold text-slate-950">
                    {mode === 'advanced' ? 'Adv' : activeAdvancedCount}
                  </span>
                )}
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 sm:px-6">
        {/* Contextual Banner when viewing an unpinned specialist tab */}
        {activeUnpinnedAdvancedMeta && (
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-purple-200 bg-purple-50/70 px-4 py-2.5 text-xs text-purple-950">
            <div className="flex items-center gap-2 font-semibold">
              <Sparkles className="h-3.5 w-3.5 text-purple-700" />
              <span>
                Specialist view: <strong>{activeUnpinnedAdvancedMeta.label}</strong> (not currently pinned in navigation bar)
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setAdvancedTabVisible(activeUnpinnedAdvancedMeta.id, true)}
                className="inline-flex items-center gap-1 rounded-lg bg-purple-700 px-2.5 py-1 text-xs font-semibold text-white hover:bg-purple-800 transition-colors cursor-pointer"
              >
                <Pin className="h-3 w-3" />
                <span>Pin to nav bar</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('overview')}
                className="inline-flex items-center gap-1 rounded-lg border border-purple-300 bg-white px-2.5 py-1 text-xs font-semibold text-purple-900 hover:bg-purple-50 transition-colors cursor-pointer"
              >
                <ArrowLeft className="h-3 w-3" />
                <span>Back to Overview</span>
              </button>
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="mb-6 rounded-2xl border border-rose-300 bg-rose-50 p-4 text-xs sm:text-sm text-rose-950 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="h-5 w-5 text-rose-600 shrink-0" />
              <span>{errorMsg}</span>
            </div>
            <button
              type="button"
              onClick={() => {
                fetchCoreMetadata();
                fetchForecastAndHistory();
                fetchBacktestAndTrends();
              }}
              className="rounded-lg bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-800 cursor-pointer"
            >
              Retry
            </button>
          </div>
        )}

        {!datasetSummary || !forecastData || !historicalStats || !modelsAvailability ? (
          <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-2xl border border-slate-200 bg-white p-8">
            <div className="h-8 w-8 animate-spin rounded-full border-4 border-teal-600 border-t-transparent" />
            <p className="text-sm font-semibold text-slate-700">
              Initialising Safeguarding Forecast AI...
            </p>
          </div>
        ) : (
          <>
            {activeTab === 'overview' && (
              <OverviewPage
                datasetSummary={datasetSummary}
                forecastData={forecastData}
                historicalStats={historicalStats}
                models={modelsAvailability.models}
                selectedModel={selectedModel}
                onSelectModel={setSelectedModel}
                selectedHorizon={selectedHorizon}
                onSelectHorizon={setSelectedHorizon}
                selectedProvision={selectedProvision}
                onSelectProvision={setSelectedProvision}
                selectedCategory={selectedCategory}
                onSelectCategory={setSelectedCategory}
                selectedPI={selectedPI}
                onSelectPI={setSelectedPI}
                selectedAcademicYearFilter={selectedAcademicYearFilter}
                onSelectAcademicYearFilter={setSelectedAcademicYearFilter}
                isLoading={isLoading}
              />
            )}

            {activeTab === 'data_explorer' && <DataExplorerPage />}

            {activeTab === 'explorer' && (
              <ForecastExplorerPage
                datasetSummary={datasetSummary}
                forecastData={forecastData}
                models={modelsAvailability.models}
                selectedModel={selectedModel}
                onSelectModel={setSelectedModel}
                selectedHorizon={selectedHorizon}
                onSelectHorizon={setSelectedHorizon}
                selectedProvision={selectedProvision}
                onSelectProvision={setSelectedProvision}
                selectedCategory={selectedCategory}
                onSelectCategory={setSelectedCategory}
                selectedPI={selectedPI}
                onSelectPI={setSelectedPI}
                scenario={scenario}
                onChangeScenario={setScenario}
                onResetScenario={() => setScenario(DEFAULT_SCENARIO)}
                isLoading={isLoading}
              />
            )}

            {activeTab === 'esoteric_forecast' && (
              <EsotericForecastPage
                datasetSummary={datasetSummary}
                selectedProvision={selectedProvision}
                onSelectProvision={setSelectedProvision}
                selectedCategory={selectedCategory}
                onSelectCategory={setSelectedCategory}
                selectedPI={selectedPI}
                onSelectPI={setSelectedPI}
              />
            )}

            {activeTab === 'comparison' &&
              (backtestData ? (
                <ModelComparisonPage
                  datasetSummary={datasetSummary}
                  backtestData={backtestData}
                  modelsAvailability={modelsAvailability.models}
                  selectedProvision={selectedProvision}
                  onSelectProvision={setSelectedProvision}
                  selectedCategory={selectedCategory}
                  onSelectCategory={setSelectedCategory}
                  backtestHorizon={backtestHorizon}
                  onSelectBacktestHorizon={setBacktestHorizon}
                  onSelectActiveModel={setSelectedModel}
                  activeModelId={selectedModel}
                  isLoading={isLoading}
                />
              ) : (
                <div className="flex h-72 flex-col items-center justify-center gap-3 rounded-2xl border border-slate-200 bg-white p-8">
                  <div className="h-7 w-7 animate-spin rounded-full border-4 border-teal-600 border-t-transparent" />
                  <p className="text-sm font-semibold text-slate-700">
                    Loading model benchmarks...
                  </p>
                </div>
              ))}

            {activeTab === 'trends' &&
              (trendsData ? (
                <TrendsInsightsPage
                  datasetSummary={datasetSummary}
                  trendsData={trendsData}
                  selectedProvision={selectedProvision}
                  onSelectProvision={setSelectedProvision}
                  selectedCategory={selectedCategory}
                  onSelectCategory={setSelectedCategory}
                  isLoading={isLoading}
                />
              ) : (
                <div className="flex h-72 flex-col items-center justify-center gap-3 rounded-2xl border border-slate-200 bg-white p-8">
                  <div className="h-7 w-7 animate-spin rounded-full border-4 border-teal-600 border-t-transparent" />
                  <p className="text-sm font-semibold text-slate-700">
                    Loading historical trends &amp; insights...
                  </p>
                </div>
              ))}

            {activeTab === 'telemetry' && (
              <EsotericTelemetryPage
                selectedProvision={selectedProvision}
                onSelectProvision={setSelectedProvision}
              />
            )}

            {activeTab === 'data' && (
              <DataManagementPage
                datasetSummary={datasetSummary}
                modelsAvailability={modelsAvailability}
                recentRuns={recentRuns}
                onDatasetUpdated={handleDatasetUpdated}
                onConfigUpdated={handleConfigUpdated}
              />
            )}
          </>
        )}
      </main>

      {/* Governance & Ethical Safeguarding Footer */}
      <footer className="mt-10 border-t border-slate-200 bg-white py-4 text-xs text-slate-500">
        <div className="mx-auto max-w-[1440px] px-4 sm:px-6 flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
          <div className="space-y-0.5">
            <div className="font-bold text-slate-800 flex items-center gap-1.5">
              <Lock className="h-3.5 w-3.5 text-teal-600" />
              Safeguarding Forecast AI • South Devon College
            </div>
            <p className="max-w-3xl">
              Forecasts aggregate operational service demand only. Never profiles individual students or recommends reducing statutory safeguarding cover.
            </p>
          </div>
          <div className="shrink-0 text-left md:text-right font-medium text-slate-600">
            <div>Local Execution Only • Zero Third-Party Cloud Transmission</div>
            <div className="text-[11px] text-slate-400">
              Dataset: {datasetSummary?.dataset_id || 'synthetic_sdc_default'}
            </div>
          </div>
        </div>
      </footer>

      {/* Slide-Over Interface & Advanced Settings Drawer */}
      <SettingsDrawer activeTab={activeTab} onSelectTab={setActiveTab} />
    </div>
  );
}

export function App() {
  return (
    <UiPreferencesProvider>
      <DashboardShell />
    </UiPreferencesProvider>
  );
}

export default App;
