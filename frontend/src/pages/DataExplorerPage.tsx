import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  Filter,
  Layers,
  RotateCcw,
  Scale,
  Search,
  Sliders,
  TrendingUp,
} from 'lucide-react';
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '../components/ui/primitives';
import { AdvancedHintBar } from '../components/AdvancedHintBar';
import { useUiPreferences } from '../context/UiPreferencesContext';
import { apiClient } from '../lib/api';
import type { DataExplorerFactorRow, DataExplorerResponse } from '../types/api';

function formatPValue(p: number): string {
  if (p < 0.0001) return '< 0.0001';
  return p.toFixed(4);
}

/** Map an Odds Ratio / IRR onto [2%, 98%] along a symmetric log10 axis spanning [0.10x, 10.0x]. */
function ratioToLogPct(ratio: number): number {
  const clamped = Math.min(10.0, Math.max(0.1, ratio || 1.0));
  const logVal = Math.log10(clamped);
  return 50 + logVal * 46;
}

export const DataExplorerPage: React.FC = () => {
  const { prefs } = useUiPreferences();
  const advanced = prefs.showAdvancedDetails;

  const [datasetGrain, setDatasetGrain] = useState<'weekly_panel' | 'monthly_dataset'>(
    'weekly_panel'
  );
  const [modelType, setModelType] = useState<
    'logistic_mle' | 'binomial_logit' | 'lasso_l1' | 'negbin_irr'
  >('logistic_mle');
  const [surgeQuantile, setSurgeQuantile] = useState<50 | 75 | 90>(75);
  const [cohortFilter, setCohortFilter] = useState<string>('All');
  const [useLagged, setUseLagged] = useState<boolean>(true);

  const [data, setData] = useState<DataExplorerResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedFactorKey, setSelectedFactorKey] = useState<string>('');
  const [diagView, setDiagView] = useState<'roc' | 'calibration' | 'collinearity'>('roc');
  const [simValues, setSimValues] = useState<Record<string, number>>({});
  const [recordSearch, setRecordSearch] = useState<string>('');
  const [surgeOnlyFilter, setSurgeOnlyFilter] = useState<boolean>(false);

  const handleSwitchGrain = (nextGrain: 'weekly_panel' | 'monthly_dataset') => {
    if (nextGrain === datasetGrain) return;
    setDatasetGrain(nextGrain);
    setCohortFilter('All');
  };

  const fetchExplorerData = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await apiClient.exploreDataFactors({
        dataset_grain: datasetGrain,
        model_type: modelType,
        surge_quantile: surgeQuantile,
        cohort_filter: cohortFilter,
        use_lagged_behavioural: useLagged,
      });
      setData(res);

      if (res.factors.length > 0) {
        setSelectedFactorKey((prev) =>
          res.factors.some((f) => f.key === prev) ? prev : res.factors[0].key
        );
        const defaults: Record<string, number> = {};
        res.factors.forEach((f) => {
          defaults[f.key] = f.is_binary ? 0 : f.sample_mean;
        });
        setSimValues(defaults);
      }
    } catch (err: any) {
      setError(err.message || 'Failed to run factor inference engine.');
    } finally {
      setIsLoading(false);
    }
  }, [datasetGrain, modelType, surgeQuantile, cohortFilter, useLagged]);

  useEffect(() => {
    fetchExplorerData();
  }, [fetchExplorerData]);

  const resetSimToMeans = () => {
    if (!data) return;
    const defaults: Record<string, number> = {};
    data.factors.forEach((f) => {
      defaults[f.key] = f.is_binary ? 0 : f.sample_mean;
    });
    setSimValues(defaults);
  };

  // Real-time Counterfactual Log-Odds / Rate Calculator (used in Advanced view)
  const simPrediction = useMemo(() => {
    if (!data) return null;
    const eq = data.calculator_equation;
    let eta = eq.raw_intercept;
    const contributions: { label: string; deltaLogit: number }[] = [];

    data.factors.forEach((f) => {
      const val = simValues[f.key] ?? (f.is_binary ? 0 : f.sample_mean);
      const baseVal = f.is_binary ? 0 : f.sample_mean;
      eta += f.raw_slope * val;
      const diffLogit = f.raw_slope * (val - baseVal);
      if (Math.abs(diffLogit) > 0.005) {
        contributions.push({ label: f.short_label, deltaLogit: diffLogit });
      }
    });

    contributions.sort((a, b) => Math.abs(b.deltaLogit) - Math.abs(a.deltaLogit));

    if (eq.is_count_rate_model) {
      const ratePer1k = 1000 * Math.exp(Math.max(-8, Math.min(4, eta)));
      const expectedCount = (ratePer1k / 1000) * eq.mean_enrolments;
      return {
        isRate: true,
        primaryValue: Number(ratePer1k.toFixed(2)),
        secondaryText: `≈ ${expectedCount.toFixed(1)} referrals per period (at ${Math.round(
          eq.mean_enrolments
        ).toLocaleString()} avg learners)`,
        baselineComparison: data.summary.mean_rate_per_1000,
        unit: '/ 1,000 learners',
        topDrivers: contributions.slice(0, 3),
      };
    }

    if (modelType === 'binomial_logit') {
      const pStudent = 1 / (1 + Math.exp(-Math.max(-10, Math.min(4, eta))));
      const ratePer1k = pStudent * 1000;
      return {
        isRate: true,
        primaryValue: Number(ratePer1k.toFixed(2)),
        secondaryText: `Per-learner event odds = ${(pStudent * 100).toFixed(3)}% across cohort`,
        baselineComparison: data.summary.mean_rate_per_1000,
        unit: '/ 1,000 learners',
        topDrivers: contributions.slice(0, 3),
      };
    }

    const probPct = (1 / (1 + Math.exp(-Math.max(-8, Math.min(8, eta))))) * 100;
    return {
      isRate: false,
      primaryValue: Number(probPct.toFixed(1)),
      secondaryText: `Baseline surge prevalence: ${data.summary.surge_event_rate_pct}% (cutoff ≥ ${data.surge_threshold_rate_per_1000}/1k)`,
      baselineComparison: eq.baseline_prob_pct,
      unit: '% Surge Probability',
      topDrivers: contributions.slice(0, 3),
    };
  }, [data, simValues, modelType]);

  const filteredRecords = useMemo(() => {
    if (!data) return [];
    const q = recordSearch.trim().toLowerCase();
    return data.sample_records.filter((r) => {
      if (surgeOnlyFilter && Number(r.surge_flag) !== 1) return false;
      if (!q) return true;
      return (
        String(r.period || '').toLowerCase().includes(q) ||
        String(r.cohort || '').toLowerCase().includes(q) ||
        String(r.academic_year || '').toLowerCase().includes(q)
      );
    });
  }, [data, recordSearch, surgeOnlyFilter]);

  const handleExportRegressionCsv = () => {
    if (!data) return;
    const headers = [
      'Factor',
      'Domain',
      'Scale',
      'Beta_Std',
      'Std_Error',
      data.model.effect_label,
      'CI_95_Lower',
      'CI_95_Upper',
      'Wald_z',
      'p_value',
      'FDR_q_value',
      'Significance',
      'Marginal_Effect',
      'VIF',
    ];
    const lines = data.factors.map((f) =>
      [
        `"${f.label}"`,
        `"${f.domain}"`,
        `"${f.scale_note}"`,
        f.beta_std,
        f.se_std,
        f.effect_ratio,
        f.ci_lower_95,
        f.ci_upper_95,
        f.z_stat,
        f.p_value,
        f.q_value,
        f.significance,
        f.ame_pp,
        f.vif,
      ].join(',')
    );
    const csvContent = [headers.join(','), ...lines].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `safeguarding_factor_inference_${data.dataset_grain}_${modelType}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (!data && isLoading) {
    return (
      <div className="flex h-96 flex-col items-center justify-center gap-3 rounded-2xl border border-slate-200 bg-white p-8">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-teal-600 border-t-transparent" />
        <p className="text-sm font-semibold text-slate-700">
          Analysing safeguarding referral drivers...
        </p>
      </div>
    );
  }

  if (error && !data) {
    return (
      <Card className="border-rose-300 bg-rose-50/60 p-6">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 text-rose-900 text-sm">
            <AlertTriangle className="h-5 w-5 text-rose-600 shrink-0" />
            <span>{error}</span>
          </div>
          <Button variant="danger" size="sm" onClick={fetchExplorerData}>
            Retry Analysis
          </Button>
        </div>
      </Card>
    );
  }

  if (!data) return null;

  const { summary, diagnostics } = data;
  const activeProfile =
    data.factor_profiles[selectedFactorKey] ||
    data.factor_profiles[data.factors[0]?.key || ''];
  const activeFactorMeta: DataExplorerFactorRow | undefined = data.factors.find(
    (f) => f.key === (activeProfile?.key || selectedFactorKey)
  );
  const inspectorExtraCols = data.factors.slice(0, 4);

  return (
    <div className="space-y-6">
      {/* Unified Clean Page Header */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between bg-white p-5 rounded-2xl border border-slate-200/80 shadow-xs">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="fluid-title font-display font-extrabold text-slate-900 tracking-tight">
              Data Explorer &amp; Referral Drivers
            </h1>
            {advanced && <Badge variant="blue">{data.model.family}</Badge>}
            {isLoading && (
              <Badge variant="teal" className="animate-pulse">
                Updating...
              </Badge>
            )}
          </div>
          <p className="text-sm text-slate-600">
            {advanced
              ? 'Aggregate cohort regression explorer examining attendance, pastoral logs, bursary hardship, vulnerability, and calendar transitions.'
              : 'Explore which cohort factors associate most strongly with higher safeguarding referral volumes (aggregate cohort data only).'}
          </p>
        </div>

        {/* Core Controls: Dataset Grain & Cohort Filter */}
        <div className="flex flex-wrap items-end gap-2.5 shrink-0">
          <div>
            <span className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
              Dataset View
            </span>
            <div className="inline-flex rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => handleSwitchGrain('weekly_panel')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  datasetGrain === 'weekly_panel'
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Activity className="h-3.5 w-3.5" />
                Weekly Panel
              </button>
              <button
                type="button"
                onClick={() => handleSwitchGrain('monthly_dataset')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  datasetGrain === 'monthly_dataset'
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Database className="h-3.5 w-3.5" />
                Monthly Summary
              </button>
            </div>
          </div>

          <div>
            <label
              htmlFor="de-cohort-select"
              className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1"
            >
              {datasetGrain === 'weekly_panel' ? 'Curriculum Area' : 'Provision'}
            </label>
            <select
              id="de-cohort-select"
              value={cohortFilter}
              onChange={(e) => setCohortFilter(e.target.value)}
              className="rounded-xl border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-teal-600 focus:outline-none"
            >
              <option value="All">All Cohorts</option>
              {data.available_cohorts.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Advanced-only: Full Statistical Model Specification Control Bar */}
      {advanced && (
        <Card>
          <CardContent className="p-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-12 items-end">
              <div className="xl:col-span-5">
                <label
                  htmlFor="de-model-select"
                  className="block text-xs font-bold text-slate-700 mb-1"
                >
                  Statistical / Regression Model Specification
                </label>
                <select
                  id="de-model-select"
                  value={modelType}
                  onChange={(e) => setModelType(e.target.value as any)}
                  className="w-full rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-xs sm:text-sm font-semibold text-slate-900 focus:border-teal-600 focus:outline-none"
                >
                  {data.models_catalog.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="xl:col-span-3">
                <label className="block text-xs font-bold text-slate-700 mb-1">
                  Surge Regime Threshold (Binary Y)
                </label>
                <div className="flex rounded-xl bg-slate-100 p-1">
                  {(
                    [
                      { q: 50, lbl: '≥ P50' },
                      { q: 75, lbl: '≥ P75 Surge' },
                      { q: 90, lbl: '≥ P90 Acute' },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.q}
                      type="button"
                      onClick={() => setSurgeQuantile(item.q)}
                      className={`flex-1 rounded-lg py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                        surgeQuantile === item.q
                          ? 'bg-slate-900 text-white shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {item.lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="xl:col-span-4 flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setUseLagged((v) => !v)}
                  className={`flex-1 rounded-xl border px-3 py-2 text-xs font-semibold transition-all cursor-pointer text-left ${
                    useLagged
                      ? 'border-teal-300 bg-teal-50/70 text-teal-950'
                      : 'border-slate-300 bg-white text-slate-700'
                  }`}
                  title="When active, behavioural covariates (attendance, pastoral logs, bursary claims) are lagged by 1 period (t-1) to mitigate reverse causality."
                >
                  <div className="text-[10px] uppercase tracking-wider text-slate-500 font-bold">
                    Behavioural Timing
                  </div>
                  <div className="truncate">
                    {useLagged ? 'Causal Lagged (t−1)' : 'Contemporaneous (t)'}
                  </div>
                </button>

                <Button
                  variant="outline"
                  size="md"
                  onClick={handleExportRegressionCsv}
                  title="Export full Odds Ratio / IRR table as CSV"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>CSV</span>
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* KPI Summary Ribbon (3 crisp cards in Simplified; 4 statistical cards in Advanced) */}
      <div
        className={`grid grid-cols-1 gap-4 sm:grid-cols-2 ${
          advanced ? 'xl:grid-cols-4' : 'lg:grid-cols-3'
        }`}
      >
        {/* Card 1: Top Amplifying Factor */}
        <Card className="border-l-4 border-l-purple-600">
          <CardHeader className="pb-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-purple-900">
                Top Risk Driver
              </span>
              <Badge variant="purple">Higher Risk</Badge>
            </div>
          </CardHeader>
          <CardContent>
            {summary.top_amplifying_factor ? (
              <>
                <div className="flex items-baseline gap-2">
                  <span className="font-display text-2xl font-extrabold text-purple-950">
                    {summary.top_amplifying_factor.effect_ratio.toFixed(2)}×
                  </span>
                  <span className="text-xs font-bold text-slate-800 truncate">
                    {summary.top_amplifying_factor.short_label}
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-slate-600">
                  {advanced
                    ? `95% CI: [${summary.top_amplifying_factor.ci_lower_95.toFixed(2)}, ${summary.top_amplifying_factor.ci_upper_95.toFixed(2)}] • p ${formatPValue(summary.top_amplifying_factor.p_value)}`
                    : summary.top_amplifying_factor.scale_note}
                </p>
              </>
            ) : (
              <p className="text-xs text-slate-500 pt-2">No significant amplifying factor.</p>
            )}
          </CardContent>
        </Card>

        {/* Card 2: Top Protective Factor */}
        <Card className="border-l-4 border-l-teal-600">
          <CardHeader className="pb-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-teal-900">
                Top Protective Factor
              </span>
              {advanced ? (
                <Badge variant={summary.max_vif > 7 ? 'amber' : 'emerald'}>
                  Max VIF = {summary.max_vif.toFixed(1)}
                </Badge>
              ) : (
                <Badge variant="teal">Lower Risk</Badge>
              )}
            </div>
          </CardHeader>
          <CardContent>
            {summary.top_protective_factor ? (
              <>
                <div className="flex items-baseline gap-2">
                  <span className="font-display text-2xl font-extrabold text-teal-800">
                    {summary.top_protective_factor.effect_ratio.toFixed(2)}×
                  </span>
                  <span className="text-xs font-bold text-slate-800 truncate">
                    {summary.top_protective_factor.short_label}
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-slate-600">
                  {advanced
                    ? `95% CI: [${summary.top_protective_factor.ci_lower_95.toFixed(2)}, ${summary.top_protective_factor.ci_upper_95.toFixed(2)}] • p ${formatPValue(summary.top_protective_factor.p_value)}`
                    : summary.top_protective_factor.scale_note}
                </p>
              </>
            ) : (
              <p className="text-xs text-slate-500 pt-2">No significant protective factor.</p>
            )}
          </CardContent>
        </Card>

        {/* Card 3: Sample & Surge Prevalence */}
        <Card className="border-l-4 border-l-slate-800">
          <CardHeader className="pb-1.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                Observed Surge Periods
              </span>
              <Badge variant="slate">N = {summary.n_observations.toLocaleString()}</Badge>
            </div>
          </CardHeader>
          <CardContent>
            <div className="flex items-baseline gap-2">
              <span className="font-display text-2xl font-extrabold text-slate-900">
                {summary.n_surge_events}
              </span>
              <span className="text-xs font-semibold text-teal-700">
                periods ({summary.surge_event_rate_pct}%)
              </span>
            </div>
            <p className="mt-1.5 text-xs text-slate-600">
              Surge cutoff: <strong>≥ {data.surge_threshold_rate_per_1000} / 1k</strong> • Mean:{' '}
              {summary.mean_rate_per_1000}/1k
              {advanced && ` • Dispersion ${summary.dispersion_var_to_mean}×`}
            </p>
          </CardContent>
        </Card>

        {/* Card 4 (Advanced-only): 5-Fold CV Model Discrimination */}
        {advanced && (
          <Card className="border-teal-200 bg-teal-50/25">
            <CardHeader className="pb-1.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-teal-900">
                  5-Fold CV Discrimination
                </span>
                <Badge variant="teal">ROC-AUC</Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className="flex items-baseline gap-2">
                <span className="font-display text-2xl font-extrabold text-slate-900">
                  {summary.cv_roc_auc.toFixed(3)}
                </span>
                <Badge variant="emerald">R² = {summary.pseudo_r2.toFixed(3)}</Badge>
              </div>
              <p className="mt-1.5 text-xs text-slate-700">
                PR-AUC: <strong>{summary.cv_pr_auc.toFixed(3)}</strong> • Brier:{' '}
                <strong>{summary.brier_score.toFixed(4)}</strong> • AIC {summary.aic.toFixed(0)}
              </p>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Section 1: Factor Impact Forest Plot (+ Full Regression Table in Advanced Mode) */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <Scale className="h-4 w-4 text-teal-600" />
                <CardTitle>
                  {advanced
                    ? `Adjusted ${data.model.effect_label} Forest Plot & Regression Inference Table`
                    : 'Key Safeguarding Referral Drivers'}
                </CardTitle>
              </div>
              <CardDescription>
                {advanced
                  ? `${data.model.description} Click any factor row to inspect its response curve below.`
                  : 'Relative impact of each cohort factor on referral surge risk. Click any factor below to inspect its detailed curve.'}
              </CardDescription>
            </div>
            {advanced && <Badge variant="blue">{data.model.family}</Badge>}
          </div>
        </CardHeader>
        <CardContent className="space-y-6">
          {/* Log-Scale Horizontal Forest Plot */}
          <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4">
            <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-slate-500 pb-2 border-b border-slate-200">
              <span>Factor (Click to Inspect)</span>
              <div className="hidden sm:flex items-center gap-6 pr-4">
                <span className="text-teal-700">← Lower Risk (&lt; 1.0×)</span>
                <span className="text-slate-900">Neutral (1.0×)</span>
                <span className="text-purple-700">Higher Risk (&gt; 1.0×) →</span>
              </div>
            </div>

            <div className="divide-y divide-slate-200/70">
              {data.factors.map((f) => {
                const isSelected = f.key === (activeProfile?.key || selectedFactorKey);
                const ptPct = ratioToLogPct(f.effect_ratio);
                const loPct = ratioToLogPct(f.ci_lower_95);
                const hiPct = ratioToLogPct(f.ci_upper_95);
                const barLeft = Math.min(loPct, hiPct);
                const barWidth = Math.max(0.8, Math.abs(hiPct - loPct));

                const colorDot = !f.is_significant
                  ? 'bg-slate-400 border-slate-500'
                  : f.beta_std > 0
                    ? 'bg-purple-600 border-purple-800'
                    : 'bg-teal-600 border-teal-800';
                const colorBar = !f.is_significant
                  ? 'bg-slate-300'
                  : f.beta_std > 0
                    ? 'bg-purple-400'
                    : 'bg-teal-400';

                return (
                  <button
                    key={f.key}
                    type="button"
                    onClick={() => setSelectedFactorKey(f.key)}
                    className={`w-full grid grid-cols-1 sm:grid-cols-12 items-center gap-2 py-2.5 px-2 text-left transition-colors cursor-pointer ${
                      isSelected ? 'bg-teal-50/80' : 'hover:bg-white/90'
                    }`}
                  >
                    <div className="sm:col-span-4 pr-2">
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-bold text-slate-900 truncate">
                          {f.short_label}
                        </span>
                        {advanced && f.significance !== 'ns' && (
                          <span className="font-mono text-[10px] font-extrabold text-purple-700">
                            {f.significance}
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-slate-500 truncate">{f.scale_note}</div>
                    </div>

                    <div className="sm:col-span-5 relative h-6 flex items-center">
                      {[0.25, 0.5, 1.0, 2.0, 4.0].map((tick) => (
                        <div
                          key={tick}
                          style={{ left: `${ratioToLogPct(tick)}%` }}
                          className={`absolute top-0 bottom-0 ${
                            tick === 1.0 ? 'w-0.5 bg-slate-500/80 z-10' : 'w-px bg-slate-200'
                          }`}
                        />
                      ))}
                      <div
                        style={{ left: `${barLeft}%`, width: `${barWidth}%` }}
                        className={`absolute h-1.5 rounded-full ${colorBar}`}
                      />
                      <div
                        style={{ left: `${ptPct}%` }}
                        className={`absolute -ml-1.5 h-3 w-3 rounded-full border-2 shadow-xs z-20 ${colorDot}`}
                      />
                    </div>

                    <div className="sm:col-span-3 flex items-center justify-between sm:justify-end gap-2 font-mono text-xs">
                      <span
                        className={`font-bold ${
                          !f.is_significant
                            ? 'text-slate-500'
                            : f.beta_std > 0
                              ? 'text-purple-800'
                              : 'text-teal-800'
                        }`}
                      >
                        {f.effect_ratio.toFixed(2)}×
                      </span>
                      <span className="text-[11px] text-slate-500">
                        [{f.ci_lower_95.toFixed(2)}, {f.ci_upper_95.toFixed(2)}]
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="relative h-5 mt-1 hidden sm:block text-[10px] font-mono text-slate-500">
              {[0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0].map((tick) => (
                <span
                  key={tick}
                  style={{ left: `${ratioToLogPct(tick)}%` }}
                  className="absolute -translate-x-1/2"
                >
                  {tick}×
                </span>
              ))}
            </div>
          </div>

          {/* Advanced-only: Full 8-Column Regression Coefficient & Diagnostics Table */}
          {advanced && (
            <div className="overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100/90 text-[11px] font-bold uppercase text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2.5">Underpinning Factor</th>
                    <th className="px-3 py-2.5">Domain</th>
                    <th className="px-3 py-2.5 text-right">Log-Effect β (SE)</th>
                    <th className="px-3 py-2.5 text-right">{data.model.effect_label} [95% CI]</th>
                    <th className="px-3 py-2.5 text-right">Wald z</th>
                    <th className="px-3 py-2.5 text-right">p-value (FDR q)</th>
                    <th className="px-3 py-2.5 text-right">
                      {modelType === 'negbin_irr' || modelType === 'binomial_logit'
                        ? 'AME (/1k)'
                        : 'AME (pp)'}
                    </th>
                    <th className="px-3 py-2.5 text-right">VIF</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {data.factors.map((f) => {
                    const selected = f.key === (activeProfile?.key || selectedFactorKey);
                    return (
                      <tr
                        key={f.key}
                        onClick={() => setSelectedFactorKey(f.key)}
                        className={`cursor-pointer transition-colors ${
                          selected ? 'bg-teal-50/70' : 'hover:bg-slate-50/80'
                        }`}
                      >
                        <td className="px-3 py-2.5">
                          <div className="font-bold text-slate-900">{f.label}</div>
                          <div className="text-[11px] text-slate-500">{f.scale_note}</div>
                        </td>
                        <td className="px-3 py-2.5">
                          <Badge variant="slate">{f.domain}</Badge>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                          {f.beta_std >= 0 ? `+${f.beta_std.toFixed(3)}` : f.beta_std.toFixed(3)}{' '}
                          <span className="text-slate-400">({f.se_std.toFixed(3)})</span>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono font-bold">
                          <span
                            className={
                              !f.is_significant
                                ? 'text-slate-600'
                                : f.beta_std > 0
                                  ? 'text-purple-800'
                                  : 'text-teal-800'
                            }
                          >
                            {f.effect_ratio.toFixed(2)}×
                          </span>{' '}
                          <span className="text-[11px] font-normal text-slate-500">
                            [{f.ci_lower_95.toFixed(2)}–{f.ci_upper_95.toFixed(2)}]
                          </span>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-slate-700">
                          {f.z_stat.toFixed(2)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <span
                            className={
                              f.is_significant ? 'font-bold text-slate-900' : 'text-slate-500'
                            }
                          >
                            {formatPValue(f.p_value)}
                          </span>{' '}
                          <span className="text-[10px] text-slate-400">
                            (q={f.q_value < 0.001 ? '<.001' : f.q_value.toFixed(3)})
                          </span>
                        </td>
                        <td
                          className={`px-3 py-2.5 text-right font-mono font-semibold ${
                            f.ame_pp > 0
                              ? 'text-purple-700'
                              : f.ame_pp < 0
                                ? 'text-teal-700'
                                : 'text-slate-500'
                          }`}
                        >
                          {f.ame_pp > 0 ? `+${f.ame_pp.toFixed(2)}` : f.ame_pp.toFixed(2)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">
                          <span
                            className={
                              f.vif > 7
                                ? 'rounded bg-amber-100 px-1.5 py-0.5 font-bold text-amber-900'
                                : 'text-slate-600'
                            }
                          >
                            {f.vif.toFixed(2)}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Section 2: Selected Factor Visual Explorer */}
      {activeProfile && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-6">
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-purple-600" />
                  <CardTitle>Factor Response Curve</CardTitle>
                </div>
                <select
                  aria-label="Select factor to inspect"
                  value={activeProfile.key}
                  onChange={(e) => setSelectedFactorKey(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-semibold text-slate-900"
                >
                  {data.factors.map((f) => (
                    <option key={f.key} value={f.key}>
                      {f.label}
                    </option>
                  ))}
                </select>
              </div>
              <CardDescription>
                {activeFactorMeta?.description || activeProfile.label} (holding other factors at
                typical levels).
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart
                    data={activeProfile.response_curve}
                    margin={{ top: 10, right: 18, left: -8, bottom: 8 }}
                  >
                    <defs>
                      <linearGradient id="factorCiGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#0d9488" stopOpacity={0.26} />
                        <stop offset="95%" stopColor="#0d9488" stopOpacity={0.04} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="x"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      label={{
                        value: `${activeProfile.label} (${activeProfile.unit})`,
                        position: 'insideBottom',
                        offset: -4,
                        fontSize: 10,
                        fill: '#64748b',
                      }}
                    />
                    <YAxis
                      tick={{ fontSize: 11, fill: '#475569' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (!active || !payload || payload.length === 0) return null;
                        const pt = payload[0].payload;
                        return (
                          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-md text-xs space-y-1">
                            <div className="font-bold text-slate-900">
                              {activeProfile.label}: {pt.x} {activeProfile.unit}
                            </div>
                            <div className="text-teal-800 font-semibold">
                              {activeProfile.y_axis_unit}: <strong>{pt.predicted}</strong>
                            </div>
                            <div className="text-slate-500">
                              95% Confidence Band: {pt.lower_95} – {pt.upper_95}
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="ci_band"
                      name="95% Confidence Interval"
                      stroke="none"
                      fill="url(#factorCiGrad)"
                    />
                    <Line
                      type="monotone"
                      dataKey="predicted"
                      name={activeProfile.y_axis_unit}
                      stroke="#0d9488"
                      strokeWidth={2.75}
                      dot={activeProfile.is_binary ? { r: 4, fill: '#0d9488' } : false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>

          <Card className="lg:col-span-6">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-teal-600" />
                  <CardTitle>
                    Observed Referral Rate by {activeProfile.is_binary ? 'Regime' : 'Group'}
                  </CardTitle>
                </div>
                <Badge variant="slate">{activeProfile.empirical_bins.length} Groups</Badge>
              </div>
              <CardDescription>
                Actual surge frequency (%) and mean referral rate per 1,000 learners across observed
                levels of {activeProfile.label}.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[260px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart
                    data={activeProfile.empirical_bins}
                    margin={{ top: 10, right: 18, left: -8, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="bin_label" tick={{ fontSize: 10, fill: '#475569' }} />
                    <YAxis
                      yAxisId="left"
                      tick={{ fontSize: 10, fill: '#475569' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tick={{ fontSize: 10, fill: '#7e22ce' }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (!active || !payload || payload.length === 0) return null;
                        const b = payload[0].payload;
                        return (
                          <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-md text-xs space-y-1">
                            <div className="font-bold text-slate-900">
                              {b.bin_label} (n = {b.n_obs} periods)
                            </div>
                            <div className="text-teal-800">
                              Observed Surge Rate: <strong>{b.surge_rate_pct}%</strong>
                            </div>
                            <div className="text-purple-800">
                              Mean Referral Rate: <strong>{b.mean_rate_per_1000} / 1,000</strong>
                            </div>
                            <div className="text-slate-500">
                              Avg Referrals / Period: {b.mean_referrals}
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar
                      yAxisId="left"
                      dataKey="surge_rate_pct"
                      name="Observed Surge Share (%)"
                      fill="#0d9488"
                      radius={[6, 6, 0, 0]}
                    />
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="mean_rate_per_1000"
                      name="Mean Referrals / 1,000"
                      stroke="#7e22ce"
                      strokeWidth={2.5}
                      dot={{ r: 3.5, fill: '#7e22ce' }}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Section 3 (Advanced-only): Counterfactual Log-Odds Simulator + Validation & Collinearity Diagnostics */}
      {advanced && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <Card className="lg:col-span-6">
            <CardHeader className="border-b border-slate-100 pb-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Sliders className="h-4 w-4 text-purple-600" />
                  <CardTitle>Counterfactual Cohort Risk &amp; Log-Odds Simulator</CardTitle>
                </div>
                <button
                  type="button"
                  onClick={resetSimToMeans}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:text-teal-900 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset to Sample Mean
                </button>
              </div>
              <CardDescription>
                Adjust cohort attendance, pastoral/bursary indicators, vulnerability share, and
                calendar flags to evaluate the fitted regression equation in real time.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4 pt-4">
              {simPrediction && (
                <div className="rounded-xl border border-purple-200 bg-purple-50/40 p-3.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                  <div>
                    <div className="text-[11px] font-bold uppercase tracking-wider text-purple-900">
                      Model-Implied Cohort Outcome
                    </div>
                    <div className="flex items-baseline gap-2 mt-0.5">
                      <span className="font-display text-3xl font-extrabold text-slate-900">
                        {simPrediction.primaryValue}
                      </span>
                      <span className="text-xs font-bold text-purple-800">
                        {simPrediction.unit}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-600 mt-0.5">
                      {simPrediction.secondaryText}
                    </p>
                  </div>
                  {simPrediction.topDrivers.length > 0 && (
                    <div className="text-xs space-y-1 border-t sm:border-t-0 sm:border-l border-purple-200 pt-2 sm:pt-0 sm:pl-3">
                      <div className="font-bold text-slate-700 text-[11px]">
                        Active Log-Odds Shifts:
                      </div>
                      {simPrediction.topDrivers.map((d) => (
                        <div key={d.label} className="flex justify-between gap-3 text-[11px]">
                          <span className="text-slate-600 truncate">{d.label}:</span>
                          <span
                            className={`font-mono font-bold ${
                              d.deltaLogit > 0 ? 'text-purple-700' : 'text-teal-700'
                            }`}
                          >
                            {d.deltaLogit > 0
                              ? `+${d.deltaLogit.toFixed(2)}`
                              : d.deltaLogit.toFixed(2)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-h-[300px] overflow-y-auto pr-1">
                {data.factors.map((f) => {
                  const val = simValues[f.key] ?? (f.is_binary ? 0 : f.sample_mean);
                  if (f.is_binary) {
                    return (
                      <button
                        key={f.key}
                        type="button"
                        onClick={() =>
                          setSimValues((s) => ({ ...s, [f.key]: val >= 0.5 ? 0 : 1 }))
                        }
                        className={`flex items-center justify-between rounded-xl border px-3 py-2 text-left text-xs transition-all cursor-pointer ${
                          val >= 0.5
                            ? 'border-purple-400 bg-purple-50 text-purple-950 font-bold'
                            : 'border-slate-200 bg-slate-50/70 text-slate-700'
                        }`}
                      >
                        <span className="truncate pr-2">{f.short_label}</span>
                        <Badge variant={val >= 0.5 ? 'purple' : 'slate'}>
                          {val >= 0.5 ? 'Active (1)' : 'Off (0)'}
                        </Badge>
                      </button>
                    );
                  }

                  const step = Number(
                    Math.max(0.1, (f.sample_max - f.sample_min) / 40).toFixed(1)
                  );
                  return (
                    <div
                      key={f.key}
                      className="rounded-xl border border-slate-200 bg-slate-50/50 px-3 py-2"
                    >
                      <div className="flex justify-between text-[11px] mb-1 gap-1">
                        <span className="font-semibold text-slate-700 truncate">
                          {f.short_label}
                        </span>
                        <span className="font-mono font-bold text-slate-900 shrink-0">
                          {Number(val).toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={f.sample_min}
                        max={f.sample_max}
                        step={step}
                        value={val}
                        onChange={(e) =>
                          setSimValues((s) => ({ ...s, [f.key]: Number(e.target.value) }))
                        }
                        className="w-full accent-teal-600 cursor-pointer"
                      />
                    </div>
                  );
                })}
              </div>
            </CardContent>
          </Card>

          <Card className="lg:col-span-6">
            <CardHeader className="border-b border-slate-100 pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle>Validation &amp; Collinearity Diagnostics</CardTitle>
                <div className="inline-flex rounded-xl bg-slate-100 p-1">
                  {(
                    [
                      { id: 'roc', label: 'ROC Curve' },
                      { id: 'calibration', label: 'Calibration' },
                      { id: 'collinearity', label: 'Collinearity' },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setDiagView(tab.id)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-all cursor-pointer ${
                        diagView === tab.id
                          ? 'bg-slate-900 text-white shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>
              <CardDescription>
                {diagView === 'roc' &&
                  `5-fold stratified out-of-sample Receiver Operating Characteristic curve (AUC = ${summary.cv_roc_auc.toFixed(3)}).`}
                {diagView === 'calibration' &&
                  `Predicted vs. observed surge event rates across out-of-sample probability quantiles (Brier = ${summary.brier_score.toFixed(4)}).`}
                {diagView === 'collinearity' &&
                  `Strongest pairwise Pearson correlations among underpinning covariates (Max VIF = ${summary.max_vif.toFixed(2)}).`}
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-4">
              {diagView === 'roc' && (
                <div className="h-[290px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart
                      data={diagnostics.roc_curve}
                      margin={{ top: 8, right: 16, left: -10, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis
                        dataKey="fpr"
                        type="number"
                        domain={[0, 1]}
                        tick={{ fontSize: 10, fill: '#475569' }}
                        label={{
                          value: 'False Positive Rate (1 − Specificity)',
                          position: 'insideBottom',
                          offset: -4,
                          fontSize: 10,
                        }}
                      />
                      <YAxis
                        domain={[0, 1]}
                        tick={{ fontSize: 10, fill: '#475569' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip />
                      <Line
                        type="linear"
                        dataKey="diagonal"
                        name="Random Chance (AUC 0.50)"
                        stroke="#94a3b8"
                        strokeDasharray="4 4"
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="tpr"
                        name={`Logistic CV ROC (AUC ${summary.cv_roc_auc.toFixed(3)})`}
                        stroke="#0d9488"
                        strokeWidth={2.75}
                        dot={false}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              )}

              {diagView === 'calibration' && (
                <div className="h-[290px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart
                      data={diagnostics.calibration_curve}
                      margin={{ top: 8, right: 16, left: -10, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="bin" tick={{ fontSize: 11, fill: '#475569' }} />
                      <YAxis
                        tick={{ fontSize: 11, fill: '#475569' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar
                        dataKey="observed_pct"
                        name="Observed Surge Rate (%)"
                        fill="#0d9488"
                        radius={[5, 5, 0, 0]}
                      />
                      <Line
                        type="monotone"
                        dataKey="predicted_pct"
                        name="Mean Predicted Probability (%)"
                        stroke="#7e22ce"
                        strokeWidth={2.5}
                        dot={{ r: 3.5, fill: '#7e22ce' }}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              )}

              {diagView === 'collinearity' && (
                <div className="space-y-2.5 max-h-[290px] overflow-y-auto pr-1">
                  {diagnostics.top_correlated_pairs.map((pair, idx) => (
                    <div
                      key={idx}
                      className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 flex items-center justify-between gap-3"
                    >
                      <div className="text-xs font-semibold text-slate-800">
                        {pair.factor_a} <span className="text-slate-400">×</span> {pair.factor_b}
                      </div>
                      <Badge
                        variant={
                          pair.abs_r >= 0.7
                            ? 'amber'
                            : pair.pearson_r >= 0
                              ? 'purple'
                              : 'teal'
                        }
                      >
                        r ={' '}
                        {pair.pearson_r >= 0
                          ? `+${pair.pearson_r.toFixed(2)}`
                          : pair.pearson_r.toFixed(2)}
                      </Badge>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* Section 4: Anonymised Aggregate Cohort-Period Data Inspector */}
      <Card>
        <CardHeader>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="flex items-center gap-2">
                <Filter className="h-4 w-4 text-teal-600" />
                <CardTitle>Anonymised Cohort Data Inspector</CardTitle>
              </div>
              <CardDescription>
                Browse underlying aggregate cohort-period counts and surge periods (zero individual
                student records).
              </CardDescription>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  placeholder="Filter cohort or period..."
                  value={recordSearch}
                  onChange={(e) => setRecordSearch(e.target.value)}
                  className="rounded-xl border border-slate-300 bg-slate-50 pl-8 pr-3 py-1.5 text-xs text-slate-800 focus:border-teal-600 focus:outline-none"
                />
              </div>
              <button
                type="button"
                onClick={() => setSurgeOnlyFilter((v) => !v)}
                className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  surgeOnlyFilter
                    ? 'border-purple-400 bg-purple-50 text-purple-900'
                    : 'border-slate-300 bg-white text-slate-700'
                }`}
              >
                {surgeOnlyFilter ? 'Surges Only' : 'All Periods'}
              </button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="overflow-x-auto rounded-xl border border-slate-200 max-h-[340px]">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-100 text-[11px] font-bold uppercase text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="px-3 py-2.5">Period</th>
                  <th className="px-3 py-2.5">Cohort / Slice</th>
                  <th className="px-3 py-2.5 text-right">Enrolments</th>
                  <th className="px-3 py-2.5 text-right">Referrals</th>
                  <th className="px-3 py-2.5 text-right">Rate / 1k</th>
                  {advanced &&
                    inspectorExtraCols.map((c) => (
                      <th key={c.key} className="px-3 py-2.5 text-right">
                        {c.short_label}
                      </th>
                    ))}
                  <th className="px-3 py-2.5 text-center">Status</th>
                  {advanced && <th className="px-3 py-2.5 text-right">Model Surge Prob</th>}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {filteredRecords.slice(0, 45).map((rec, idx) => (
                  <tr key={idx} className="hover:bg-slate-50/80">
                    <td className="px-3 py-2 font-mono text-slate-700 whitespace-nowrap">
                      {rec.period}
                    </td>
                    <td className="px-3 py-2 font-semibold text-slate-900 max-w-[230px] truncate">
                      {rec.cohort}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-slate-600">
                      {Number(rec.enrolments).toLocaleString()}
                    </td>
                    <td className="px-3 py-2 text-right font-mono font-bold text-slate-900">
                      {rec.referrals}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-slate-800">
                      {Number(rec.rate_per_1000).toFixed(2)}
                    </td>
                    {advanced &&
                      inspectorExtraCols.map((c) => (
                        <td key={c.key} className="px-3 py-2 text-right font-mono text-slate-600">
                          {rec[c.key] ?? '—'}
                        </td>
                      ))}
                    <td className="px-3 py-2 text-center">
                      {Number(rec.surge_flag) === 1 ? (
                        <Badge variant="purple">Surge</Badge>
                      ) : (
                        <Badge variant="slate">Normal</Badge>
                      )}
                    </td>
                    {advanced && (
                      <td className="px-3 py-2 text-right font-mono font-bold text-teal-800">
                        {Number(rec.predicted_prob_pct).toFixed(1)}%
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {advanced && (
            <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 space-y-1.5">
              <div className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-600" />
                Statistical Inference &amp; Safeguarding Governance Notes
              </div>
              <ul className="list-disc pl-5 space-y-1 text-xs text-slate-600">
                {data.methodology_notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </div>
          )}
        </CardContent>
      </Card>

      <AdvancedHintBar summary="Regression model selector, full coefficient table, log-odds simulator, ROC/calibration diagnostics & CSV export" />
    </div>
  );
};
