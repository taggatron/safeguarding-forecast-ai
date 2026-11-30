import React, { createContext, useContext, useEffect, useMemo, useState, useCallback } from 'react';

export type CoreNavTab = 'overview' | 'data_explorer' | 'trends' | 'telemetry' | 'data';
export type AdvancedNavTab = 'explorer' | 'comparison' | 'esoteric_forecast';
export type NavTab = CoreNavTab | AdvancedNavTab;

export interface AdvancedTabsVisibility {
  explorer: boolean;
  comparison: boolean;
  esoteric_forecast: boolean;
}

export interface UiPreferences {
  showAdvancedDetails: boolean;
  visibleAdvancedTabs: AdvancedTabsVisibility;
}

export type UiPresetMode = 'simplified' | 'advanced' | 'custom';

const STORAGE_KEY = 'sdc_safeguarding_ui_prefs_v1';

export const DEFAULT_UI_PREFERENCES: UiPreferences = {
  showAdvancedDetails: false,
  visibleAdvancedTabs: {
    explorer: false,
    comparison: false,
    esoteric_forecast: false,
  },
};

export const ADVANCED_UI_PREFERENCES: UiPreferences = {
  showAdvancedDetails: true,
  visibleAdvancedTabs: {
    explorer: true,
    comparison: true,
    esoteric_forecast: true,
  },
};

function loadInitialPreferences(): UiPreferences {
  if (typeof window === 'undefined') return DEFAULT_UI_PREFERENCES;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_UI_PREFERENCES;
    const parsed = JSON.parse(raw);
    return {
      showAdvancedDetails: Boolean(parsed?.showAdvancedDetails),
      visibleAdvancedTabs: {
        explorer: Boolean(parsed?.visibleAdvancedTabs?.explorer),
        comparison: Boolean(parsed?.visibleAdvancedTabs?.comparison),
        esoteric_forecast: Boolean(parsed?.visibleAdvancedTabs?.esoteric_forecast),
      },
    };
  } catch {
    return DEFAULT_UI_PREFERENCES;
  }
}

interface UiPreferencesContextValue {
  prefs: UiPreferences;
  mode: UiPresetMode;
  activeAdvancedCount: number;
  isSettingsOpen: boolean;
  openSettings: () => void;
  closeSettings: () => void;
  setShowAdvancedDetails: (val: boolean) => void;
  toggleAdvancedDetails: () => void;
  setAdvancedTabVisible: (tab: AdvancedNavTab, visible: boolean) => void;
  toggleAdvancedTab: (tab: AdvancedNavTab) => void;
  applyPreset: (preset: 'simplified' | 'advanced') => void;
}

const UiPreferencesContext = createContext<UiPreferencesContextValue | null>(null);

export const UiPreferencesProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [prefs, setPrefs] = useState<UiPreferences>(loadInitialPreferences);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // Ignore storage quota or private-mode errors
    }
  }, [prefs]);

  const openSettings = useCallback(() => setIsSettingsOpen(true), []);
  const closeSettings = useCallback(() => setIsSettingsOpen(false), []);

  const setShowAdvancedDetails = useCallback((val: boolean) => {
    setPrefs((prev) => ({ ...prev, showAdvancedDetails: val }));
  }, []);

  const toggleAdvancedDetails = useCallback(() => {
    setPrefs((prev) => ({ ...prev, showAdvancedDetails: !prev.showAdvancedDetails }));
  }, []);

  const setAdvancedTabVisible = useCallback((tab: AdvancedNavTab, visible: boolean) => {
    setPrefs((prev) => ({
      ...prev,
      visibleAdvancedTabs: {
        ...prev.visibleAdvancedTabs,
        [tab]: visible,
      },
    }));
  }, []);

  const toggleAdvancedTab = useCallback((tab: AdvancedNavTab) => {
    setPrefs((prev) => ({
      ...prev,
      visibleAdvancedTabs: {
        ...prev.visibleAdvancedTabs,
        [tab]: !prev.visibleAdvancedTabs[tab],
      },
    }));
  }, []);

  const applyPreset = useCallback((preset: 'simplified' | 'advanced') => {
    setPrefs(preset === 'advanced' ? ADVANCED_UI_PREFERENCES : DEFAULT_UI_PREFERENCES);
  }, []);

  const { mode, activeAdvancedCount } = useMemo(() => {
    const tabVals = Object.values(prefs.visibleAdvancedTabs);
    const enabledTabsCount = tabVals.filter(Boolean).length;
    const count = (prefs.showAdvancedDetails ? 1 : 0) + enabledTabsCount;

    let resolvedMode: UiPresetMode = 'custom';
    if (!prefs.showAdvancedDetails && enabledTabsCount === 0) {
      resolvedMode = 'simplified';
    } else if (prefs.showAdvancedDetails && enabledTabsCount === tabVals.length) {
      resolvedMode = 'advanced';
    }
    return { mode: resolvedMode, activeAdvancedCount: count };
  }, [prefs]);

  const value = useMemo(
    () => ({
      prefs,
      mode,
      activeAdvancedCount,
      isSettingsOpen,
      openSettings,
      closeSettings,
      setShowAdvancedDetails,
      toggleAdvancedDetails,
      setAdvancedTabVisible,
      toggleAdvancedTab,
      applyPreset,
    }),
    [
      prefs,
      mode,
      activeAdvancedCount,
      isSettingsOpen,
      openSettings,
      closeSettings,
      setShowAdvancedDetails,
      toggleAdvancedDetails,
      setAdvancedTabVisible,
      toggleAdvancedTab,
      applyPreset,
    ]
  );

  return <UiPreferencesContext.Provider value={value}>{children}</UiPreferencesContext.Provider>;
};

export function useUiPreferences(): UiPreferencesContextValue {
  const ctx = useContext(UiPreferencesContext);
  if (!ctx) {
    throw new Error('useUiPreferences must be used within a UiPreferencesProvider');
  }
  return ctx;
}
