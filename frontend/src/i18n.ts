// UI strings come from the Python i18n table (one source for CLI, TUI and GUI).
import {useCallback} from 'react';
import {getStore, useStore} from './store';

export function format(template: string, fmt?: Record<string, unknown>): string {
  if (!fmt) return template;
  return template.replace(/\{(\w+)\}/g, (whole, name: string) =>
    name in fmt ? String(fmt[name]) : whole,
  );
}

export function t(key: string, fmt?: Record<string, unknown>): string {
  const s = getStore().strings[key];
  return format(s ?? key, fmt);
}

// A translator that changes with the language, so components, memos and effects that use it
// follow a language switch.
export function useT(): typeof t {
  const strings = useStore(s => s.strings);
  return useCallback((key: string, fmt?: Record<string, unknown>) => format(strings[key] ?? key, fmt),
    [strings]);
}
