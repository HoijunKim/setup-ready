// One app-wide store fed by Python events. Components read it with useStore(selector).
import {useSyncExternalStore} from 'react';
import {onEvent} from './bridge';
import type {AppEvent, EnvsState, JobInfo, PackagesState, Plan, SessionState} from './types';

export type Page = 'dashboard' | 'packages' | 'environments' | 'activity';

export type Notice = {id: number; text: string; tone: 'info' | 'success' | 'error'};

export type Store = {
  ready: boolean;
  fatal: string;
  state: SessionState | null;
  strings: Record<string, string>;
  packages: PackagesState | null;
  envs: EnvsState | null;
  jobs: JobInfo[];
  logs: Record<number, string[]>;
  plan: Plan | null;
  notices: Notice[];
  page: Page;
  activityJob: number | null;   // the job shown on the Activity page (null: the newest)
};

let store: Store = {
  ready: false,
  fatal: '',
  state: null,
  strings: {},
  packages: null,
  envs: null,
  jobs: [],
  logs: {},
  plan: null,
  notices: [],
  page: 'dashboard',
  activityJob: null,
};

const subs = new Set<() => void>();
let frame = 0;

function notify(): void {
  // Coalesce bursts (streamed pip output) into one render per animation frame.
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    for (const fn of subs) fn();
  });
}

export function setStore(patch: Partial<Store> | ((s: Store) => Partial<Store>)): void {
  const next = typeof patch === 'function' ? patch(store) : patch;
  store = {...store, ...next};
  notify();
}

export function getStore(): Store {
  return store;
}

export function useStore<T>(select: (s: Store) => T): T {
  return useSyncExternalStore(
    fn => {
      subs.add(fn);
      return () => {
        subs.delete(fn);
      };
    },
    () => select(store),
  );
}

let noticeId = 0;

export function notice(text: string, tone: Notice['tone'] = 'info'): void {
  const id = ++noticeId;
  setStore(s => ({notices: [...s.notices, {id, text, tone}]}));
}

export function dropNotice(id: number): void {
  setStore(s => ({notices: s.notices.filter(n => n.id !== id)}));
}

const MAX_LOG_LINES = 5000;

function handle(e: AppEvent): void {
  const d = e.data;
  switch (e.event) {
    case 'state':
      setStore({state: d as SessionState});
      break;
    case 'strings':
      setStore({strings: d as Record<string, string>});
      break;
    case 'job.start':
      setStore(s => {
        const jobs = [...s.jobs.filter(j => j.id !== d.id), d as JobInfo].slice(-100);
        // the logs of jobs that dropped off the list go with them
        const logs = Object.fromEntries(jobs.map(j => [j.id, j.id === d.id ? [] : (s.logs[j.id] ?? [])]));
        return {jobs, logs};
      });
      break;
    case 'job.line':
      setStore(s => {
        const lines = s.logs[d.id] ?? [];
        lines.push(d.text as string);
        if (lines.length > MAX_LOG_LINES) lines.splice(0, lines.length - MAX_LOG_LINES);
        return {logs: {...s.logs, [d.id]: lines}};
      });
      break;
    case 'job.done':
      setStore(s => ({jobs: s.jobs.map(j => (j.id === d.id ? (d as JobInfo) : j))}));
      break;
    case 'packages':
      setStore({packages: d});
      break;
    case 'envs':
      setStore({envs: d});
      break;
    case 'packages.preview':
    case 'envs.offer_delete':
      setStore({plan: d.plan as Plan});
      break;
    case 'notice':
      notice(d.text as string, (d.tone as Notice['tone']) ?? 'info');
      break;
    default:
      break;
  }
}

onEvent(handle);
