// Shapes sent by the Python side (core_session.Session.state and friends).

export type Sev = 'pass' | 'warn' | 'fail' | 'info';

export type RemedyView = {
  id: string;
  kind: string;
  label: string;
  danger: boolean;
  note: string;
  cmd: string;
};

export type Row = {
  name: string;
  sev: Sev;
  title: string;
  detail: string;
  hint: string;
  remedies: RemedyView[];
};

export type Category = {id: string; title: string; rows: Row[]};

export type PresetCard = {
  id: string;
  label: string;
  ready: boolean;
  have: number;
  total: number;
  missing: string;
  remedies: RemedyView[];
};

export type ReportView = {
  verdict: {text: string; sev: 'ready' | 'warn' | 'fail'};
  counts: {ok: number; warn: number; fail: number; info: number};
  categories: Category[];
  presets: PresetCard[];
  fixall: {available: boolean; steps: number; needs_target: boolean};
};

export type JobInfo = {
  id: number;
  kind: string;
  title: string;
  exclusive: boolean;
  state: 'running' | 'done' | 'failed' | 'cancelled';
  rc: number | null;
  error: string;
  started: number;
  ended: number | null;
};

export type Target = {label: string; python: string; name: string};

export type TestView = {
  id: string;
  label: string;
  result: {ok: boolean | null; detail: string} | null;
};

export type ProfileInfo = {id: string; label: string; kind: 'overview' | 'preset' | 'project'};

export type SessionState = {
  version: string;
  lang: 'en' | 'ko';
  theme: 'auto' | 'light' | 'dark';
  frozen: boolean;
  probe: boolean;
  profile: string;
  profiles: ProfileInfo[];
  project_dir: string;
  project_name: string;
  recent_projects: string[];
  python: string;
  targets: Target[];
  target_label: string;
  env: {manager: string; kind: string; prefix: string};
  scan: {state: 'idle' | 'scanning'; failed: string; last: number | null};
  report: ReportView | null;
  tests: TestView[];
  busy: boolean;
  job: JobInfo | null;
};

export type Plan = {
  id: string;
  title: string;
  steps: {label: string; cmd: string}[];
  confirm: 'none' | 'yesno' | 'type';
  confirm_word: string;
  danger: boolean;
  note: string;
  warnings: string[];
  choices: string[];
};

// Reply of an action: a plan to confirm, a started job, or an instant action for the UI.
export type ActionReply = {
  plan?: Plan;
  job?: JobInfo;
  open?: string;
  copy?: string;
  message?: string;
  ok?: boolean;
};

export type AppEvent = {event: string; data: any};

export type PackagesState = {
  target: {python: string; label: string; kind: string; backend: string; is_shared: boolean; conda: string | null} | null;
  rows: {name: string; version: string; latest: string; outdated: boolean}[];
  curated: {key: string; title: string; items: {name: string; desc: string; installed: string}[]}[];
  search: {query: string; status: 'idle' | 'pending' | 'hit' | 'miss'; hit: {name: string; version: string; summary: string} | null; source: string};
  details:
    | {name: string; version: string; summary: string; requires: string[]; required_by: string[]; location: string; home_page: string}
    | string
    | null;
  options: {channels: string; force_pip: boolean; dry_run: boolean};
  loading: boolean;
  mixed_env: boolean;
  pip_missing: boolean;
  message: string;
};

export type EnvInfo = {
  id: string; label: string; name: string; python: string; kind: string; backend: string;
  prefix: string; is_base: boolean; is_shared: boolean; current: boolean; running: boolean;
};

export type EnvsState = {
  envs: EnvInfo[];
  conda: {available: boolean; exe: string | null; flavor: string};
  defaults: {venv_dir: string; python_version: string; channels: string};
  loading: boolean;
  last: {created: string | null};
};
