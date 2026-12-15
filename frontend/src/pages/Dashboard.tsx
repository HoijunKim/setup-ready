// Overview: the verdict and one-click fixes first, then the use-case cards, then every check.
import {useMemo, useState} from 'react';
import {Badge} from '@astryxdesign/core/Badge';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading} from '@astryxdesign/core/Heading';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Selector} from '@astryxdesign/core/Selector';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Spinner} from '@astryxdesign/core/Spinner';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Text} from '@astryxdesign/core/Text';
import {CheckCircleIcon} from '@heroicons/react/24/outline';
import {act, run} from '../actions';
import {useT} from '../i18n';
import {useStore} from '../store';
import type {PresetCard, ReportView, Row, SessionState} from '../types';
import {RemedyButtons, SevDot} from '../ui';

export function Dashboard() {
  const state = useStore(s => s.state)!;
  const report = state.report;
  return (
    <VStack gap={6}>
      <Hero state={state} />
      {report ? (
        <>
          {state.profile === 'all' && report.presets.length > 0 && <Presets presets={report.presets} />}
          <Checks report={report} />
          {state.tests.length > 0 && <SelfTests state={state} />}
        </>
      ) : (
        state.scan.state === 'scanning' && <LoadingRows />
      )}
    </VStack>
  );
}

function ago(ts: number | null, lang: string): string {
  if (!ts) return '';
  const secs = Math.round(ts - Date.now() / 1000);
  const fmt = new Intl.RelativeTimeFormat(lang, {numeric: 'auto'});
  if (Math.abs(secs) < 60) return fmt.format(secs, 'second');
  if (Math.abs(secs) < 3600) return fmt.format(Math.round(secs / 60), 'minute');
  return fmt.format(Math.round(secs / 3600), 'hour');
}

const PICK = '__pick__';

function ProfilePicker({state}: {state: SessionState}) {
  const t = useT();
  const options = useMemo(() => {
    const presets = state.profiles.filter(p => p.kind === 'preset');
    const recent = state.recent_projects.filter(p => p !== state.project_dir).slice(0, 5);
    return [
      {value: 'all', label: t('profile.all')},
      {type: 'section' as const, title: t('web.presets'),
        options: presets.map(p => ({value: p.id, label: p.label}))},
      {type: 'section' as const, title: t('profile.project'), options: [
        ...(state.project_dir
          ? [{value: 'project', label: state.project_name, description: state.project_dir}] : []),
        ...recent.map(p => ({value: `recent:${p}`, label: p.split(/[\\/]/).filter(Boolean).pop() ?? p,
          description: p})),
        {value: PICK, label: t('web.choose_project')},
      ]},
    ];
  }, [state.profiles, state.recent_projects, state.project_dir, state.project_name, t]);

  return (
    <Selector
      label={t('web.check')}
      labelTooltip={t('profile.tip')}
      width={300}
      options={options}
      value={state.profile}
      onChange={v => {
        if (!v || v === state.profile) return;
        if (v === PICK) void act('pick_project');
        else if (v.startsWith('recent:')) void run('set_profile', 'project', v.slice(7));
        else void run('set_profile', v);
      }}
    />
  );
}

function Hero({state}: {state: SessionState}) {
  const t = useT();
  const report = state.report;
  const scanning = state.scan.state === 'scanning';
  const target = state.targets.find(tg => tg.python === state.python)?.name ?? t('env.current');
  const sev = report ? ({ready: 'pass', warn: 'warn', fail: 'fail'} as const)[report.verdict.sev] : 'info';

  return (
    <Card padding={5}>
      <VStack gap={4}>
        <HStack hAlign="between" vAlign="start" gap={4} wrap="wrap">
          <VStack gap={2}>
            <HStack gap={2} vAlign="center">
              {scanning ? <Spinner size="md" /> : <SevDot sev={sev} />}
              <Heading level={2}>
                {report ? report.verdict.text : scanning ? t('status.scanning') : t('verdict.scan_failed')}
              </Heading>
            </HStack>
            <Text type="supporting">
              {[target, scanning ? t('status.scanning') : t('web.checked', {t: ago(state.scan.last, state.lang)})]
                .filter(Boolean).join('  -  ')}
            </Text>
            {report && (
              <HStack gap={1}>
                <Badge variant="success" label={t('web.count.pass', {n: report.counts.ok})} />
                {report.counts.warn > 0 && <Badge variant="warning" label={t('web.count.warn', {n: report.counts.warn})} />}
                {report.counts.fail > 0 && <Badge variant="error" label={t('web.count.fail', {n: report.counts.fail})} />}
              </HStack>
            )}
          </VStack>
          <ProfilePicker state={state} />
        </HStack>
        {state.scan.failed && <Banner status="error" title={t('verdict.scan_failed')} description={state.scan.failed} />}
        {report?.fixall.needs_target && <Banner status="info" title={t('remedy.pick_env_first')} />}
        {report && report.fixall.steps > 0 && (
          <HStack gap={2} vAlign="center" wrap="wrap">
            <Button
              label={t('web.fixall')}
              variant="primary"
              size="lg"
              isDisabled={state.busy}
              clickAction={() => act('plan_fix_all')}
            />
            <Text type="supporting">{t('web.fixall_tip')}</Text>
          </HStack>
        )}
      </VStack>
    </Card>
  );
}

function Presets({presets}: {presets: PresetCard[]}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  return (
    <VStack gap={3}>
      <VStack gap={1}>
        <Heading level={2}>{t('web.presets')}</Heading>
        <Text type="supporting">{t('web.presets_tip')}</Text>
      </VStack>
      <Grid columns={{minWidth: 240, repeat: 'fill'}} gap={3}>
        {presets.map(p => (
          <Card key={p.id}>
            <VStack gap={3}>
              <HStack hAlign="between" vAlign="center" gap={2}>
                <Heading level={3} maxLines={1}>{p.label}</Heading>
                <StatusDot variant={p.ready ? 'success' : 'neutral'}
                  label={p.ready ? t('web.preset_ready') : t('web.preset_not_ready')} />
              </HStack>
              <ProgressBar label={t('web.preset_count', {have: p.have, total: p.total})}
                value={p.have} max={Math.max(p.total, 1)} variant={p.ready ? 'success' : 'accent'} />
              <Text type="supporting" maxLines={2}>
                {p.ready ? t('web.preset_ready_n', {n: p.total}) : t('web.preset_missing', {list: p.missing})}
              </Text>
              <HStack gap={2} wrap="wrap">
                {!p.ready && p.remedies.length > 0 && (
                  <Button label={t('web.install_missing')} size="sm" variant="primary" isDisabled={busy}
                    clickAction={() => act('plan_preset', p.id)} />
                )}
                <Button label={t('web.check_only')} size="sm" variant="ghost"
                  clickAction={() => run('set_profile', p.id)} />
              </HStack>
            </VStack>
          </Card>
        ))}
      </Grid>
    </VStack>
  );
}

function CheckRow({row}: {row: Row}) {
  return (
    <ListItem
      startContent={<SevDot sev={row.sev} />}
      label={row.title}
      description={
        <VStack gap={0.5}>
          <Text type="supporting" maxLines={2}>{row.detail}</Text>
          {row.hint && <Text type="code" size="sm" color="secondary" maxLines={2}>{row.hint}</Text>}
        </VStack>
      }
      endContent={<RemedyButtons check={row.name} remedies={row.remedies} />}
    />
  );
}

function Checks({report}: {report: ReportView}) {
  const t = useT();
  const problems = report.categories.flatMap(c => c.rows).filter(r => r.sev === 'fail' || r.sev === 'warn');
  const [view, setView] = useState<'problems' | 'all'>(problems.length ? 'problems' : 'all');
  const total = report.categories.reduce((n, c) => n + c.rows.length, 0);

  return (
    <VStack gap={3}>
      <HStack hAlign="between" vAlign="center" gap={3} wrap="wrap">
        <Heading level={2}>{t('web.checks')}</Heading>
        <SegmentedControl label={t('web.checks')} value={view} onChange={v => setView(v as 'problems' | 'all')} size="sm">
          <SegmentedControlItem value="problems" label={t('web.needs_attention', {n: problems.length})} />
          <SegmentedControlItem value="all" label={t('web.all_checks', {n: total})} />
        </SegmentedControl>
      </HStack>
      {view === 'problems' ? (
        problems.length ? (
          <Card padding={0}>
            <List hasDividers>
              {problems.map(r => <CheckRow key={r.name} row={r} />)}
            </List>
          </Card>
        ) : (
          <EmptyState isCompact icon={<Icon icon={CheckCircleIcon} size="lg" />} title={t('web.no_problems')} />
        )
      ) : (
        report.categories.map(c => (
          <VStack key={c.id} gap={2}>
            <Heading level={3}>{c.title}</Heading>
            <Card padding={0}>
              <List hasDividers>
                {c.rows.map(r => <CheckRow key={r.name} row={r} />)}
              </List>
            </Card>
          </VStack>
        ))
      )}
    </VStack>
  );
}

function SelfTests({state}: {state: SessionState}) {
  const t = useT();
  return (
    <VStack gap={3}>
      <HStack hAlign="between" vAlign="center">
        <VStack gap={1}>
          <Heading level={2}>{t('web.selftests')}</Heading>
          <Text type="supporting">{t('web.selftests_tip')}</Text>
        </VStack>
        <Button label={t('test.runall')} size="sm" isDisabled={state.busy} clickAction={() => act('run_tests', null)} />
      </HStack>
      <Card padding={0}>
        <List hasDividers>
          {state.tests.map(test => (
            <ListItem
              key={test.id}
              startContent={
                <StatusDot
                  variant={test.result == null ? 'neutral' : test.result.ok ? 'success' : 'error'}
                  label={test.result == null ? t('test.pending') : test.result.ok ? t('web.sev.pass') : t('web.sev.fail')}
                />
              }
              label={test.label}
              description={test.result?.detail || t('test.pending')}
              endContent={<Button label={t('test.run')} size="sm" variant="ghost" isDisabled={state.busy}
                clickAction={() => act('run_tests', [test.id])} />}
            />
          ))}
        </List>
      </Card>
    </VStack>
  );
}

function LoadingRows() {
  return (
    <VStack gap={3}>
      <Skeleton height={120} />
      <Grid columns={{minWidth: 240, repeat: 'fill'}} gap={3}>
        {[0, 1, 2, 3].map(i => <Skeleton key={i} height={150} index={i} />)}
      </Grid>
      <Skeleton height={240} index={4} />
    </VStack>
  );
}
