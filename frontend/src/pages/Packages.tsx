// Packages of the target environment: search PyPI as you type, install, upgrade, remove.
import {useEffect, useMemo, useRef, useState} from 'react';
import {Badge} from '@astryxdesign/core/Badge';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading} from '@astryxdesign/core/Heading';
import {Link} from '@astryxdesign/core/Link';
import {List, ListItem} from '@astryxdesign/core/List';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Spinner} from '@astryxdesign/core/Spinner';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {Switch} from '@astryxdesign/core/Switch';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {act, copyText, run} from '../actions';
import {useT} from '../i18n';
import {notice, useStore} from '../store';
import type {PackagesState} from '../types';

const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;   // a bare package name: worth a PyPI lookup

async function pickThen(kind: string, save: string | null, method: string): Promise<void> {
  const path = await run<string | null>(save ? 'pick_save' : 'pick_open', kind, save ?? undefined);
  if (path) await act(method, path);
}

export function Packages() {
  const t = useT();
  const pk = useStore(s => s.packages);
  const busy = useStore(s => s.state?.busy ?? false);
  const listedFor = useRef<string | null>(null);

  // Load the list the first time a target is shown (and again after the target changes).
  useEffect(() => {
    const py = pk?.target?.python ?? null;
    if (py && listedFor.current !== py && !pk!.rows.length && !pk!.loading && !busy) {
      listedFor.current = py;
      void run('packages.refresh');
    }
  }, [pk?.target?.python, pk?.rows.length, pk?.loading, busy]);

  if (!pk) return <Skeleton height={320} />;
  if (!pk.target) return <EmptyState title={t('pkg.no_target_frozen')} />;

  return (
    <VStack gap={6}>
      <HStack gap={2} vAlign="center" wrap="wrap">
        <Text type="supporting">{pk.target.label === 'current' ? t('env.current') : pk.target.label}</Text>
        <Badge label={pk.target.backend} />
        <Text type="code" size="sm" color="secondary" maxLines={1}>{pk.target.python}</Text>
      </HStack>
      {pk.target.is_shared && <Banner status="warning" title={t('pkg.warn_base')} />}
      {pk.mixed_env && <Banner status="info" title={t('pkg.mixed_env')} />}
      {pk.pip_missing && !pk.target.is_shared && (
        <Banner status="warning" title={t('web.pip_missing')}
          endContent={<Button label={t('remedy.ensurepip')} size="sm" isDisabled={busy}
            clickAction={() => act('packages.install_pip')} />} />
      )}
      {pk.message && <Banner status="info" title={pk.message} />}
      <InstallBox pk={pk} />
      <Installed pk={pk} />
      <Details pk={pk} />
      <Curated pk={pk} />
      {pk.target.backend !== 'pip' && <CondaOptions key={pk.options.channels} pk={pk} />}
    </VStack>
  );
}

function InstallBox({pk}: {pk: PackagesState}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  const [q, setQ] = useState('');

  useEffect(() => {
    const name = q.trim();
    if (!NAME.test(name)) return;
    const timer = window.setTimeout(() => void run('packages.search', name), 450);
    return () => window.clearTimeout(timer);
  }, [q]);

  const specs = q.split(/[\s,]+/).filter(Boolean);
  const s = pk.search;
  const shown = s.query === q.trim();

  return (
    <Card>
      <VStack gap={3}>
        <HStack gap={2} vAlign="end" wrap="wrap">
          <TextInput
            label={t('pkg.install_label')}
            placeholder={t('pkg.install_placeholder')}
            value={q}
            onChange={setQ}
            onEnter={() => !busy && specs.length && void act('packages.install', specs)}
            width={420}
            hasClear
          />
          <Button label={t('pkg.install_btn')} variant="primary" isDisabled={!specs.length || busy}
            clickAction={() => act('packages.install', specs)} />
          <Button label={t('pkg.install_req')} variant="ghost" isDisabled={busy}
            clickAction={() => pickThen('requirements', null, 'packages.install_requirements')} />
        </HStack>
        {shown && s.status === 'pending' && (
          <HStack gap={2} vAlign="center"><Spinner size="sm" /><Text type="supporting">{t('pkg.search_label')}</Text></HStack>
        )}
        {shown && s.status === 'hit' && s.hit && (
          <List>
            <ListItem
              label={`${s.hit.name} ${s.hit.version}`}
              description={s.hit.summary || s.source}
              endContent={<Button label={t('pkg.search_install', {name: s.hit.name})} size="sm" variant="primary"
                isDisabled={busy} clickAction={() => act('packages.install_search_hit')} />}
            />
          </List>
        )}
        {shown && s.status === 'miss' && (
          <HStack gap={2} vAlign="center" wrap="wrap">
            <Text type="supporting">{t('pkg.search_miss', {q: s.query})}</Text>
            <Link onClick={() => void run('packages.search_web', s.query)}>{t('pkg.search_web')}</Link>
          </HStack>
        )}
      </VStack>
    </Card>
  );
}

function Installed({pk}: {pk: PackagesState}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  const [filter, setFilter] = useState('');
  const rows = useMemo(
    () => pk.rows.filter(r => r.name.toLowerCase().includes(filter.trim().toLowerCase())),
    [pk.rows, filter],
  );
  const outdated = pk.rows.filter(r => r.outdated).length;

  return (
    <VStack gap={3}>
      <HStack hAlign="between" vAlign="end" gap={2} wrap="wrap">
        <Heading level={2}>{`${t('pkg.installed')} (${pk.rows.length})`}</Heading>
        <HStack gap={2} vAlign="end" wrap="wrap">
          <TextInput label={t('pkg.filter_placeholder')} isLabelHidden placeholder={t('pkg.filter_placeholder')}
            value={filter} onChange={setFilter} startIcon="search" size="sm" width={200} hasClear />
          <Button label={t('pkg.refresh')} size="sm" isDisabled={busy} clickAction={() => run('packages.refresh')} />
          <Button label={t('pkg.outdated')} size="sm" isDisabled={busy} clickAction={() => run('packages.outdated')} />
          {outdated > 0 && (
            <Button label={`${t('pkg.upgrade_outdated')} (${outdated})`} size="sm" variant="primary" isDisabled={busy}
              clickAction={() => act('packages.upgrade_outdated')} />
          )}
          <MoreMenu size="sm" label={t('web.more')} alignment="end" isDisabled={busy} items={[
            {label: t('pkg.check'), onClick: () => void run('packages.check')},
            {label: t('pkg.cache_info'), onClick: () => void run('packages.cache_info')},
            {label: t('pkg.cache_purge'), variant: 'destructive', onClick: () => void act('packages.cache_purge')},
            {type: 'divider'},
            {label: t('pkg.export_req'), onClick: () => void pickThen('requirements', 'requirements.txt', 'packages.export_requirements')},
            {label: t('pkg.copy_cmd'), onClick: async () => {
              const cmd = await run<string>('packages.copy_last_command');
              if (cmd) { await copyText(cmd); notice(t('pkg.copied'), 'success'); }
            }},
          ]} />
        </HStack>
      </HStack>
      {pk.loading && !pk.rows.length ? (
        <Skeleton height={240} />
      ) : (
        <Card padding={0}>
          <Table
            data={rows}
            idKey="name"
            density="compact"
            hasHover
            columns={[
              {key: 'name', header: t('pkg.col_name'), renderCell: r => (
                <Link onClick={() => void run('packages.details', r.name)}>{r.name}</Link>)},
              {key: 'version', header: t('pkg.col_version')},
              {key: 'latest', header: t('pkg.col_latest'), renderCell: r => (
                r.outdated ? <Badge variant="warning" label={r.latest} /> : <Text type="supporting">{r.latest}</Text>)},
              {key: 'actions', header: '', align: 'end', renderCell: r => (
                <MoreMenu size="sm" label={t('web.more')} alignment="end" isDisabled={busy} items={[
                  {label: t('pkg.details'), onClick: () => void run('packages.details', r.name)},
                  {label: t('pkg.upgrade'), onClick: () => void act('packages.upgrade', [r.name])},
                  {label: t('pkg.uninstall'), variant: 'destructive', onClick: () => void act('packages.uninstall', [r.name])},
                ]} />)},
            ]}
            emptyState={<EmptyState isCompact title={filter ? t('web.no_match') : t('web.no_packages')} />}
          />
        </Card>
      )}
    </VStack>
  );
}

function Details({pk}: {pk: PackagesState}) {
  const t = useT();
  const d = pk.details;
  if (!d) return null;
  if (typeof d === 'string') return <Banner status="info" title={t('pkg.details')} description={d} />;
  return (
    <Card>
      <VStack gap={2}>
        <Heading level={3}>{`${d.name} ${d.version}`}</Heading>
        {d.summary && <Text>{d.summary}</Text>}
        <Text type="supporting">{`${t('web.requires')}: ${d.requires.join(', ') || '-'}`}</Text>
        <Text type="supporting">{`${t('web.required_by')}: ${d.required_by.join(', ') || '-'}`}</Text>
        {d.location && <Text type="code" size="sm" color="secondary">{d.location}</Text>}
        {d.home_page && <Link onClick={() => void run('open_url', d.home_page)}>{d.home_page}</Link>}
      </VStack>
    </Card>
  );
}

function Curated({pk}: {pk: PackagesState}) {
  const t = useT();
  const busy = useStore(s => s.state?.busy ?? false);
  return (
    <VStack gap={3}>
      <Heading level={2}>{t('pkg.common')}</Heading>
      <Grid columns={{minWidth: 300, repeat: 'fill'}} gap={3}>
        {pk.curated.map(cat => (
          <Card key={cat.key} padding={0}>
            <VStack gap={0}>
              <VStack padding={3}><Heading level={3}>{cat.title}</Heading></VStack>
              <List hasDividers>
                {cat.items.map(it => (
                  <ListItem
                    key={it.name}
                    label={it.name}
                    description={it.desc}
                    endContent={it.installed
                      ? <Badge variant="success" label={it.installed} />
                      : <Button label={t('pkg.install_btn')} size="sm" variant="ghost" isDisabled={busy}
                          clickAction={() => act('packages.install_curated', [it.name])} />}
                  />
                ))}
              </List>
            </VStack>
          </Card>
        ))}
      </Grid>
    </VStack>
  );
}

function CondaOptions({pk}: {pk: PackagesState}) {
  const t = useT();
  const [channels, setChannels] = useState(pk.options.channels);   // keyed: resets on save
  const save = () => channels !== pk.options.channels && void run('packages.set_option', 'channels', channels);
  return (
    <Card variant="muted">
      <HStack gap={4} vAlign="end" wrap="wrap">
        <Switch label={t('pkg.dry_run')} value={pk.options.dry_run}
          onChange={v => void run('packages.set_option', 'dry_run', v)} />
        <Switch label={t('pkg.force_pip')} value={pk.options.force_pip}
          onChange={v => void run('packages.set_option', 'force_pip', v)} />
        <TextInput label={t('pkg.channels')} value={channels} onChange={setChannels} onEnter={save}
          size="sm" width={240} />
        <Button label={t('web.save')} size="sm" variant="ghost" isDisabled={channels === pk.options.channels}
          onClick={save} />
      </HStack>
    </Card>
  );
}
