// Every job of this session (scans, fixes, installs, tests) with its full output.
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {CodeBlock} from '@astryxdesign/core/CodeBlock';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Heading} from '@astryxdesign/core/Heading';
import {Icon} from '@astryxdesign/core/Icon';
import {List, ListItem} from '@astryxdesign/core/List';
import {HStack, StackItem, VStack} from '@astryxdesign/core/Stack';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Spinner} from '@astryxdesign/core/Spinner';
import {CommandLineIcon} from '@heroicons/react/24/outline';
import {act, copyText, run} from '../actions';
import {useT} from '../i18n';
import {notice, setStore, useStore} from '../store';
import type {JobInfo} from '../types';

const DOT = {done: 'success', failed: 'error', cancelled: 'neutral', running: 'accent'} as const;

function when(job: JobInfo, lang: string): string {
  const time = new Date(job.started * 1000).toLocaleTimeString(lang, {hour: '2-digit', minute: '2-digit', second: '2-digit'});
  if (job.ended == null) return time;
  return `${time}  -  ${Math.max(0, job.ended - job.started).toFixed(1)}s`;
}

export function Activity() {
  const t = useT();
  const jobs = useStore(s => s.jobs);
  const logs = useStore(s => s.logs);
  const lang = useStore(s => s.state?.lang ?? 'en');
  const picked = useStore(s => s.activityJob);

  if (!jobs.length) {
    return <EmptyState icon={<Icon icon={CommandLineIcon} size="lg" />} title={t('web.activity_empty')}
      description={t('log.placeholder')} />;
  }

  const newest = [...jobs].reverse();
  const job = jobs.find(j => j.id === picked) ?? newest[0];   // follow the newest until one is picked
  const text = (logs[job.id] ?? []).join('\n');

  return (
    <HStack gap={4} vAlign="start">
      <Card padding={0} width={320}>
        <List hasDividers>
          {newest.map(j => (
            <ListItem
              key={j.id}
              isSelected={j.id === job.id}
              onClick={() => setStore({activityJob: j.id})}
              startContent={j.state === 'running' ? <Spinner size="sm" />
                : <StatusDot variant={DOT[j.state]} label={t(`web.job.${j.state}`)} />}
              label={j.title}
              description={when(j, lang)}
            />
          ))}
        </List>
      </Card>
      <StackItem size="fill">
        <VStack gap={3}>
          <HStack hAlign="between" vAlign="center" gap={2}>
            <Heading level={2} maxLines={1}>{job.title}</Heading>
            <HStack gap={1}>
              {job.state === 'running' && job.kind !== 'scan' && (
                <Button label={t('web.stop')} size="sm" variant="destructive" clickAction={() => run('cancel', job.id)} />
              )}
              <Button label={t('log.copy')} size="sm" variant="ghost" isDisabled={!text}
                clickAction={async () => { await copyText(text); notice(t('remedy.copied'), 'success'); }} />
              <Button label={t('log.save')} size="sm" variant="ghost" isDisabled={!text}
                clickAction={() => act('save_log', job.id)} />
            </HStack>
          </HStack>
          <CodeBlock code={text || t('log.placeholder')} size="sm" isWrapped width="100%" maxHeight="70dvh" />
        </VStack>
      </StackItem>
    </HStack>
  );
}
