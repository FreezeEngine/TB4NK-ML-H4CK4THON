import { useId, useMemo, useState } from 'react';
import Button from '@mui/material/Button';
import IconButton from '@mui/material/IconButton';
import Popover from '@mui/material/Popover';
import Tooltip from '@mui/material/Tooltip';
import { Checkbox, Input } from 'antd';
import { CalendarDays, ChevronDown, Search, X } from 'lucide-react';
import type { DashboardData } from '../types/dashboard';
import type { Page } from '../features/navigation';
import { createSubmission, type Selection } from '../features/portfolio';
import { downloadCsv } from '../features/download';
import { setFilter, useWorkspace, useWorkspaceDispatch } from '../state/workspace';

type Option = { id: number; label: string };
interface FilterProps {
  marker: string;
  title: string;
  allLabel: string;
  options: Option[];
  selection: Selection;
  onChange: (selection: Selection) => void;
  presets?: { label: string; ids: number[] }[];
}

function FilterPicker({ marker, title, allLabel, options, selection, onChange, presets = [] }: FilterProps) {
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  const [query, setQuery] = useState('');
  const id = useId();
  const selected = selection ?? options.map((option) => option.id);
  const matches = options.filter((option) => option.label.toLocaleLowerCase('ru').includes(query.trim().toLocaleLowerCase('ru')));
  const label = selected.length === options.length ? allLabel : `${title}: ${selected.length}`;
  function close() { setAnchor(null); setQuery(''); }
  function update(next: number[]) { onChange(next.length === options.length ? null : next); }
  return (
    <>
      <Button className="filter-trigger" endIcon={<ChevronDown size={16} />} aria-haspopup="dialog"
        aria-expanded={!!anchor} aria-controls={anchor ? id : undefined} data-ui={marker}
        onClick={(event) => setAnchor(event.currentTarget)}>{label}</Button>
      <Popover open={!!anchor} anchorEl={anchor} onClose={close} anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
        marginThreshold={12} slotProps={{ paper: { className: 'filter-popover', id, role: 'dialog', 'aria-label': title } }}>
        <div className="flex items-center justify-between gap-2">
          <h2>{title}</h2>
          <IconButton aria-label={`Закрыть фильтр «${title}»`} onClick={close}><X size={18} /></IconButton>
        </div>
        <Input aria-label={`Поиск: ${title.toLowerCase()}`} placeholder="Поиск" prefix={<Search size={15} />}
          value={query} onChange={(event) => setQuery(event.target.value)} />
        <div className="filter-presets flex flex-wrap gap-2">
          <Button onClick={() => onChange(null)}>Все</Button>
          <Button onClick={() => onChange([])}>Снять выбор</Button>
          {presets.map((preset) => <Button key={preset.label} onClick={() => update(preset.ids)}>{preset.label}</Button>)}
        </div>
        <div className="filter-options" role="group" aria-label={`Выбор: ${title.toLowerCase()}`}>
          {matches.map(({ id: optionId, label: text }) => (
            <Checkbox key={optionId} checked={selected.includes(optionId)} onChange={({ target }) => {
              update(target.checked ? [...selected, optionId] : selected.filter((value) => value !== optionId));
            }}>{text}</Checkbox>
          ))}
          {!matches.length && <p className="muted">Ничего не найдено</p>}
        </div>
        <Button variant="contained" fullWidth onClick={close}>Готово</Button>
      </Popover>
    </>
  );
}

export function DashboardToolbar({ data, page }: { data: DashboardData; page: Page }) {
  const selectedSegments = useWorkspace((state) => state.segments);
  const selectedCategories = useWorkspace((state) => state.categories);
  const dispatch = useWorkspaceDispatch();
  const [downloadMessage, setDownloadMessage] = useState('');
  const segmentOptions = useMemo(() => data.segments.map((item) => ({ id: item.segment_id, label: item.segment_name })), [data.segments]);
  const categoryOptions = useMemo(() => data.categories.map((item) => ({ id: item.category_id, label: item.name })), [data.categories]);
  function exportPolicy() {
    try {
      const { csv, count } = createSubmission(data.offers, data.users_compact);
      if (!count) { setDownloadMessage('В политике нет назначений для выгрузки.'); return; }
      downloadCsv(csv, 'submission.csv');
      setDownloadMessage(`Файл передан браузеру: ${count.toLocaleString('ru-RU')} назначений.`);
    } catch {
      setDownloadMessage('Не удалось скачать CSV. Попробуйте ещё раз.');
    }
  }
  return (
    <div className="dashboard-toolbar" aria-label="Фильтры и период">
      <FilterPicker marker={`${page}-segment-filter`} title="Сегменты" allLabel="Все сегменты" options={segmentOptions}
        selection={selectedSegments} onChange={(selection) => dispatch(setFilter({ key: 'segments', selection }))}
        presets={[
          { label: 'С кешбэком', ids: data.segments.filter((item) => item.n_offers_assigned > 0).map((item) => item.segment_id) },
          { label: 'Без кешбэка', ids: data.segments.filter((item) => item.n_offers_assigned === 0).map((item) => item.segment_id) },
        ]} />
      <FilterPicker marker={`${page}-category-filter`} title="Категории" allLabel="Все категории" options={categoryOptions}
        selection={selectedCategories} onChange={(selection) => dispatch(setFilter({ key: 'categories', selection }))} />
      <span className="quarter-chip" title="Условия фиксированы на весь квартал"><CalendarDays size={17} /><span>Окт — дек 2025</span></span>
      <Tooltip title="Скачать полный CSV для сдачи · фильтры не влияют" placement="bottom-end">
        <IconButton className="export-button" data-ui={`${page}-export`} aria-label="Скачать полный CSV" onClick={exportPolicy}>
          <svg className="export-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M10.5 3h3v8.3l2.9-2.9 2.1 2.1-6.5 6.5-6.5-6.5 2.1-2.1 2.9 2.9V3ZM3 16h3v3h12v-3h3v6H3v-6Z" />
          </svg>
        </IconButton>
      </Tooltip>
      <span className="download-message" role="status">{downloadMessage}</span>
    </div>
  );
}
