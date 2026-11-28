import { useCallback, useEffect, useState, type ChangeEvent } from 'react';
import Alert from '@mui/material/Alert';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Dialog from '@mui/material/Dialog';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import LinearProgress from '@mui/material/LinearProgress';
import MenuItem from '@mui/material/MenuItem';
import Tab from '@mui/material/Tab';
import Tabs from '@mui/material/Tabs';
import TextField from '@mui/material/TextField';
import { Check, Download, History, RefreshCw, Upload, X } from 'lucide-react';
import {
  activateVersion,
  canDeliverOperatorToken,
  enqueueRetrain,
  fetchJob,
  fetchVersions,
  getSubmissionDownloadUrl,
  uploadDatasetFile,
  type DatasetFileType,
  type DatasetVersion,
  type RetrainJob,
  type TrainMode,
  type UploadMode,
} from '../features/datasetApi';

interface FileOption {
  value: DatasetFileType;
  label: string;
  accept: string;
  hint: string;
  fastReopt: boolean;
}

const FILE_OPTIONS: FileOption[] = [
  {
    value: 'categories',
    label: 'categories.csv — Категории, маржа (m_c) и max ставки',
    accept: '.csv',
    hint: 'Колонки (;): category_id, slug, name, eligible, m_c, r_max_pct. Пересчёт ~2 сек.',
    fastReopt: true,
  },
  {
    value: 'offer_rules',
    label: 'offer_rules.json — Бюджет, λ и сетка ставок',
    accept: '.json',
    hint: 'Ключи: max_categories_per_client_month, rate_grid_pct, budget_share_of_organic_spend, lambda_client_value_weight. Пересчёт ~2 сек.',
    fastReopt: true,
  },
  {
    value: 'transactions',
    label: 'transactions.csv — Транзакции клиентов (ClickHouse)',
    accept: '.csv',
    hint: 'Колонки (;): tx_id, user_id, card_index, ts, amount_rub, cashback_rub, channel, mcc, category_id, error.',
    fastReopt: false,
  },
  {
    value: 'offers_log',
    label: 'offers_log.csv — История выданных офферов',
    accept: '.csv',
    hint: 'Колонки (;): user_id, month, category_id, rate_pct.',
    fastReopt: false,
  },
  {
    value: 'users',
    label: 'users.csv — Анкеты клиентов',
    accept: '.csv',
    hint: 'Колонки (;): user_id, gender, birth_year, age_at_window_end, home_city, region, income_rub_year, segment и др.',
    fastReopt: false,
  },
  {
    value: 'cards',
    label: 'cards.csv — Банковские карты',
    accept: '.csv',
    hint: 'Колонки (;): user_id, card_index, card_type, has_chip, credit_limit_rub, open_ym.',
    fastReopt: false,
  },
];

const moneyFmt = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 });

const STATUS_LABELS: Record<DatasetVersion['status'], string> = {
  ready: 'Готова',
  training: 'Обучается',
  uploaded: 'Загружена',
  failed: 'Ошибка',
};

interface Props {
  open: boolean;
  onClose: () => void;
  onDatasetUpdated: () => void;
}

export function DatasetManagerModal({ open, onClose, onDatasetUpdated }: Props) {
  const [tab, setTab] = useState<'upload' | 'history'>('upload');
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [activeVersionId, setActiveVersionId] = useState<string>('v1_baseline');
  const [loadingVersions, setLoadingVersions] = useState(false);

  const [fileType, setFileType] = useState<DatasetFileType>('categories');
  const [uploadMode, setUploadMode] = useState<UploadMode>('replace');
  const [baseVersionId, setBaseVersionId] = useState<string>('v1_baseline');
  const [trainMode, setTrainMode] = useState<TrainMode>('fast');
  const [comment, setComment] = useState<string>('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  // Operator token lives only in this component's state (React memory): it is never
  // persisted, so it disappears with the tab and is not replayed by a later visit.
  const [operatorToken, setOperatorToken] = useState<string>('');

  const [busy, setBusy] = useState(false);
  const [activeJob, setActiveJob] = useState<RetrainJob | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const tokenTrimmed = operatorToken.trim();
  const tokenCannotBeSent = tokenTrimmed.length > 0 && !canDeliverOperatorToken();
  const tokenHelperText = tokenCannotBeSent
    ? 'API открыт по другому адресу (VITE_API_URL), поэтому токен не отправляется. Изменяющие запросы будут отклонены.'
    : tokenTrimmed
      ? 'Токен хранится только в памяти вкладки и уходит лишь с POST-запросами на этот же домен.'
      : 'Нужен, если на бэкенде задан RETRAIN_OPERATOR_TOKEN. Пустое поле — сервер без проверки токена.';

  const currentOpt = FILE_OPTIONS.find((item) => item.value === fileType) ?? FILE_OPTIONS[0];

  const loadVersions = useCallback(async () => {
    setLoadingVersions(true);
    try {
      const data = await fetchVersions();
      setVersions(data.versions);
      setActiveVersionId(data.active_version_id);
      setBaseVersionId((prev) =>
        data.versions.some((v) => v.version_id === prev) ? prev : data.active_version_id
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Не удалось загрузить историю версий.');
    } finally {
      setLoadingVersions(false);
    }
  }, []);

  useEffect(() => {
    if (open) {
      setErrorMsg(null);
      setSuccessMsg(null);
      void loadVersions();
    } else if (!busy) {
      setActiveJob(null);
    }
  }, [open, busy, loadVersions]);

  const pollingJobId =
    activeJob && activeJob.status !== 'done' && activeJob.status !== 'failed' ? activeJob.job_id : null;

  // Poll running/queued job sequentially until completion (no overlapping requests)
  useEffect(() => {
    if (!pollingJobId) return;
    let cancelled = false;
    let timerId: number | undefined;

    async function tick() {
      if (cancelled || !pollingJobId) return;
      try {
        const next = await fetchJob(pollingJobId);
        if (cancelled) return;
        setActiveJob(next);
        if (next.status === 'done') {
          setBusy(false);
          setSuccessMsg(
            `Версия ${next.version_id} готова! Score: ${moneyFmt.format(next.metrics.expected_score_rub ?? 0)} ₽`
          );
          await loadVersions();
          if (!cancelled) onDatasetUpdated();
          return;
        }
        if (next.status === 'failed') {
          setBusy(false);
          setErrorMsg(next.error || 'Ошибка переобучения модели.');
          await loadVersions();
          return;
        }
      } catch (err) {
        if (cancelled) return;
        setBusy(false);
        setErrorMsg(err instanceof Error ? err.message : 'Потеряна связь при проверке статуса задачи.');
        return;
      }
      if (!cancelled) {
        timerId = window.setTimeout(tick, 1200);
      }
    }

    timerId = window.setTimeout(tick, 1200);
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [pollingJobId, loadVersions, onDatasetUpdated]);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    event.target.value = '';
    setSelectedFile(file);
    setErrorMsg(null);
    setSuccessMsg(null);
  }

  async function handleUploadAndRetrain() {
    if (!selectedFile) {
      setErrorMsg('Сначала выберите файл для загрузки.');
      return;
    }
    if (tokenCannotBeSent) {
      setErrorMsg(
        'API находится на другом домене, поэтому токен оператора не будет отправлен. Переключите VITE_API_URL на адрес дашборда.'
      );
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    setActiveJob(null);

    try {
      const effectiveMode: UploadMode = fileType === 'offer_rules' ? 'replace' : uploadMode;
      const uploaded = await uploadDatasetFile({
        file: selectedFile,
        fileType,
        mode: effectiveMode,
        baseVersionId,
        comment: comment.trim(),
        operatorToken,
      });
      const job = await enqueueRetrain(uploaded.version.version_id, trainMode, operatorToken);
      setActiveJob(job);
      setSelectedFile(null);
      setComment('');
      await loadVersions();
    } catch (err) {
      setBusy(false);
      setErrorMsg(err instanceof Error ? err.message : 'Ошибка при загрузке файла.');
    }
  }

  async function handleActivate(versionId: string) {
    if (tokenCannotBeSent) {
      setErrorMsg(
        'API находится на другом домене, поэтому токен оператора не будет отправлен. Переключите VITE_API_URL на адрес дашборда.'
      );
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    try {
      await activateVersion(versionId, operatorToken);
      setActiveVersionId(versionId);
      setSuccessMsg(`Активная версия переключена на ${versionId}.`);
      onDatasetUpdated();
      await loadVersions();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Не удалось переключить версию.');
    } finally {
      setBusy(false);
    }
  }

  const readyVersions = versions.filter((v) => v.status === 'ready');

  return (
    <Dialog
      open={open}
      onClose={busy ? undefined : onClose}
      maxWidth="md"
      fullWidth
      PaperProps={{ className: 'dataset-dialog-paper' }}
    >
      <DialogTitle className="dataset-dialog-title">
        <span>Управление датасетом и версиями модели</span>
        <IconButton aria-label="Закрыть окно" onClick={onClose} disabled={busy} size="small">
          <X size={18} />
        </IconButton>
      </DialogTitle>

      <DialogContent dividers className="dataset-dialog-content">
        <Tabs
          value={tab}
          onChange={(_, next: 'upload' | 'history') => setTab(next)}
          className="dataset-tabs"
        >
          <Tab value="upload" icon={<Upload size={16} />} iconPosition="start" label="Обновить файл и переобучить" />
          <Tab
            value="history"
            icon={<History size={16} />}
            iconPosition="start"
            label={`История версий (${versions.length})`}
          />
        </Tabs>

        <div className="dataset-operator-token">
          <TextField
            fullWidth
            type="password"
            label="Пароль оператора"
            placeholder="Токен доступа к изменяющим операциям"
            name="operator-token"
            value={operatorToken}
            disabled={busy}
            error={tokenCannotBeSent}
            onChange={(e) => {
              setOperatorToken(e.target.value);
              setErrorMsg(null);
            }}
            helperText={tokenHelperText}
            slotProps={{ htmlInput: { autoComplete: 'off', spellCheck: false } }}
          />
        </div>

        {errorMsg && <Alert severity="error" onClose={() => setErrorMsg(null)}>{errorMsg}</Alert>}
        {successMsg && <Alert severity="success" onClose={() => setSuccessMsg(null)}>{successMsg}</Alert>}

        {activeJob && (
          <div className="job-progress-box">
            <div className="job-progress-head">
              <strong>{activeJob.step}</strong>
              <span>{activeJob.progress_pct}%</span>
            </div>
            <LinearProgress
              variant="determinate"
              value={activeJob.progress_pct}
              color={activeJob.status === 'failed' ? 'error' : 'primary'}
            />
          </div>
        )}

        {tab === 'upload' && (
          <div className="dataset-form">
            <TextField
              select
              fullWidth
              label="Какой файл обновляем"
              value={fileType}
              disabled={busy}
              onChange={(e) => {
                const nextType = e.target.value as DatasetFileType;
                setFileType(nextType);
                setSelectedFile(null);
                if (nextType === 'offer_rules') setUploadMode('replace');
              }}
              helperText={currentOpt.hint}
            >
              {FILE_OPTIONS.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>
                  {opt.label}
                </MenuItem>
              ))}
            </TextField>

            <div className="dataset-form-row">
              <TextField
                select
                fullWidth
                label="Режим обновления"
                value={fileType === 'offer_rules' ? 'replace' : uploadMode}
                disabled={busy || fileType === 'offer_rules'}
                onChange={(e) => setUploadMode(e.target.value as UploadMode)}
              >
                <MenuItem value="replace">Заменить файл полностью (replace)</MenuItem>
                <MenuItem value="append">Добавить новые строки к базовым (append)</MenuItem>
              </TextField>

              <TextField
                select
                fullWidth
                label="Базовая версия"
                value={readyVersions.some((v) => v.version_id === baseVersionId) ? baseVersionId : ''}
                disabled={busy || readyVersions.length === 0}
                onChange={(e) => setBaseVersionId(e.target.value)}
              >
                {readyVersions.map((v) => (
                  <MenuItem key={v.version_id} value={v.version_id}>
                    {v.version_id}{v.version_id === activeVersionId ? ' (активная)' : ''}
                  </MenuItem>
                ))}
              </TextField>
            </div>

            <div className="dataset-form-row">
              <TextField
                select
                fullWidth
                label="Режим расчёта ML"
                value={trainMode}
                disabled={busy || currentOpt.fastReopt}
                onChange={(e) => setTrainMode(e.target.value as TrainMode)}
                helperText={
                  currentOpt.fastReopt
                    ? 'Для категорий и правил выполняется мгновенный MILP-пересчёт (~2 сек).'
                    : 'Fast: GLM + LightGBM (~30 сек). Full: 4-семейный 3-fold стекинг.'
                }
              >
                <MenuItem value="fast">Быстрый (GLM + LightGBM)</MenuItem>
                <MenuItem value="full">Полный ансамбль (GLM + LGBM + XGB + CatBoost)</MenuItem>
              </TextField>

              <TextField
                fullWidth
                label="Комментарий к версии"
                placeholder="Например: +10% маржа в супермаркетах"
                value={comment}
                disabled={busy}
                onChange={(e) => setComment(e.target.value)}
              />
            </div>

            <div className="dataset-file-picker">
              <Button variant="outlined" component="label" disabled={busy} startIcon={<Upload size={16} />}>
                Выбрать файл ({currentOpt.accept})
                <input type="file" hidden accept={currentOpt.accept} onChange={handleFileChange} />
              </Button>
              <span className="dataset-file-name">
                {selectedFile ? `${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} КБ)` : 'Файл не выбран'}
              </span>
            </div>

            <div className="dataset-form-actions">
              <Button
                variant="contained"
                onClick={handleUploadAndRetrain}
                disabled={busy || !selectedFile}
                startIcon={<RefreshCw size={16} />}
              >
                {busy ? 'Выполняется…' : 'Загрузить и переобучить'}
              </Button>
            </div>
          </div>
        )}

        {tab === 'history' && (
          <div className="versions-list">
            {loadingVersions && <LinearProgress />}
            {versions.map((v) => {
              const isActive = v.version_id === activeVersionId;
              const score = v.metrics?.expected_score_rub;
              const pnl = v.metrics?.direct_pnl_rub;
              const budPct = v.metrics?.budget_util_pct;
              return (
                <div key={v.version_id} className={`version-card${isActive ? ' active' : ''}`}>
                  <div className="version-card-top">
                    <div className="version-title-group">
                      <strong>{v.version_id}</strong>
                      {isActive && <Chip size="small" color="primary" label="Активная" />}
                      <Chip
                        size="small"
                        variant="outlined"
                        color={v.status === 'ready' ? 'success' : v.status === 'failed' ? 'error' : 'default'}
                        label={STATUS_LABELS[v.status] ?? v.status}
                      />
                    </div>
                    <span className="muted">{new Date(v.created_at).toLocaleString('ru-RU')}</span>
                  </div>

                  <p className="version-comment">{v.comment || 'Без комментария'}</p>

                  {score !== undefined && (
                    <div className="version-metrics">
                      <span>Score: <strong>{moneyFmt.format(score)} ₽</strong></span>
                      {pnl !== undefined && <span>P&L: <strong>{moneyFmt.format(pnl)} ₽</strong></span>}
                      {budPct !== undefined && <span>Бюджет: <strong>{budPct}%</strong></span>}
                      {v.metrics.n_client_offers !== undefined && (
                        <span>Офферов: <strong>{v.metrics.n_client_offers}</strong></span>
                      )}
                    </div>
                  )}

                  <div className="version-actions">
                    {v.status === 'ready' && !isActive && (
                      <Button
                        size="small"
                        variant="contained"
                        disabled={busy}
                        startIcon={<Check size={14} />}
                        onClick={() => handleActivate(v.version_id)}
                      >
                        Активировать
                      </Button>
                    )}
                    {v.status === 'ready' && (
                      <Button
                        size="small"
                        variant="outlined"
                        component="a"
                        href={getSubmissionDownloadUrl(v.version_id)}
                        startIcon={<Download size={14} />}
                      >
                        submission.csv
                      </Button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
