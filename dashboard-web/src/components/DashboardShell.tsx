import type { ReactNode } from 'react';
import IconButton from '@mui/material/IconButton';
import ToggleButton from '@mui/material/ToggleButton';
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup';
import Tooltip from '@mui/material/Tooltip';
import { Bell, Database, Moon, Sun } from 'lucide-react';
import bankLogo from '../assets/t-bank-logo.svg';
import bankLogoDark from '../assets/t-bank-logo-dark.svg';
import { pageHref, pageIds, pages, type Page } from '../features/navigation';
import type { ThemeMode } from '../state/workspace';

function Sidebar({ page, onOpenDataset }: { page: Page; onOpenDataset: () => void }) {
  return (
    <aside className="dashboard-rail">
      <nav className="dashboard-nav" aria-label="Разделы дашборда">
        {pageIds.filter((id) => id !== 'validation').map((id) => {
          const { icon: Icon, label } = pages[id];
          return (
            <Tooltip key={id} title={label} placement="right" disableInteractive>
              <IconButton component="a" href={pageHref(id)} className="rail-item" aria-label={label}
                data-ui={`${page}-nav-${id}`} aria-current={page === id ? 'page' : undefined}>
                <Icon size={21} />
              </IconButton>
            </Tooltip>
          );
        })}
      </nav>
      <div className="rail-bottom">
        <Tooltip title="Изменить датасет и переобучить модель" placement="right" disableInteractive>
          <IconButton
            className="rail-item rail-dataset-btn"
            aria-label="Изменить датасет"
            data-ui={`${page}-open-dataset`}
            onClick={onOpenDataset}
          >
            <Database size={21} />
          </IconButton>
        </Tooltip>
      </div>
    </aside>
  );
}

interface ShellProps {
  page: Page;
  mode: ThemeMode;
  onThemeChange: (mode: ThemeMode) => void;
  onOpenDataset: () => void;
  toolbar?: ReactNode;
  children: ReactNode;
}

export function DashboardShell({ page, mode, onThemeChange, onOpenDataset, toolbar, children }: ShellProps) {
  return (
    <div className="dashboard-shell" data-screen={page}>
      <a className="skip-link" href="#dashboard-main" onClick={(event) => {
        event.preventDefault();
        document.getElementById('dashboard-main')?.focus();
      }}>К содержимому</a>
      <header className="dashboard-header flex items-center justify-between">
        <a href={pageHref('overview')} className="brand-logo" aria-label="Персональный кешбэк — на обзор">
          <img src={mode === 'dark' ? bankLogoDark : bankLogo} alt="" width="95" height="34" />
        </a>
        <div className="header-tools flex items-center">
          <ToggleButtonGroup className="theme-toggle" exclusive value={mode} aria-label="Цветовая тема"
            data-ui={`${page}-theme`} onChange={(_, next: ThemeMode | null) => next && onThemeChange(next)}>
            <ToggleButton value="dark" aria-label="Тёмная тема"><Moon size={18} /></ToggleButton>
            <ToggleButton value="light" aria-label="Светлая тема"><Sun size={19} /></ToggleButton>
          </ToggleButtonGroup>
          <span className="header-decoration" aria-hidden="true"><Bell size={20} /></span>
          <span className="header-decoration avatar" aria-hidden="true">АК</span>
        </div>
      </header>
      <Sidebar page={page} onOpenDataset={onOpenDataset} />
      <main className="dashboard-main" id="dashboard-main" tabIndex={-1}>
        <div className="workspace-heading">
          <h1 className="min-w-0">{pages[page].title}</h1>
          {toolbar}
        </div>
        <div className="workspace-content" data-ui={`${page}-content`}>{children}</div>
      </main>
    </div>
  );
}
