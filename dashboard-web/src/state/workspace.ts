import { configureStore, createSlice, type PayloadAction } from '@reduxjs/toolkit';
import { useDispatch, useSelector } from 'react-redux';
import type { Selection } from '../features/portfolio';

export type ThemeMode = 'dark' | 'light';
export type FilterKey = 'segments' | 'categories';
export const themeStorageKey = 'cashback-theme';

function initialTheme(): ThemeMode {
  try { return localStorage.getItem(themeStorageKey) === 'light' ? 'light' : 'dark'; }
  catch { return 'dark'; }
}

interface WorkspaceState {
  mode: ThemeMode;
  segments: Selection;
  categories: Selection;
}

const initialState: WorkspaceState = { mode: initialTheme(), segments: null, categories: null };
const workspace = createSlice({
  name: 'workspace',
  initialState,
  reducers: {
    setTheme(state, { payload }: PayloadAction<ThemeMode>) { state.mode = payload; },
    setFilter(state, { payload }: PayloadAction<{ key: FilterKey; selection: Selection }>) {
      state[payload.key] = payload.selection;
    },
  },
});

export const { setTheme, setFilter } = workspace.actions;
export const store = configureStore({ reducer: workspace.reducer });
export const useWorkspace = useSelector.withTypes<ReturnType<typeof store.getState>>();
export const useWorkspaceDispatch = useDispatch.withTypes<typeof store.dispatch>();
