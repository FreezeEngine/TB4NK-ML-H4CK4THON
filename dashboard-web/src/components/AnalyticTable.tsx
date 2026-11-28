import type { Key, ReactNode } from 'react';

export interface Column<Row> {
  label: string;
  render: (row: Row) => ReactNode;
  numeric?: boolean;
}

export function AnalyticTable<Row>({ label, rows, columns, rowKey }: {
  label: string;
  rows: Row[];
  columns: Column<Row>[];
  rowKey: (row: Row) => Key;
}) {
  return <>
    <div className="table-wrap has-mobile-records" tabIndex={0} role="region" aria-label={`Прокрутка: ${label}`}>
      <table className="data-table" aria-label={label}>
        <thead><tr>{columns.map((column) => <th key={column.label} className={column.numeric ? 'num' : undefined} scope="col">{column.label}</th>)}</tr></thead>
        <tbody>{rows.map((row) => <tr key={rowKey(row)}>{columns.map((column) =>
          <td key={column.label} className={column.numeric ? 'num' : undefined}>{column.render(row)}</td>,
        )}</tr>)}</tbody>
      </table>
    </div>
    <ul className="mobile-records" aria-label={label}>{rows.map((row) => <li key={rowKey(row)}>
      <dl>{columns.map((column) => <div key={column.label}><dt>{column.label}</dt><dd>{column.render(row)}</dd></div>)}</dl>
    </li>)}</ul>
  </>;
}
