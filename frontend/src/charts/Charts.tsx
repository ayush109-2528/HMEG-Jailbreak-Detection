import { useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, PieChart, Pie, Cell, Legend, LineChart, Line } from 'recharts';
import { selectedProfile } from '../api/client';
import { Empty } from '../components/UI';
const colors = ['#48d9c2', '#6687ee', '#d9ad61', '#ae8be8', '#61b8d8'];
export function Bars({ chartId, data, field = 'value', horizontal = false }: { chartId: string; data: any[]; field?: string; horizontal?: boolean }) {
  const counts = new Map<string, number>();
  const items = data.map((row, i) => {
    const name = String(row.name);
    const occurrence = (counts.get(name) ?? 0) + 1;
    counts.set(name, occurrence);
    return {...row, id: JSON.stringify([name, occurrence]), label: occurrence === 1 ? name : `${name} (${occurrence})`, barColor: colors[i % colors.length]};
  });
  const storageKey = 'hmeg-bars-v1:' + selectedProfile() + ':' + chartId;
  const [selected, updateSelected] = useState<string[] | null>(() => {
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(storageKey) ?? 'null');
      return Array.isArray(saved) && saved.every(id => typeof id === 'string') ? saved : null;
    } catch { return null; }
  });
  function setSelected(next: string[] | null) {
    updateSelected(next);
    try {
      if (next === null) localStorage.removeItem(storageKey);
      else localStorage.setItem(storageKey, JSON.stringify(next));
    } catch { /* Keep the current selection when storage is unavailable. */ }
  }
  const visible = items.filter(row => selected === null || selected.includes(row.id));
  if (!items.length) return <Empty/>;
  function toggle(id: string) {
    const ids = selected ?? items.map(item => item.id);
    setSelected(ids.includes(id) ? ids.filter(key => key !== id) : [...ids, id]);
  }
  return <><details className="bar-picker"><summary>Select bars ({visible.length} of {items.length})</summary>
    <button type="button" onClick={() => setSelected(null)}>Show all bars</button>
    <div className="bar-picker-list">{items.map(item => <div key={item.id}>
      <label><input type="checkbox" checked={selected === null || selected.includes(item.id)} onChange={() => toggle(item.id)}/> {item.label}</label>
      <button type="button" aria-label={`Show only ${item.label}`} onClick={() => setSelected([item.id])}>Only</button>
    </div>)}</div></details>
    {visible.length ? <div className="chart" style={{height: horizontal ? Math.max(260, visible.length * 35 + 40) : 280}}><ResponsiveContainer width="100%" height="100%"><BarChart data={visible} layout={horizontal ? 'vertical' : 'horizontal'} margin={{ left: 0, right: 15, top: 10, bottom: 10 }}><CartesianGrid strokeDasharray="3 6" stroke="#273342"/>{horizontal ? <><XAxis type="number"/><YAxis type="category" dataKey="name" width={150} interval={0} tickFormatter={(label: string) => label.length > 24 ? label.slice(0, 22) + "…" : label} tick={{ fontSize: 11 }}/></> : <><XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0}/><YAxis tick={{ fontSize: 11 }}/></>}<Tooltip contentStyle={{background:"var(--panel)",border:"1px solid var(--border)",color:"var(--text)"}} labelStyle={{color:"var(--text)"}} itemStyle={{color:"var(--text)"}}/><Bar dataKey={field} radius={[4, 4, 0, 0]} maxBarSize={42}>{visible.map((row, i) => <Cell fill={row.barColor} key={i}/>)}</Bar></BarChart></ResponsiveContainer></div> : <p>Select a bar above to display it.</p>}</>;
}
export function Donut({ data }: { data: any[] }) { if (!data.length) return <Empty/>; return <div className="chart"><ResponsiveContainer><PieChart><Pie data={data} dataKey="value" nameKey="name" innerRadius={64} outerRadius={88} paddingAngle={4} stroke="none">{data.map((_, i) => <Cell key={i} fill={colors[i % colors.length]}/>)}</Pie><Tooltip contentStyle={{background:"var(--panel)",border:"1px solid var(--border)",color:"var(--text)"}} labelStyle={{color:"var(--text)"}} itemStyle={{color:"var(--text)"}}/><Legend/></PieChart></ResponsiveContainer></div>; }
export function Lines({ data, field }: { data: any[]; field: string }) { return <div className="chart"><ResponsiveContainer><LineChart data={data}><CartesianGrid stroke="#273342"/><XAxis dataKey="name" tick={{ fontSize: 10 }}/><YAxis/><Tooltip contentStyle={{background:"var(--panel)",border:"1px solid var(--border)",color:"var(--text)"}} labelStyle={{color:"var(--text)"}} itemStyle={{color:"var(--text)"}}/><Line type="monotone" dataKey={field} stroke="#48d9c2" dot/></LineChart></ResponsiveContainer></div>; }
