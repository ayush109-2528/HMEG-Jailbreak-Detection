import { createContext, useContext, useState, type ReactNode } from 'react';

const LayoutContext = createContext({ editing: false, hidden: [] as string[], toggle: (_name: string) => {} });

export function LayoutEditor({ page, children }: { page: string; children: ReactNode }) {
  const storageKey = `hmeG-layout-v1:${page}`;
  const [editing, setEditing] = useState(false);
  const [hidden, setHidden] = useState<string[]>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || '[]');
      return Array.isArray(saved) ? saved.filter(item => typeof item === 'string') : [];
    } catch { return []; }
  });
  function save(next: string[]) {
    setHidden(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* Session state still works. */ }
  }
  function toggle(name: string) {
    save(hidden.includes(name) ? hidden.filter(item => item !== name) : [...hidden, name]);
  }
  return <LayoutContext.Provider value={{editing, hidden, toggle}}>
    <div className="button-row" aria-label="Page layout controls">
      <button aria-pressed={editing} onClick={() => setEditing(!editing)}>{editing ? 'Done editing' : 'Edit layout'}</button>
      {editing && <><span>Choose Hide or Show on a panel.</span><button disabled={!hidden.length} onClick={() => save([])}>Show all panels</button></>}
    </div>{children}
  </LayoutContext.Provider>;
}

export function EditableBlock({name, children}: {name: string; children: ReactNode}) {
  const {editing, hidden, toggle} = useContext(LayoutContext);
  const visible = !hidden.includes(name);
  if (!editing) return visible ? <>{children}</> : null;
  return <div style={{minWidth:0}}><button aria-label={`${visible ? 'Hide' : 'Show'} ${name}`} onClick={() => toggle(name)}>{visible ? 'Hide' : 'Show'} · {name}</button>{visible && children}</div>;
}
