import { createContext, useContext, useState, type ReactNode } from 'react';

import { Check, Eye, EyeOff, Pencil, RotateCcw } from 'lucide-react';

export function VisibilityButton({visible, name, onClick}: {visible: boolean; name: string; onClick: () => void}) {
  const label = (visible ? 'Hide ' : 'Show ') + name;
  return <button type="button" className="layout-icon" aria-label={label} title={label} onClick={onClick}>{visible ? <EyeOff size={16}/> : <Eye size={16}/>}</button>;
}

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
    <div className="layout-tools" aria-label="Page layout controls">
      {editing && <button type="button" className="layout-icon" aria-label="Restore all hidden items" title="Restore all hidden items" disabled={!hidden.length} onClick={() => save([])}><RotateCcw size={16}/></button>}
      <button type="button" className="layout-icon" aria-label={editing ? 'Done editing' : 'Edit layout'} title={editing ? 'Done editing' : 'Edit layout'} aria-pressed={editing} onClick={() => setEditing(!editing)}>{editing ? <Check size={16}/> : <Pencil size={16}/>}</button>
    </div>{children}
  </LayoutContext.Provider>;
}

export function useLayoutItem(name: string) {
  const { editing, hidden, toggle } = useContext(LayoutContext);
  return { editing, visible: !hidden.includes(name), toggle: () => toggle(name) };
}

export function EditableBlock({name, children}: {name: string; children: ReactNode}) {
  const {editing, hidden, toggle} = useContext(LayoutContext);
  const visible = !hidden.includes(name);
  if (!editing) return visible ? <>{children}</> : null;
  return <div style={{minWidth:0}}><div className="layout-tools">{!visible && <span>{name}</span>}<VisibilityButton visible={visible} name={name} onClick={() => toggle(name)}/></div>{visible && children}</div>;
}
