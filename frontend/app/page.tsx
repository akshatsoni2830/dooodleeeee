"use client";
import { ChangeEvent, Fragment, useEffect, useMemo, useRef, useState } from "react";

const API = (process.env.NEXT_PUBLIC_API_URL?.trim() || "http://localhost:5000").replace(/\/+$/, "");
type Block = { id: number; content: string; added?: boolean }; // added: typed here and not confirmed by the API yet
type Note = { id: number; title: string; scan_date: string; subject: string; topic: string; image_path: string; canvas_x: number; canvas_y: number; blocks: Block[]; source?: Source | null; reader?: string };
type Source = { page_number: number; page_count: number; failed_pages: { page_number: number; error: string }[]; blank_pages: number[] };
type DateFilter = "all" | "today" | "week" | "month";
type Draft = { value: string; saving?: boolean; error?: string };

const STICKY_LIGHT = ["oklch(93% 0.05 95)", "oklch(91% 0.045 20)", "oklch(92% 0.045 155)", "oklch(91% 0.035 240)", "oklch(92% 0.05 55)", "oklch(91% 0.04 300)"];
const STICKY_DARK = ["oklch(32% 0.045 95)", "oklch(30% 0.05 20)", "oklch(31% 0.05 155)", "oklch(30% 0.045 240)", "oklch(31% 0.055 55)", "oklch(30% 0.045 300)"];

function hashStr(s: string) { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return Math.abs(h); }
function truncate(s: string, n: number) { return s.length > n ? s.slice(0, n - 1).trim() + "…" : s; }
function pageList(numbers: number[]) { return `${numbers.length > 1 ? "Pages" : "Page"} ${numbers.join(", ")}`; }
function pageNotice({ failed_pages: failed, blank_pages: blank }: Pick<Source, "failed_pages" | "blank_pages">) {
  const parts = [];
  if (failed.length) parts.push(`${pageList(failed.map(page => page.page_number))} not imported: ${[...new Set(failed.map(page => page.error))].join(" ")}`);
  if (blank.length) parts.push(`${pageList(blank)} imported but ${blank.length > 1 ? "look" : "looks"} blank: empty, or damaged in the file.`);
  return parts.length ? `${parts.join(" ")} The original file is kept.` : "";
}
// A failed page has no note, so it is listed once: on the page before the gap, or the first page if the file starts with one.
function gapBeside({ page_number, failed_pages }: Source) {
  const failed = new Set(failed_pages.map(page => page.page_number)), before = [], after = [];
  for (let page = page_number - 1; failed.has(page); page--) before.unshift(page);
  for (let page = page_number + 1; failed.has(page); page++) after.push(page);
  return before.length === page_number - 1 ? [...before, ...after] : after;
}
// Flags are kept in this browser only, per API address. The scan's file name is unique, so a flag cannot move to another note.
const FLAGS = `doooodle:review-flags:${API}`;
function flagKey(note: Note, block: Block) { return `${note.image_path}/${block.id}`; }
function storedFlags() { try { return new Set<string>(JSON.parse(localStorage.getItem(FLAGS) ?? "[]")); } catch { return new Set<string>(); } }
// Facts and the user's own flags only. Nothing here guesses whether the text is right.
function reviewReasons(note: Note, flags: Set<string>) {
  const reasons = [], { source } = note;
  const flagged = note.blocks.filter(block => flags.has(flagKey(note, block))).length, gap = source ? gapBeside(source) : [];
  const unread = note.blocks.filter(block => !block.added && !block.content.trim()).length;
  if (unread) reasons.push(`${unread} ${unread > 1 ? "lines" : "line"} could not be read`);
  if (flagged) reasons.push(`${flagged} ${flagged > 1 ? "lines" : "line"} flagged by you`);
  if (gap.length) reasons.push(`${pageList(gap)} not imported`);
  if (source?.blank_pages.includes(source.page_number)) reasons.push("Possibly blank page");
  else if (note.blocks.every(block => block.added)) reasons.push("No text found");
  return reasons;
}
function stickyColor(subject: string, dark: boolean) { const palette = dark ? STICKY_DARK : STICKY_LIGHT; return palette[hashStr(subject || "?") % palette.length]; }
function rotation(id: number) { return (hashStr(String(id)) % 7) - 3; }
function dateLabel(dateStr: string) { const d = new Date(dateStr + "T00:00:00"); return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }); }
function groupLabel(dateStr: string) {
  const d = new Date(dateStr + "T00:00:00"); const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const diff = Math.round((today.getTime() - d.getTime()) / 86400000);
  if (diff === 0) return "Today";
  if (diff === 1) return "Yesterday";
  return d.toLocaleDateString(undefined, { month: "long", day: "numeric", year: "numeric" });
}

export default function Home() {
  const [notes, setNotes] = useState<Note[]>([]);
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [mode, setMode] = useState<"grid" | "review" | "canvas">("grid");
  const [search, setSearch] = useState("");
  const [subjectFilter, setSubjectFilter] = useState("");
  const [topicFilter, setTopicFilter] = useState("");
  const [dateFilter, setDateFilter] = useState<DateFilter>("all");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [panelOpen, setPanelOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [reader, setReader] = useState<"text" | "code">("text");
  const [message, setMessage] = useState("");
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const saves = useRef<Record<string, Promise<void>>>({});
  const latest = useRef({ notes, drafts });
  latest.current = { notes, drafts };
  const created = useRef(new Set<number>()); // added lines the API has confirmed, known before the page re-renders
  const isNew = (block: Block) => !!block.added && !created.current.has(block.id);
  const [flags, setFlags] = useState(new Set<string>());
  const [flagsStored, setFlagsStored] = useState(true);
  const [view, setViewTransform] = useState({ x: 0, y: 0, scale: 1 });
  const drag = useRef<{ note: Note; x: number; y: number } | null>(null);
  const pan = useRef<{ x: number; y: number } | null>(null);
  const canvas = useRef<HTMLElement | null>(null);

  const load = () => fetch(`${API}/notes`).then(r => r.json()).then(setNotes).catch(() => setMessage("Start the local API to load notes."));
  useEffect(() => { void load(); }, []);
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => {
    const sync = () => setFlags(storedFlags()); // "storage" fires when another tab changes the flags
    sync(); window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, []);
  useEffect(() => {
    const node = canvas.current;
    if (!node) return;
    const zoom = (e: WheelEvent) => { e.preventDefault(); setViewTransform(current => ({ ...current, scale: Math.min(2, Math.max(.4, current.scale + (e.deltaY < 0 ? .1 : -.1))) })); };
    node.addEventListener("wheel", zoom, { passive: false });
    return () => node.removeEventListener("wheel", zoom);
  }, [mode]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && selectedId !== null) closeNote(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedId]);
  const failed = Object.entries(drafts).filter(([, draft]) => draft.error);
  const unsaved = Object.keys(drafts).length > 0;
  useEffect(() => {
    if (!unsaved) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [unsaved]);

  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.target, scan = input.files?.[0];
    if (!scan) return;
    setBusy(true); setMessage("Reading handwriting...");
    const body = new FormData(); body.append("scan", scan);
    if (reader === "code") body.append("mode", "code"); // left out for handwriting, so that request stays as it was
    try {
      const response = await fetch(`${API}/notes`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) { setMessage(data.error); return; }
      const created: Note[] = data, source = created[0]?.source, missed = source?.failed_pages.length ?? 0;
      setNotes(current => [...created, ...current]);
      const summary = missed ? `Converted ${created.length} of ${created.length + missed} pages.` : created.length > 1 ? `Converted ${created.length} pages to editable blocks.` : "Converted to editable blocks.";
      const unread = created.flatMap(note => note.blocks).filter(block => !block.content.trim()).length;
      const caution = reader === "text" ? "" : created[0]?.reader !== "code" ? "This API has no Code reading, so the page was read as normal handwriting."
        : "Read with experimental Code OCR: check every line against the scan.";
      const left = unread ? `${unread} ${unread > 1 ? "lines" : "line"} could not be read and ${unread > 1 ? "were" : "was"} left empty.` : "";
      setMessage([summary, caution, left, source ? pageNotice(source) : ""].filter(Boolean).join(" "));
      setReader("text"); // Code is chosen for one import at a time
    } catch { setMessage("The upload did not finish. Check that the local API is running, then try again."); }
    finally { setBusy(false); input.value = ""; } // cleared so the same file can be picked again
  }
  async function saveNote(note: Note, changes: Partial<Note>) { const response = await fetch(`${API}/notes/${note.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) }); if (response.ok) setNotes(current => current.map(item => item.id === note.id ? { ...item, ...changes } : item)); }

  // Typed text lives in drafts, keyed like "notes/1/title" or "blocks/5/content", until the API confirms it.
  function save(key: string, value: string) {
    const [kind, id, name] = key.split("/");
    const owner = kind === "blocks" ? latest.current.notes.find(note => note.blocks.some(block => block.id === Number(id) && isNew(block))) : undefined;
    if (owner && !value.trim()) return; // an added line that is still empty
    setDrafts(current => ({ ...current, [key]: { value, saving: true } }));
    // One request at a time per field, so a slow older save cannot land after a newer one.
    // ponytail: a save that hits the 15s timeout could still reach the API late; a version check there would close that gap.
    // Lines being added to a note also wait for each other, so each one is placed next to a line the API already has.
    const queue = owner ? `new/${owner.id}` : key;
    saves.current[queue] = (saves.current[queue] ?? Promise.resolve()).then(async () => {
      const lines = latest.current.notes.find(note => note.id === owner?.id)?.blocks ?? [];
      const index = lines.findIndex(block => block.id === Number(id) && isNew(block)), adding = index >= 0;
      const path = adding ? `notes/${owner?.id}/blocks/${id}` : `${kind}/${id}`;
      const change = adding ? { content: value, before: lines.slice(index).find(block => !isNew(block))?.id ?? null } : { [name]: value };
      let error = "";
      try {
        const response = await fetch(`${API}/${path}`, { method: adding ? "PUT" : "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(change), signal: AbortSignal.timeout(15000) });
        if (!response.ok) error = (await response.json().catch(() => null))?.error ?? `The local API returned an error (${response.status}).`;
      } catch { error = "The local API did not respond."; }
      if (!error && adding) created.current.add(Number(id));
      if (!error) setNotes(current => current.map(note => kind === "blocks"
        ? { ...note, blocks: note.blocks.map(block => block.id === Number(id) ? { id: block.id, content: value } : block) }
        : note.id === Number(id) ? { ...note, [name]: value } : note));
      setDrafts(current => {
        if (current[key]?.value !== value) return current; // newer text was typed meanwhile; keep it for its own save
        const { [key]: done, ...rest } = current;
        return error ? { ...rest, [key]: { value, error } } : rest;
      });
    });
  }
  function field(key: string, saved: string) {
    const draft = drafts[key];
    return {
      value: draft?.value ?? saved,
      "aria-invalid": draft?.error ? true : undefined,
      onChange: (e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => { const { value } = e.target; setDrafts(current => ({ ...current, [key]: { value } })); },
      onBlur: () => { if (draft && !draft.saving) save(key, draft.value); }, // no draft means nothing was typed, so nothing is sent
    };
  }

  function addLine(note: Note, index: number) {
    // The id is chosen here, so a retry cannot add the line twice. It is random and large enough not to meet an existing one.
    const line = { id: 2 ** 40 + Math.floor(Math.random() * 2 ** 48), content: "", added: true };
    setNotes(current => current.map(item => item.id === note.id ? { ...item, blocks: [...item.blocks.slice(0, index), line, ...item.blocks.slice(index)] } : item));
  }
  function dropNewLines(drop: (block: Block, typed: string) => boolean) {
    const { notes, drafts } = latest.current;
    const gone = new Set(notes.flatMap(note => note.blocks).filter(block => isNew(block) && drop(block, drafts[`blocks/${block.id}/content`]?.value ?? "")).map(block => block.id));
    if (!gone.size) return;
    setNotes(current => current.map(note => ({ ...note, blocks: note.blocks.filter(block => !gone.has(block.id)) })));
    setDrafts(current => Object.fromEntries(Object.entries(current).filter(([key]) => !key.startsWith("blocks/") || !gone.has(Number(key.split("/")[1])))));
  }
  const dropEmptyLines = () => dropNewLines((block, typed) => !typed.trim());

  function toggleFlag(key: string) {
    const next = new Set(flags);
    if (!next.delete(key)) next.add(key);
    setFlags(next);
    try { localStorage.setItem(FLAGS, JSON.stringify([...next])); setFlagsStored(true); } catch { setFlagsStored(false); }
  }

  function openNote(id: number) { dropEmptyLines(); setSelectedId(id); setPanelOpen(false); requestAnimationFrame(() => requestAnimationFrame(() => setPanelOpen(true))); }
  function closeNote() { (document.activeElement as HTMLElement | null)?.blur(); dropEmptyLines(); setPanelOpen(false); setTimeout(() => setSelectedId(null), 320); } // blur first: Escape alone would drop the text being typed

  // canvas drag/pan (unchanged mechanics)
  function down(event: React.PointerEvent, note: Note) { if ((event.target as HTMLElement).matches("input,textarea,button")) return; drag.current = { note, x: (event.clientX - view.x) / view.scale - note.canvas_x, y: (event.clientY - view.y) / view.scale - note.canvas_y }; (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId); }
  function move(event: React.PointerEvent) { if (!drag.current) return; const { note, x, y } = drag.current; const changes = { canvas_x: (event.clientX - view.x) / view.scale - x, canvas_y: (event.clientY - view.y) / view.scale - y }; setNotes(current => current.map(item => item.id === note.id ? { ...item, ...changes } : item)); }
  function up() { if (!drag.current) return; const note = drag.current.note; const current = notes.find(item => item.id === note.id); if (current) void saveNote(note, { canvas_x: current.canvas_x, canvas_y: current.canvas_y }); drag.current = null; }

  const dark = theme === "dark";
  const subjects = useMemo(() => [...new Set(notes.map(n => n.subject).filter(Boolean))].sort(), [notes]);
  const topics = useMemo(() => [...new Set(notes.filter(n => !subjectFilter || n.subject === subjectFilter).map(n => n.topic).filter(Boolean))].sort(), [notes, subjectFilter]);
  const needsReview = useMemo(() => notes.filter(note => reviewReasons(note, flags).length), [notes, flags]);
  const filtered = useMemo(() => {
    const today = new Date(); const todayStart = new Date(today.getFullYear(), today.getMonth(), today.getDate());
    const matchesDate = (dateStr: string) => {
      if (dateFilter === "all") return true;
      const diff = Math.round((todayStart.getTime() - new Date(dateStr + "T00:00:00").getTime()) / 86400000);
      if (dateFilter === "today") return diff === 0;
      if (dateFilter === "week") return diff >= 0 && diff <= 7;
      return diff >= 0 && diff <= 30;
    };
    return (mode === "review" ? needsReview : notes).filter(n => {
      const searchOk = !search || (n.title + " " + n.blocks.map(b => b.content).join(" ")).toLowerCase().includes(search.toLowerCase());
      const subjOk = !subjectFilter || n.subject === subjectFilter;
      const topicOk = !topicFilter || n.topic === topicFilter;
      return searchOk && subjOk && topicOk && matchesDate(n.scan_date);
    });
  }, [notes, needsReview, mode, search, subjectFilter, topicFilter, dateFilter]);
  const grouped = useMemo(() => {
    const byDate = new Map<string, Note[]>();
    [...filtered].sort((a, b) => b.scan_date.localeCompare(a.scan_date)).forEach(n => { if (!byDate.has(n.scan_date)) byDate.set(n.scan_date, []); byDate.get(n.scan_date)!.push(n); });
    return [...byDate.keys()].sort((a, b) => b.localeCompare(a)).map(dateKey => ({ label: groupLabel(dateKey), count: byDate.get(dateKey)!.length, notes: byDate.get(dateKey)! }));
  }, [filtered]);
  const hasActiveFilters = !!(search || subjectFilter || topicFilter || dateFilter !== "all");
  const clearFilters = () => { setSearch(""); setSubjectFilter(""); setTopicFilter(""); setDateFilter("all"); };
  const selected = notes.find(n => n.id === selectedId) || null;
  const reasons = selected ? reviewReasons(selected, flags) : [];
  const queue = mode === "review" ? grouped.flatMap(group => group.notes) : [];
  const next = queue[(queue.findIndex(note => note.id === selectedId) + 1) % queue.length];
  const flagHint = flagsStored ? "Flags are saved only in this browser. They do not change your notes." : "This browser is not storing flags, so they will be gone after a reload.";
  // An open note mentions every failed page, but blankness only when it is about this page.
  const notice = selected?.source && pageNotice({ ...selected.source, blank_pages: selected.source.blank_pages.filter(number => number === selected.source?.page_number) });

  return <main data-theme={theme}>
    <div className="toolbar-outer">
      <div className="toolbar">
        <div className="brand"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><path d="M12 20h9" /><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" /></svg>Doooodle</div>
        <div className="search-wrap"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8" /><path d="m21 21-4.3-4.3" /></svg><input className="input" placeholder="Search notes…" value={search} onChange={e => setSearch(e.target.value)} /></div>
        <select className="input" value={subjectFilter} onChange={e => { setSubjectFilter(e.target.value); setTopicFilter(""); }}>
          <option value="">All subjects</option>
          {subjects.map(s => <option key={s} value={s}>{s}</option>)}
        </select>
        <select className="input" value={dateFilter} onChange={e => setDateFilter(e.target.value as DateFilter)}>
          <option value="all">All dates</option>
          <option value="today">Today</option>
          <option value="week">Last 7 days</option>
          <option value="month">Last 30 days</option>
        </select>
        <div className="seg">
          <button className={mode === "grid" ? "active" : ""} onClick={() => setMode("grid")}>Grid</button>
          <button className={mode === "review" ? "active" : ""} onClick={() => { setMode("review"); clearFilters(); }}>Needs review <span className={`review-count${needsReview.length ? " some" : ""}`}>{needsReview.length}</span></button>
          <button className={mode === "canvas" ? "active" : ""} onClick={() => setMode("canvas")}>Canvas</button>
        </div>
        <button className="btn btn-icon btn-secondary" title="Toggle theme" onClick={() => setTheme(t => t === "light" ? "dark" : "light")}>
          {dark
            ? <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="4" /><path d="M12 2v2" /><path d="M12 20v2" /><path d="m4.93 4.93 1.41 1.41" /><path d="m17.66 17.66 1.41 1.41" /><path d="M2 12h2" /><path d="M20 12h2" /><path d="m6.34 17.66-1.41 1.41" /><path d="m19.07 4.93-1.41 1.41" /></svg>
            : <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" /></svg>}
        </button>
        <div className="import"><select className="input reader" aria-label="What is on the page" title="Code is experimental. It misreads normal handwriting far more often." value={reader} onChange={e => setReader(e.target.value as "text" | "code")} disabled={busy}>
          <option value="text">Handwriting</option>
          <option value="code">Code (experimental)</option>
        </select>
        <label className="btn btn-primary">{busy ? <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round" style={{ animation: "dspin .8s linear infinite" }}><path d="M21 12a9 9 0 1 1-9-9" /></svg> : <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><path d="M4 14.9A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 .5 8.97" /><path d="M12 12v9" /><path d="m16 16-4-4-4 4" /></svg>}{busy ? "Processing…" : "Upload scan"}<input type="file" accept="image/*,application/pdf" capture="environment" onChange={upload} disabled={busy} style={{ display: "none" }} /></label></div>
      </div>
      {mode !== "canvas" && topics.length > 0 && <div className="topics-row">
        <span className="text-muted" style={{ fontSize: 11, marginRight: 2 }}>Topic:</span>
        {topics.map(t => <button key={t} className={`tag tag-btn${t === topicFilter ? " active" : ""}`} onClick={() => setTopicFilter(cur => cur === t ? "" : t)}>{t}</button>)}
        {hasActiveFilters && <button className="btn btn-ghost" style={{ fontSize: 12, padding: "2px 8px" }} onClick={clearFilters}>Clear filters</button>}
      </div>}
    </div>

    {message && <div role="status" style={{ maxWidth: 1400, margin: "0 auto", padding: "10px 24px" }}>{message}</div>}

    {mode === "canvas" && <section className="canvas-shell" ref={canvas} onPointerDown={e => { if (e.target === e.currentTarget) pan.current = { x: e.clientX - view.x, y: e.clientY - view.y }; }} onPointerMove={e => { move(e); if (pan.current) setViewTransform(current => ({ ...current, x: e.clientX - pan.current!.x, y: e.clientY - pan.current!.y })); }} onPointerUp={() => { up(); pan.current = null; }}>
      <div className="scene" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
        {notes.map(note => <article className="note-card" key={note.id} style={{ left: note.canvas_x, top: note.canvas_y }} onPointerDown={e => down(e, note)}>
          <small>{note.scan_date} / {note.subject || "Unsorted"}{note.topic && ` / ${note.topic}`}</small>
          <input className="title-input" {...field(`notes/${note.id}/title`, note.title)} />
          <img src={`${API}/uploads/${note.image_path}`} alt="Handwritten scan preview" />
          {note.blocks.map(block => <textarea key={block.id} {...field(`blocks/${block.id}/content`, block.content)} />)}
        </article>)}
      </div>
    </section>}

    {mode !== "canvas" && <div className="grid-body">
      {mode === "review" && needsReview.length > 0 && <p className="review-intro">Known import problems, and lines you flagged. Doooodle does not check whether the rest of the text is correct. {flagHint}</p>}
      {mode === "review" && notes.length > 0 && needsReview.length === 0 && <div className="state-block">
        <h3>Nothing to review</h3>
        <p style={{ maxWidth: 420 }}>There are no known import problems, and you have not flagged any lines. That does not mean every line was read correctly. To flag one, open a note and choose “Flag as wrong”.</p>
      </div>}
      {notes.length === 0 && <div className="state-block">
        <div className="state-icon"><svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round"><path d="M15 3h4a2 2 0 0 1 2 2v4" /><path d="M9 21H5a2 2 0 0 1-2-2v-4" /><path d="M3 9V5a2 2 0 0 1 2-2h4" /><path d="M21 15v4a2 2 0 0 1-2 2h-4" /><path d="M9 9h.01" /><path d="M15 15h.01" /><path d="m9 15 6-6" /></svg></div>
        <h2>No notes yet</h2>
        <p className="text-muted" style={{ maxWidth: 340 }}>Scan a handwritten page and Doooodle will crop it, tag it, and transcribe it for you.</p>
      </div>}

      {(mode === "review" ? needsReview : notes).length > 0 && filtered.length === 0 && <div className="state-block">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round" style={{ opacity: .5 }}><circle cx="11" cy="11" r="8" /><path d="m21 21-4.3-4.3" /></svg>
        <h3>No notes match</h3>
        <p className="text-muted" style={{ maxWidth: 320 }}>Try a different search term or clear your filters.</p>
        <button className="btn btn-secondary" onClick={clearFilters}>Clear filters</button>
      </div>}

      {grouped.map(group => <div className="date-group" key={group.label}>
        <h4 className="date-heading">{group.label}<span className="rule" /><span className="text-muted" style={{ fontFamily: "var(--font-body)", fontSize: 12, fontWeight: 600 }}>{group.count}</span></h4>
        <div className="cards">
          {group.notes.map(note => {
            const rot = rotation(note.id);
            return <div key={note.id} className="sticky-card" style={{ background: stickyColor(note.subject, dark), transform: `rotate(${rot}deg)` }} onClick={() => openNote(note.id)}>
              <div className="tape" />
              <div className="fold" />
              <div className="thumb"><img src={`${API}/uploads/${note.image_path}`} alt="" /></div>
              <h5>{note.title}</h5>
              <p>{truncate(note.blocks.find(block => block.content.trim())?.content || "(no text detected)", 92)}</p>
              <div className="tags">
                {reviewReasons(note, flags).map(reason => <span key={reason} className="tag review-reason">{reason}</span>)}
                {note.subject && <span className="tag" style={{ border: "1px solid var(--color-accent)", color: "var(--color-accent)" }}>{note.subject}</span>}
                {note.topic && <span className="tag">{note.topic}</span>}
              </div>
              <div className="date">{dateLabel(note.scan_date)}</div>
            </div>;
          })}
        </div>
      </div>)}
    </div>}

    {selected && <>
      <div className="backdrop" style={{ opacity: panelOpen ? 1 : 0 }} onClick={closeNote} />
      <div className="panel" style={{ transform: panelOpen ? "translateX(0) scale(1)" : "translateX(60px) scale(.94)", opacity: panelOpen ? 1 : 0 }} onClick={e => e.stopPropagation()}>
        <div className="panel-head">
          <div style={{ flex: 1, minWidth: 0 }}>
            <input className="input" {...field(`notes/${selected.id}/title`, selected.title)} />
            <div className="panel-meta">
              <div className="field"><label>Subject</label><input className="input" {...field(`notes/${selected.id}/subject`, selected.subject)} /></div>
              <div className="field"><label>Topic</label><input className="input" {...field(`notes/${selected.id}/topic`, selected.topic)} /></div>
              <div className="field"><label>Scanned</label><input className="input" type="date" {...field(`notes/${selected.id}/scan_date`, selected.scan_date)} onChange={e => save(`notes/${selected.id}/scan_date`, e.target.value)} /></div>
            </div>
            {notice && <p style={{ margin: "10px 0 0", fontSize: 13 }}>This is page {selected.source?.page_number} of {selected.source?.page_count}. {notice}</p>}
          </div>
          <button className="btn btn-icon btn-secondary" onClick={closeNote}><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round"><path d="M18 6 6 18" /><path d="m6 6 12 12" /></svg></button>
        </div>
        {(reasons.length > 0 || next) && <div className="review-bar">
          <span>{reasons.length ? `Needs review: ${reasons.join(" · ")}` : "Nothing left to review in this note"}</span>
          {next && next.id !== selected.id && <button className="btn btn-secondary" onClick={() => openNote(next.id)}>Next to review</button>}
        </div>}
        <div className="panel-body" key={selected.id}>
          <div className="panel-scan"><a className="panel-scan-frame" href={`${API}/uploads/${selected.image_path}`} target="_blank" rel="noreferrer" title="Open the scan preview full size" aria-label="Open the scan preview full size"><img src={`${API}/uploads/${selected.image_path}`} alt="Handwritten scan preview" /></a></div>
          <div className="panel-blocks">
            {selected.blocks.length > 0 && <p className="flag-hint">{flagHint}</p>}
            {selected.blocks.map((block, i) => {
              const key = flagKey(selected, block), flagged = flags.has(key), action = flagged ? "Remove flag" : "Flag as wrong", text = `blocks/${block.id}/content`;
              return <Fragment key={block.id}>
                <button className="add-line" aria-label={`Add missing line before line ${i + 1}`} onClick={() => addLine(selected, i)}>+ Add missing line</button>
                <div className={`field${flagged ? " flagged" : ""}`}>
                  <div className="line-head">
                    <label htmlFor={`line-${block.id}`}>Line {i + 1}{flagged && " · flagged by you"}{block.added && " · new, not saved yet"}</label>
                    {!block.added && <button className="flag" aria-label={`${action}, line ${i + 1}`} onClick={() => toggleFlag(key)}>{action}</button>}
                    {/* preventDefault keeps the cursor in the box, so discarding does not save the line first */}
                    {block.added && !drafts[text]?.saving && <button className="flag" aria-label={`Discard line ${i + 1}`} onMouseDown={e => e.preventDefault()} onClick={() => dropNewLines(line => line.id === block.id)}>Discard</button>}
                  </div>
                  <textarea id={`line-${block.id}`} className="input" autoFocus={block.added} placeholder={block.added ? "Type the missing line. It is saved when you leave this box." : undefined} {...field(text, block.content)} />
                </div>
              </Fragment>;
            })}
            {selected.blocks.length === 0 && <p className="text-muted">No text detected on this page.</p>}
            <button className="add-line" aria-label="Add missing line at the end" onClick={() => addLine(selected, selected.blocks.length)}>+ Add missing line</button>
          </div>
        </div>
      </div>
    </>}

    {failed.length > 0
      ? <div className="save-status" role="alert"><span>{failed.length === 1 ? "1 edit" : `${failed.length} edits`} not saved. {failed[0][1].error} Your text is still here.</span><button className="btn" onClick={() => failed.forEach(([key, draft]) => save(key, draft.value))}>Retry</button></div>
      : Object.values(drafts).some(draft => draft.saving) && <div className="save-status" role="status">Saving…</div>}
  </main>;
}
