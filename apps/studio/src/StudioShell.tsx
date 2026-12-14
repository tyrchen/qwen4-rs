import {
  AudioLines,
  Check,
  ChevronDown,
  Cpu,
  Film,
  MessageSquare,
  Mic,
  Moon,
  Music,
  Pencil,
  Plus,
  Power,
  Shapes,
  Sun,
  Trash2,
  UserPlus,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { App as ChatPage } from "./App";
import { MusicPage } from "./pages/MusicPage";
import { RuntimePage } from "./pages/RuntimePage";
import { SpeechPage } from "./pages/SpeechPage";
import { SvgPage } from "./pages/SvgPage";
import { TranscribePage } from "./pages/TranscribePage";
import { VideoPage } from "./pages/VideoPage";
import {
  createStudioUser,
  deleteStudioUser,
  fetchJobs,
  fetchRuntimeModels,
  fetchRuntimeStatus,
  fetchUsers,
  formatBytes,
  type JobRecord,
  type ModelSnapshot,
  type RuntimeStatus,
  type StudioUser,
  unloadRuntimeModel,
  updateStudioUser,
} from "./runtimeApi";

type StudioTab = "chat" | "tts" | "asr" | "music" | "video" | "svg" | "runtime";

interface NavItem {
  id: StudioTab;
  label: string;
  icon: typeof MessageSquare;
}

const NAV_ITEMS: NavItem[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "tts", label: "Speech", icon: AudioLines },
  { id: "asr", label: "Transcribe", icon: Mic },
  { id: "music", label: "Music", icon: Music },
  { id: "video", label: "Video", icon: Film },
  { id: "svg", label: "SVG", icon: Shapes },
  { id: "runtime", label: "Runtime", icon: Cpu },
];

const STORAGE_THEME = "tensa_studio_theme_v1";
const STORAGE_USER_LOCAL = "tensa_studio_active_user_v1";
const STORAGE_USER_SESSION = "tensa_studio_tab_user_v1";

const USER_COLORS = [
  "#d97757",
  "#2d7a56",
  "#3b82f6",
  "#8b5cf6",
  "#ec4899",
  "#d97706",
  "#0891b2",
  "#dc2626",
];

function readInitialTheme(): boolean {
  try {
    const saved =
      localStorage.getItem(STORAGE_THEME) ||
      localStorage.getItem("qwen4_rs_theme_v1") ||
      localStorage.getItem("qwen4_ui_theme_v1");
    if (saved) return saved === "dark";
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  } catch {
    return false;
  }
}

function readInitialUserId(): string {
  try {
    return (
      sessionStorage.getItem(STORAGE_USER_SESSION) ||
      localStorage.getItem(STORAGE_USER_LOCAL) ||
      "default"
    );
  } catch {
    return "default";
  }
}

export function StudioShell() {
  const [tab, setTab] = useState<StudioTab>("chat");
  // Keep-alive lazy mount set so switching tabs NEVER aborts Chat streams or clears workbenches.
  const [mountedTabs, setMountedTabs] = useState<Record<StudioTab, boolean>>({
    chat: true,
    tts: false,
    asr: false,
    music: false,
    video: false,
    svg: false,
    runtime: false,
  });

  const [dark, setDark] = useState<boolean>(readInitialTheme);
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const [models, setModels] = useState<ModelSnapshot[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);

  // Multi-user profile state (isolated per browser tab via sessionStorage so two users can chat
  // concurrently from separate tabs against Qwen4's continuous-batching engine).
  const [users, setUsers] = useState<StudioUser[]>([
    {
      id: "default",
      name: "Default",
      avatarColor: "#d97757",
      conversationCount: 0,
      createdAt: 0,
      updatedAt: 0,
    },
  ]);
  const [activeUserId, setActiveUserId] = useState<string>(readInitialUserId);
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [newUserName, setNewUserName] = useState("");
  const [newUserColor, setNewUserColor] = useState(USER_COLORS[1]);
  const [editingUserId, setEditingUserId] = useState<string | null>(null);
  const [editingUserName, setEditingUserName] = useState("");
  const [userError, setUserError] = useState<string | null>(null);
  const userMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem(STORAGE_THEME, dark ? "dark" : "light");
    } catch {
      // ignore
    }
  }, [dark]);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (userMenuRef.current && !userMenuRef.current.contains(e.target as Node)) {
        setUserMenuOpen(false);
        setEditingUserId(null);
      }
    };
    if (userMenuOpen) {
      document.addEventListener("mousedown", handleOutside);
      return () => document.removeEventListener("mousedown", handleOutside);
    }
  }, [userMenuOpen]);

  const selectTab = useCallback((next: StudioTab) => {
    setTab(next);
    setMountedTabs((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
  }, []);

  const refreshUsers = useCallback(async () => {
    const list = await fetchUsers();
    if (list.length > 0) {
      setUsers(list);
      setActiveUserId((cur) => (list.some((u) => u.id === cur) ? cur : list[0].id));
    }
  }, []);

  const refresh = useCallback(async () => {
    const [st, ms, js] = await Promise.all([
      fetchRuntimeStatus(),
      fetchRuntimeModels(),
      fetchJobs(),
    ]);
    setStatus(st);
    setModels(ms);
    setJobs(js);
  }, []);

  useEffect(() => {
    void refresh();
    void refreshUsers();
    let es: EventSource | null = null;
    try {
      es = new EventSource("/v1/runtime/events");
      es.addEventListener("snapshot", () => {
        void refresh();
      });
      es.addEventListener("runtime", () => {
        void refresh();
      });
    } catch {
      // Runtime SSE unavailable when served by legacy standalone server.
    }
    return () => {
      es?.close();
    };
  }, [refresh, refreshUsers]);

  const switchUser = useCallback((id: string) => {
    setActiveUserId(id);
    setUserMenuOpen(false);
    setEditingUserId(null);
    setUserError(null);
    try {
      sessionStorage.setItem(STORAGE_USER_SESSION, id);
      localStorage.setItem(STORAGE_USER_LOCAL, id);
    } catch {
      // ignore
    }
  }, []);

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newUserName.trim();
    if (!trimmed) return;
    setUserError(null);
    try {
      const created = await createStudioUser(trimmed, newUserColor);
      setNewUserName("");
      setNewUserColor(USER_COLORS[(users.length + 1) % USER_COLORS.length]);
      await refreshUsers();
      switchUser(created.id);
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRenameUser = async (id: string) => {
    const trimmed = editingUserName.trim();
    if (!trimmed) return;
    setUserError(null);
    try {
      await updateStudioUser(id, { name: trimmed });
      setEditingUserId(null);
      await refreshUsers();
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteUser = async (id: string) => {
    setUserError(null);
    try {
      await deleteStudioUser(id);
      if (activeUserId === id) {
        switchUser("default");
      }
      await refreshUsers();
    } catch (err) {
      setUserError(err instanceof Error ? err.message : String(err));
    }
  };

  const activeUser = useMemo(
    () => users.find((u) => u.id === activeUserId) ?? users[0],
    [users, activeUserId],
  );

  const loadedModels = models.filter((m) => m.state === "ready");
  const activeJobCount = jobs.filter(
    (j) => j.state === "queued" || j.state === "loading_model" || j.state === "running",
  ).length;
  const memPct =
    status && status.memoryBudgetBytes > 0
      ? Math.min(100, Math.round((status.deviceAllocatedBytes / status.memoryBudgetBytes) * 100))
      : 0;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#FAF9F5] text-[#141413] dark:bg-[#141413] dark:text-[#F4F3EE]">
      {/* Shared left capability rail */}
      <aside className="flex w-[68px] shrink-0 flex-col items-center border-r border-[#E5E2D9] bg-[#F2EFE7] py-3 dark:border-[#2A2A27] dark:bg-[#181816]">
        <button
          type="button"
          onClick={() => selectTab("chat")}
          className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-[#D97757] text-sm font-bold text-white shadow-xs transition hover:bg-[#C66545]"
          title="Tensa Studio"
        >
          T
        </button>

        <nav className="flex flex-1 flex-col items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            const showJobDot = item.id === "runtime" && activeJobCount > 0;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => selectTab(item.id)}
                title={item.label}
                className={`relative flex h-12 w-13 flex-col items-center justify-center rounded-xl transition ${
                  active
                    ? "bg-[#D97757]/15 text-[#C66545] font-semibold dark:bg-[#D97757]/20 dark:text-[#E89174]"
                    : "text-[#6B6A64] hover:bg-black/5 hover:text-[#141413] dark:text-[#9E9C94] dark:hover:bg-white/6 dark:hover:text-[#F4F3EE]"
                }`}
              >
                <Icon className="h-[18px] w-[18px]" />
                <span className="mt-0.5 text-[10px] leading-none">{item.label}</span>
                {showJobDot && (
                  <span className="absolute top-1.5 right-2 h-2 w-2 animate-pulse rounded-full bg-[#D97757]" />
                )}
              </button>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={() => setDark((d) => !d)}
          title={dark ? "Switch to light theme" : "Switch to dark theme"}
          className="mt-2 flex h-9 w-9 items-center justify-center rounded-xl border border-[#E5E2D9] bg-white/70 text-[#57564F] transition hover:bg-white hover:text-[#141413] dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199] dark:hover:bg-[#2B2B28] dark:hover:text-[#F4F3EE]"
        >
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </aside>

      {/* Main viewport + unified top telemetry & multi-user bar */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-[#E5E2D9] bg-[#FAF9F5]/95 px-4 text-xs backdrop-blur-sm dark:border-[#2A2A27] dark:bg-[#161614]/95">
          {/* Left: Hardware + VRAM telemetry */}
          <div className="flex min-w-0 items-center gap-3">
            {status ? (
              <>
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#141413] dark:text-[#F4F3EE]">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  <span className="truncate">{status.deviceName}</span>
                </span>
                <span className="hidden rounded-md border border-[#E5E2D9] bg-[#F2EFE7] px-1.5 py-0.5 font-mono text-[10px] text-[#57564F] uppercase sm:inline dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#A3A199]">
                  {status.metalTier ?? status.backend}
                </span>
                <div className="hidden items-center gap-2 md:flex">
                  <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#2A2A27]">
                    <div
                      className={`h-full transition-all ${
                        memPct >= 85
                          ? "bg-red-500"
                          : memPct >= 65
                            ? "bg-amber-500"
                            : "bg-[#D97757]"
                      }`}
                      style={{ width: `${memPct}%` }}
                    />
                  </div>
                  <span className="font-mono text-[11px] text-[#6B6A64] dark:text-[#A3A199]">
                    {formatBytes(status.deviceAllocatedBytes)} /{" "}
                    {formatBytes(status.memoryBudgetBytes)}
                  </span>
                </div>
              </>
            ) : (
              <span className="text-[#6B6A64] dark:text-[#9E9C94]">Tensa Studio</span>
            )}
          </div>

          {/* Center/Right: Resident model pills + User switcher */}
          <div className="flex items-center gap-2.5">
            <div className="hidden max-w-[44vw] items-center gap-1.5 overflow-x-auto lg:flex">
              {loadedModels.length === 0 ? (
                <span className="text-[11px] text-[#8C8A82] dark:text-[#787670]">
                  On-demand · 0 resident
                </span>
              ) : (
                loadedModels.map((m) => (
                  <span
                    key={m.descriptor.id}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-emerald-600/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300"
                  >
                    <span>{m.descriptor.id}</span>
                    {m.pinned && (
                      <span className="text-[9px] uppercase opacity-75">pin</span>
                    )}
                    <button
                      type="button"
                      title={`Unload ${m.descriptor.id}`}
                      onClick={() => {
                        void unloadRuntimeModel(m.descriptor.id, false).then(refresh);
                      }}
                      className="rounded-full p-0.5 transition hover:bg-emerald-600/20"
                    >
                      <Power className="h-3 w-3" />
                    </button>
                  </span>
                ))
              )}
            </div>

            {/* Multi-User Profile Switcher */}
            <div ref={userMenuRef} className="relative">
              <button
                type="button"
                onClick={() => {
                  setUserMenuOpen((v) => !v);
                  void refreshUsers();
                }}
                className="inline-flex items-center gap-2 rounded-full border border-[#E5E2D9] bg-white px-2.5 py-1 text-xs font-medium text-[#141413] shadow-2xs transition hover:border-[#D97757]/50 dark:border-[#2E2E2B] dark:bg-[#222220] dark:text-[#F4F3EE] dark:hover:border-[#D97757]/50"
                title="Switch or manage Studio users (supports concurrent multi-user Chat)"
              >
                <span
                  className="flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-bold text-white"
                  style={{ backgroundColor: activeUser?.avatarColor ?? "#d97757" }}
                >
                  {(activeUser?.name ?? "D").slice(0, 1).toUpperCase()}
                </span>
                <span className="max-w-[110px] truncate">{activeUser?.name ?? "Default"}</span>
                <ChevronDown className="h-3 w-3 opacity-60" />
              </button>

              {userMenuOpen && (
                <div className="absolute right-0 z-50 mt-1.5 w-72 rounded-2xl border border-[#E5E2D9] bg-white p-3 shadow-xl dark:border-[#2E2E2B] dark:bg-[#1C1C1A]">
                  <div className="mb-2 flex items-center justify-between">
                    <div>
                      <div className="text-xs font-semibold text-[#141413] dark:text-[#F4F3EE]">
                        Studio Users
                      </div>
                      <div className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                        Isolated chats &amp; settings per user (multi-tab ready)
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setUserMenuOpen(false)}
                      className="rounded p-1 text-[#6B6A64] hover:bg-black/5 dark:hover:bg-white/10"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {userError && (
                    <div className="mb-2 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-600 dark:text-red-300">
                      {userError}
                    </div>
                  )}

                  <div className="max-h-56 space-y-1 overflow-y-auto py-1">
                    {users.map((u) => {
                      const isCurrent = u.id === activeUser?.id;
                      const isEditing = editingUserId === u.id;
                      return (
                        <div
                          key={u.id}
                          className={`group flex items-center gap-2 rounded-xl px-2 py-1.5 text-xs transition ${
                            isCurrent
                              ? "bg-[#D97757]/12 text-[#141413] dark:bg-[#D97757]/20 dark:text-[#F4F3EE]"
                              : "hover:bg-[#F5F3EC] dark:hover:bg-[#262624]"
                          }`}
                        >
                          <span
                            className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-bold text-white"
                            style={{ backgroundColor: u.avatarColor }}
                          >
                            {u.name.slice(0, 1).toUpperCase()}
                          </span>

                          {isEditing ? (
                            <div className="flex flex-1 items-center gap-1">
                              <input
                                value={editingUserName}
                                onChange={(e) => setEditingUserName(e.target.value)}
                                onKeyDown={(e) => {
                                  if (e.key === "Enter") void handleRenameUser(u.id);
                                  if (e.key === "Escape") setEditingUserId(null);
                                }}
                                autoFocus
                                className="min-w-0 flex-1 rounded-md border border-[#D97757] bg-white px-1.5 py-0.5 text-xs outline-none dark:bg-[#141413]"
                              />
                              <button
                                type="button"
                                onClick={() => void handleRenameUser(u.id)}
                                className="rounded p-1 text-emerald-600 hover:bg-emerald-500/10"
                              >
                                <Check className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => switchUser(u.id)}
                              className="flex min-w-0 flex-1 flex-col text-left"
                            >
                              <span className="truncate font-medium">{u.name}</span>
                              <span className="text-[10px] text-[#6B6A64] dark:text-[#9E9C94]">
                                {u.conversationCount} chats · {u.id}
                              </span>
                            </button>
                          )}

                          {!isEditing && (
                            <div className="flex items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
                              <button
                                type="button"
                                title="Rename user"
                                onClick={() => {
                                  setEditingUserId(u.id);
                                  setEditingUserName(u.name);
                                }}
                                className="rounded p-1 text-[#6B6A64] hover:bg-black/10 dark:hover:bg-white/10"
                              >
                                <Pencil className="h-3 w-3" />
                              </button>
                              {u.id !== "default" && (
                                <button
                                  type="button"
                                  title="Delete user and their chats"
                                  onClick={() => void handleDeleteUser(u.id)}
                                  className="rounded p-1 text-red-500 hover:bg-red-500/15"
                                >
                                  <Trash2 className="h-3 w-3" />
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <form
                    onSubmit={(e) => void handleCreateUser(e)}
                    className="mt-2.5 border-t border-[#E5E2D9] pt-2.5 dark:border-[#2E2E2B]"
                  >
                    <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-medium text-[#6B6A64] dark:text-[#9E9C94]">
                      <UserPlus className="h-3 w-3" />
                      Add New User
                    </div>
                    <div className="flex items-center gap-1.5">
                      <input
                        value={newUserName}
                        onChange={(e) => setNewUserName(e.target.value)}
                        placeholder="e.g. Alice, Team..."
                        className="min-w-0 flex-1 rounded-lg border border-[#E5E2D9] bg-[#FAF9F5] px-2.5 py-1.5 text-xs outline-none focus:border-[#D97757] dark:border-[#2E2E2B] dark:bg-[#141413]"
                      />
                      <button
                        type="submit"
                        disabled={!newUserName.trim()}
                        className="inline-flex h-7 items-center gap-1 rounded-lg bg-[#D97757] px-2.5 text-xs font-medium text-white transition hover:bg-[#C66545] disabled:opacity-40"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add
                      </button>
                    </div>
                    <div className="mt-2 flex items-center gap-1.5">
                      {USER_COLORS.map((c) => (
                        <button
                          key={c}
                          type="button"
                          onClick={() => setNewUserColor(c)}
                          className={`h-4 w-4 rounded-full transition ${
                            newUserColor === c ? "ring-2 ring-offset-1 ring-[#141413] dark:ring-white dark:ring-offset-[#1C1C1A]" : "opacity-75 hover:opacity-100"
                          }`}
                          style={{ backgroundColor: c }}
                          aria-label={`Select color ${c}`}
                        />
                      ))}
                    </div>
                  </form>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Keep-Alive Viewport: Switching tabs preserves active Chat streams & all workbench state */}
        <main className="relative min-h-0 min-w-0 flex-1 overflow-hidden">
          {mountedTabs.chat && (
            <div className={tab === "chat" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <ChatPage
                key={activeUser?.id ?? "default"}
                userId={activeUser?.id ?? "default"}
                userName={activeUser?.name ?? "Default"}
                userAvatarColor={activeUser?.avatarColor ?? "#d97757"}
                runtimeStatus={status}
                onUsersChanged={() => void refreshUsers()}
              />
            </div>
          )}
          {mountedTabs.tts && (
            <div className={tab === "tts" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <SpeechPage models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.asr && (
            <div className={tab === "asr" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <TranscribePage onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.music && (
            <div className={tab === "music" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <MusicPage onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.video && (
            <div className={tab === "video" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <VideoPage status={status} models={models} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.svg && (
            <div className={tab === "svg" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <SvgPage status={status} onModelActivity={() => void refresh()} />
            </div>
          )}
          {mountedTabs.runtime && (
            <div className={tab === "runtime" ? "h-full w-full min-h-0 min-w-0" : "hidden"}>
              <RuntimePage
                status={status}
                models={models}
                jobs={jobs}
                onRefresh={() => void refresh()}
              />
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
