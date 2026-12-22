/* MangaTranslate.exe - starts the web app. A launcher, not a bundle: it lives in the project
 * folder and uses .venv\Scripts\python.exe and pdf_translate\main.py that are already there
 * (models + llama + Python are about 10 GB, too much for one .exe).
 *
 *   MangaTranslate.exe [auto|cpu|gpu]      app mode: the UI in its own window, no console
 *   MangaTranslate.exe console [...]       like start_web_app.bat: console with the server
 *                                          output, UI in the default browser
 *   MangaTranslate.exe lan [...]           reachable from the network; always with the console,
 *                                          because the login password is printed there
 *   MangaTranslate.exe shortcut            desktop + Start menu shortcuts to this file
 *   MangaTranslate.exe --check [...]       print what would be started and exit (tests)
 *
 * App mode:
 *   - the server runs with a console that has no window; its output goes to
 *     pdf_translate\data\server_output.log (a windowless console, not "no console": otherwise
 *     every nvidia-smi / netstat the server starts would flash a window of its own);
 *   - the server and everything it starts (the real python behind the .venv stub, the OCR
 *     worker, llama-server) are in one job object that ends with this program, so nothing is
 *     left running, also when this program is ended from the Task Manager;
 *   - the window is Microsoft Edge (or Chrome) in --app mode with a profile of its own under
 *     %LOCALAPPDATA%\MangaTranslate, so its process belongs to this window only and closing
 *     the window can be noticed;
 *   - closing the window ends that job and any llama-server of this folder left by an earlier
 *     console start (the GPU is free again). Without Edge / Chrome it falls back to console mode.
 * Build: launcher/build.py (zig cc, cross-compiles from any OS).
 */
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <iphlpapi.h>
#include <shellapi.h>
#include <shlwapi.h>
#include <objbase.h>
#include <tlhelp32.h>
#include <conio.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

#ifndef SOURCE_SHA1
#define SOURCE_SHA1 "unknown"
#endif
/* found in the file by test/test_launcher.py: the .exe was built from this launcher.c */
__attribute__((used)) static const char BUILT_FROM[] = "launcher.c sha1=" SOURCE_SHA1;

#define PATH_MAX_W (MAX_PATH * 2)
#define APP_TITLE L"Manga Translate"

typedef struct { const wchar_t *name, *value; } setting_t;      /* value NULL = remove the variable */

/* MODE-TABLE-BEGIN  (kept equal to start_web_app.bat by test/test_launcher.py) */
static const setting_t MODE_CPU[] = {
    {L"CPU_ONLY", L"1"}, {L"LAMA_BACKEND", L"onnx"}, {L"EXTRACT_DEVICE", L"cpu"}, {L"MANGA_OCR_GPU_WORKER", L"0"}, {NULL, NULL}};
static const setting_t MODE_GPU[] = {
    {L"CPU_ONLY", NULL}, {L"LAMA_BACKEND", L"auto"}, {L"EXTRACT_DEVICE", L"cpu"}, {L"MANGA_OCR_GPU_WORKER", L"1"}, {NULL, NULL}};
static const setting_t MODE_AUTO[] = {{NULL, NULL}};
static const setting_t LAN[] = {{L"HOST", L"0.0.0.0"}, {NULL, NULL}};
/* MODE-TABLE-END */

typedef struct {
    wchar_t root[PATH_MAX_W], python[PATH_MAX_W], app_dir[PATH_MAX_W], script[PATH_MAX_W];
    wchar_t browser[PATH_MAX_W], profile[PATH_MAX_W], loading[PATH_MAX_W], log[PATH_MAX_W], url[64];
    int have_venv, have_app, have_browser, have_loading, port;
} paths_t;

/* ── output ── */
static void out(const wchar_t *fmt, ...) {
    wchar_t wide[2048];
    char utf8[6144];
    va_list args;
    va_start(args, fmt);
    _vsnwprintf(wide, 2047, fmt, args);
    va_end(args);
    wide[2047] = 0;
    int n = WideCharToMultiByte(CP_UTF8, 0, wide, -1, utf8, sizeof utf8, NULL, NULL);
    if (n > 1) fwrite(utf8, 1, (size_t)n - 1, stdout);
    fflush(stdout);
}

/* This is a windowed program: it has a console only when it was given one (a pipe, a parent
 * console) or makes one. Returns 0 when there is nowhere to write. */
static int get_console(int make_one) {
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h != NULL && h != INVALID_HANDLE_VALUE && GetFileType(h) != FILE_TYPE_UNKNOWN) return 1;   /* redirected */
    if (!AttachConsole(ATTACH_PARENT_PROCESS) && !(make_one && AllocConsole())) return 0;
    freopen("CONOUT$", "w", stdout);
    freopen("CONOUT$", "w", stderr);
    freopen("CONIN$", "r", stdin);
    SetConsoleOutputCP(CP_UTF8);
    return 1;
}

static void message(UINT icon, const wchar_t *fmt, ...) {
    wchar_t text[2048];
    va_list args;
    va_start(args, fmt);
    _vsnwprintf(text, 2047, fmt, args);
    va_end(args);
    text[2047] = 0;
    MessageBoxW(NULL, text, APP_TITLE, MB_OK | icon | MB_SETFOREGROUND);
}

static int exists(const wchar_t *path) {
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

static void apply(const setting_t *s, int check) {
    for (; s->name; s++) {
        if (check) out(L"env %ls=%ls\n", s->name, s->value ? s->value : L"(removed)");
        else SetEnvironmentVariableW(s->name, s->value);
    }
}

/* ── where things are ── */
static int app_path(HKEY hive, const wchar_t *exe, wchar_t *found) {
    wchar_t key[160];
    DWORD size = PATH_MAX_W * sizeof(wchar_t);
    _snwprintf(key, 160, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\%ls", exe);
    return RegGetValueW(hive, key, NULL, RRF_RT_REG_SZ, NULL, found, &size) == ERROR_SUCCESS && exists(found);
}

static int find_browser(wchar_t *found) {
    static const wchar_t *names[] = {L"msedge.exe", L"chrome.exe"};
    static const wchar_t *folders[] = {L"ProgramFiles(x86)", L"ProgramFiles"};
    for (int n = 0; n < 2; n++) {
        if (app_path(HKEY_LOCAL_MACHINE, names[n], found) || app_path(HKEY_CURRENT_USER, names[n], found)) return 1;
        if (n == 0) {
            for (int f = 0; f < 2; f++) {
                wchar_t base[MAX_PATH];
                DWORD len = GetEnvironmentVariableW(folders[f], base, MAX_PATH);
                if (len == 0 || len >= MAX_PATH) continue;
                _snwprintf(found, PATH_MAX_W, L"%ls\\Microsoft\\Edge\\Application\\msedge.exe", base);
                if (exists(found)) return 1;
            }
        }
    }
    found[0] = 0;
    return 0;
}

static void locate(paths_t *p) {
    DWORD n = GetModuleFileNameW(NULL, p->root, PATH_MAX_W - 1);
    p->root[n] = 0;
    wchar_t *slash = wcsrchr(p->root, L'\\');
    if (slash) *slash = 0;
    _snwprintf(p->python, PATH_MAX_W, L"%ls\\.venv\\Scripts\\python.exe", p->root);
    _snwprintf(p->app_dir, PATH_MAX_W, L"%ls\\pdf_translate", p->root);
    _snwprintf(p->script, PATH_MAX_W, L"%ls\\main.py", p->app_dir);
    _snwprintf(p->log, PATH_MAX_W, L"%ls\\data\\server_output.log", p->app_dir);
    _snwprintf(p->loading, PATH_MAX_W, L"%ls\\launcher\\loading.html", p->root);
    wchar_t local[MAX_PATH];
    DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    if (len > 0 && len < MAX_PATH) _snwprintf(p->profile, PATH_MAX_W, L"%ls\\MangaTranslate\\window", local);
    else _snwprintf(p->profile, PATH_MAX_W, L"%ls\\data\\window_profile", p->app_dir);
    p->have_venv = exists(p->python);
    p->have_app = exists(p->script);
    p->have_loading = exists(p->loading);
    p->have_browser = find_browser(p->browser);
    wchar_t buf[16];
    n = GetEnvironmentVariableW(L"PORT", buf, 16);
    int port = (n > 0 && n < 16) ? _wtoi(buf) : 0;
    p->port = (port > 0 && port < 65536) ? port : 8000;
    _snwprintf(p->url, 64, L"http://127.0.0.1:%d", p->port);
}

/* ── the port ── */
static int answers(int port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int ok = connect(s, (struct sockaddr *)&addr, sizeof addr) == 0;
    closesocket(s);
    return ok;
}

/* An earlier instance still listening on the port is ended, as the .bat does with taskkill. */
static void free_port(int port, int say) {
    ULONG size = 0;
    if (GetExtendedTcpTable(NULL, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) != ERROR_INSUFFICIENT_BUFFER) return;
    MIB_TCPTABLE_OWNER_PID *table = (MIB_TCPTABLE_OWNER_PID *)malloc(size);
    if (!table) return;
    if (GetExtendedTcpTable(table, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) == NO_ERROR) {
        for (DWORD i = 0; i < table->dwNumEntries; i++) {
            DWORD pid = table->table[i].dwOwningPid;
            if (ntohs((u_short)table->table[i].dwLocalPort) != port || pid == 0 || pid == GetCurrentProcessId()) continue;
            HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
            if (!h) { if (say) out(L"Port %d is used by PID %lu and it could not be ended.\n", port, pid); continue; }
            if (say) out(L"Releasing previously occupied Port %d PID %lu\n", port, pid);
            TerminateProcess(h, 1);
            WaitForSingleObject(h, 5000);
            CloseHandle(h);
        }
    }
    free(table);
}

/* ── processes ── */
/* hidden: no console window, output to the log, and (job != NULL) the process tree in a job
 * that is ended when its handle closes. */
static int start_server(const paths_t *p, int hidden, PROCESS_INFORMATION *pi, HANDLE *job) {
    wchar_t command[PATH_MAX_W + 32];
    _snwprintf(command, PATH_MAX_W + 32, L"\"%ls\" main.py", p->have_venv ? p->python : L"python");
    STARTUPINFOW si = {0};
    si.cb = sizeof si;
    DWORD flags = 0;
    HANDLE log = INVALID_HANDLE_VALUE, nul = INVALID_HANDLE_VALUE;
    if (hidden) {
        SECURITY_ATTRIBUTES inherit = {sizeof inherit, NULL, TRUE};
        log = CreateFileW(p->log, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, NULL);
        if (log != INVALID_HANDLE_VALUE && nul != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdInput = nul;
            si.hStdOutput = log;
            si.hStdError = log;
        }
        flags = CREATE_NO_WINDOW | CREATE_SUSPENDED;
        SetEnvironmentVariableW(L"PYTHONUNBUFFERED", L"1");        /* the log is written as things happen */
    }
    BOOL ok = CreateProcessW(NULL, command, NULL, NULL, TRUE, flags, NULL, p->app_dir, &si, pi);
    DWORD error = GetLastError();
    if (ok && hidden) {
        if (job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;
            memset(&limits, 0, sizeof limits);
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            *job = CreateJobObjectW(NULL, NULL);
            if (*job && !(SetInformationJobObject(*job, JobObjectExtendedLimitInformation, &limits, sizeof limits)
                          && AssignProcessToJobObject(*job, pi->hProcess))) {
                CloseHandle(*job);                                  /* without the job: ended one by one */
                *job = NULL;
            }
        }
        ResumeThread(pi->hThread);
    }
    if (log != INVALID_HANDLE_VALUE) CloseHandle(log);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    SetLastError(error);
    return ok != 0;
}

/* llama-server is started detached by the server and outlives it on purpose (console mode: the
 * next start finds it loaded). Closing the app window should free the GPU: end the ones that
 * run from this folder. */
static void stop_llama(const paths_t *p) {
    wchar_t prefix[PATH_MAX_W], image[PATH_MAX_W];
    _snwprintf(prefix, PATH_MAX_W, L"%ls\\", p->root);
    size_t prefix_len = wcslen(prefix);
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    PROCESSENTRY32W entry;
    entry.dwSize = sizeof entry;
    if (Process32FirstW(snap, &entry)) {
        do {
            if (_wcsicmp(entry.szExeFile, L"llama-server.exe")) continue;
            HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, FALSE, entry.th32ProcessID);
            if (!h) continue;
            DWORD size = PATH_MAX_W;
            if (QueryFullProcessImageNameW(h, 0, image, &size) && !_wcsnicmp(image, prefix, prefix_len)) TerminateProcess(h, 0);
            CloseHandle(h);
        } while (Process32NextW(snap, &entry));
    }
    CloseHandle(snap);
}

static int open_window(const paths_t *p, const wchar_t *target, PROCESS_INFORMATION *pi) {
    wchar_t folder[PATH_MAX_W], command[PATH_MAX_W * 4];
    wcsncpy(folder, p->profile, PATH_MAX_W - 1);
    folder[PATH_MAX_W - 1] = 0;
    wchar_t *slash = wcsrchr(folder, L'\\');
    if (slash) { *slash = 0; CreateDirectoryW(folder, NULL); }
    CreateDirectoryW(p->profile, NULL);
    _snwprintf(command, PATH_MAX_W * 4,
               L"\"%ls\" --app=\"%ls\" --user-data-dir=\"%ls\" --no-first-run --no-default-browser-check "
               L"--disable-background-mode --window-size=1500,950",
               p->browser, target, p->profile);
    STARTUPINFOW si = {0};
    si.cb = sizeof si;
    return CreateProcessW(NULL, command, NULL, NULL, FALSE, 0, NULL, NULL, &si, pi) != 0;
}

typedef struct { DWORD pid; int count; } windows_t;

static BOOL CALLBACK count_window(HWND hwnd, LPARAM arg) {
    windows_t *w = (windows_t *)arg;
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == w->pid && IsWindowVisible(hwnd) && GetWindowTextLengthW(hwnd) > 0) w->count++;
    return TRUE;
}

static int visible_windows(DWORD pid) {
    windows_t w = {pid, 0};
    EnumWindows(count_window, (LPARAM)&w);
    return w.count;
}

/* ── console mode (what start_web_app.bat does) ── */
typedef struct { int port; HANDLE child; const wchar_t *url; } browser_t;

static DWORD WINAPI open_browser_when_ready(LPVOID arg) {
    browser_t *b = (browser_t *)arg;
    /* a refused connection to this computer takes about 2 s on Windows, so this is about 10 minutes */
    for (int i = 0; i < 240; i++) {
        if (WaitForSingleObject(b->child, 0) == WAIT_OBJECT_0) return 0;      /* the server ended */
        if (answers(b->port)) {
            HRESULT com = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
            ShellExecuteW(NULL, L"open", b->url, NULL, NULL, SW_SHOWNORMAL);
            if (SUCCEEDED(com)) CoUninitialize();
            return 0;
        }
        Sleep(500);
    }
    return 0;
}

static BOOL WINAPI on_console_event(DWORD kind) {
    /* Ctrl+C / Ctrl+Break go to the server as well; this process waits for it to end. */
    return kind == CTRL_C_EVENT || kind == CTRL_BREAK_EVENT;
}

static void wait_for_key(void) {
    if (!_isatty(_fileno(stdin))) return;
    out(L"\nPress any key to close . . . ");
    _getwch();
    out(L"\n");
}

static int run_console(const paths_t *p, const wchar_t *mode, const setting_t *settings, int lan, int browser, const wchar_t *why) {
    get_console(1);
    SetConsoleTitleW(L"PDF Manga Translation System");
    out(L"========================================================\n");
    out(L"   PDF Manga Translation Service (Port %d)\n", p->port);
    out(L"========================================================\n\n");
    if (why) out(L"%ls\n", why);
    if (!p->have_venv) out(L"[!] .venv not found - run setup_env.ps1 first. Using system python.\n");
    apply(settings, 0);
    if (!wcscmp(mode, L"cpu")) out(L"Mode: CPU only - no GPU is used; Qwen runs on the CPU, slow.\n");
    else if (!wcscmp(mode, L"gpu")) out(L"Mode: GPU - LaMa may use the GPU; OCR stays on the CPU because it stalls the LLM on a 4 GB card.\n");
    else out(L"Mode: auto - the GPU is used only when one is detected.\n");
    if (lan) {
        apply(LAN, 0);
        out(L"LAN mode: open http://<this PC's IP>:%d on another device. The login password is printed below.\n", p->port);
        _wsystem(L"ipconfig | findstr /c:\"IPv4\"");
    }
    out(L"\n");
    free_port(p->port, 1);

    PROCESS_INFORMATION pi = {0};
    SetConsoleCtrlHandler(on_console_event, TRUE);
    out(L"Starting FastAPI backend server\n");
    if (!start_server(p, 0, &pi, NULL)) {
        out(L"[!] The server could not be started (error %lu).\n", GetLastError());
        wait_for_key();
        return 3;
    }
    browser_t b = {p->port, pi.hProcess, p->url};
    HANDLE opener = NULL;
    if (browser) {
        out(L"The browser opens at %ls when the server is ready.\n", p->url);
        opener = CreateThread(NULL, 0, open_browser_when_ready, &b, 0, NULL);
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (opener) { WaitForSingleObject(opener, 6000); CloseHandle(opener); }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    out(L"\nThe server ended (exit code %lu).\n", code);
    wait_for_key();
    return (int)code;
}

/* ── app mode ── */
static int run_app(const paths_t *p, const setting_t *settings) {
    HANDLE once = CreateMutexW(NULL, TRUE, L"Local\\MangaTranslateApp");
    wchar_t target[PATH_MAX_W * 3];
    PROCESS_INFORMATION window = {0}, server = {0};
    HANDLE job = NULL;
    if (once && GetLastError() == ERROR_ALREADY_EXISTS) {
        /* already running (or still starting): never a second server. One more window on the
         * same server once it answers; the same profile hands the window over. */
        for (int i = 0; i < 30 && !answers(p->port); i++) Sleep(500);
        if (answers(p->port) && open_window(p, p->url, &window)) { CloseHandle(window.hThread); CloseHandle(window.hProcess); }
        CloseHandle(once);
        return 0;
    }
    apply(settings, 0);
    free_port(p->port, 0);
    if (!start_server(p, 1, &server, &job)) {
        message(MB_ICONERROR, L"服务器无法启动（错误 %lu）。\n\n请确认 .venv 已经建立（setup_env.ps1）。", GetLastError());
        return 3;
    }
    /* The window opens at once on a small local page that waits for the server; without that
     * page, wait here and open the UI itself. */
    DWORD size = PATH_MAX_W * 3;
    wchar_t file_url[PATH_MAX_W * 3];
    if (p->have_loading && UrlCreateFromPathW(p->loading, file_url, &size, 0) == S_OK) {
        _snwprintf(target, PATH_MAX_W * 3, L"%ls#%ls", file_url, p->url);
    } else {
        for (int i = 0; i < 240 && !answers(p->port); i++) {
            if (WaitForSingleObject(server.hProcess, 500) == WAIT_OBJECT_0) break;
        }
        wcsncpy(target, p->url, PATH_MAX_W * 3 - 1);
    }
    int code = 0, tracked = open_window(p, target, &window);
    DWORD opened_at = GetTickCount();
    int had_window = 0, missing = 0;
    while (tracked) {
        HANDLE both[2] = {server.hProcess, window.hProcess};
        DWORD r = WaitForMultipleObjects(2, both, FALSE, 1000);
        if (r == WAIT_OBJECT_0) break;                                   /* the server ended by itself */
        if (r == WAIT_OBJECT_0 + 1) {
            /* gone within seconds without ever showing a window: it handed over to another
             * browser process, so this window cannot be followed */
            if (!had_window && GetTickCount() - opened_at < 8000) tracked = 0;
            break;
        }
        if (visible_windows(window.dwProcessId) > 0) { had_window = 1; missing = 0; }
        else if (had_window && ++missing >= 3) break;                    /* the browser stays in the background */
    }
    if (WaitForSingleObject(server.hProcess, 0) == WAIT_OBJECT_0) {
        DWORD exit_code = 0;
        GetExitCodeProcess(server.hProcess, &exit_code);
        code = (int)exit_code;
        message(MB_ICONWARNING, L"服务器已经停止（退出代码 %lu）。\n\n输出记录：\n%ls", exit_code, p->log);
    } else {
        if (!tracked) {
            message(MB_ICONINFORMATION,
                    L"Manga Translate 正在运行：%ls\n\n无法得知窗口何时关闭。用完之后按「确定」结束服务器。", p->url);
        }
        if (job) TerminateJobObject(job, 0);
        TerminateProcess(server.hProcess, 0);
        WaitForSingleObject(server.hProcess, 5000);
    }
    if (job) CloseHandle(job);                                           /* ends whatever is left of the tree */
    stop_llama(p);
    if (window.hProcess) {
        /* its windows are gone but the browser process of this profile stayed in the background:
         * end it, or the next start would hand its window over to it and could not follow it */
        if (had_window && WaitForSingleObject(window.hProcess, 0) != WAIT_OBJECT_0 && visible_windows(window.dwProcessId) == 0)
            TerminateProcess(window.hProcess, 0);
        CloseHandle(window.hThread);
        CloseHandle(window.hProcess);
    }
    CloseHandle(server.hThread);
    CloseHandle(server.hProcess);
    if (once) { ReleaseMutex(once); CloseHandle(once); }
    return code;
}

/* ── shortcuts ── */
static void quote_ps(const wchar_t *in, wchar_t *out_text, size_t cap) {      /* ' -> '' inside a PowerShell '...' string */
    size_t o = 0;
    for (; *in && o + 2 < cap; in++) {
        if (*in == L'\'') out_text[o++] = L'\'';
        out_text[o++] = *in;
    }
    out_text[o] = 0;
}

static int make_shortcuts(const paths_t *p) {
    wchar_t exe[PATH_MAX_W], exe_q[PATH_MAX_W * 2], root_q[PATH_MAX_W * 2], command[PATH_MAX_W * 8];
    GetModuleFileNameW(NULL, exe, PATH_MAX_W - 1);
    quote_ps(exe, exe_q, PATH_MAX_W * 2);
    quote_ps(p->root, root_q, PATH_MAX_W * 2);
    _snwprintf(command, PATH_MAX_W * 8,
               L"powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"$w = New-Object -ComObject WScript.Shell; "
               L"foreach ($d in 'Desktop','Programs') { $s = $w.CreateShortcut((Join-Path ([Environment]::GetFolderPath($d)) 'Manga Translate.lnk')); "
               L"$s.TargetPath = '%ls'; $s.WorkingDirectory = '%ls'; $s.IconLocation = '%ls,0'; $s.Save() }\"",
               exe_q, root_q, exe_q);
    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    DWORD code = 1;
    if (CreateProcessW(NULL, command, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        WaitForSingleObject(pi.hProcess, 30000);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    if (code == 0) message(MB_ICONINFORMATION, L"已在桌面和开始菜单建立「Manga Translate」快捷方式。");
    else message(MB_ICONWARNING, L"快捷方式没有建立成功（代码 %lu）。", code);
    return (int)code;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR command_line, int show) {
    (void)instance; (void)previous; (void)command_line; (void)show;
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    const wchar_t *mode = L"auto";
    int lan = 0, browser = 1, check = 0, console = 0, shortcut = 0;
    for (int i = 1; argv && i < argc; i++) {
        if (!_wcsicmp(argv[i], L"--check")) check = 1;
        else if (!_wcsicmp(argv[i], L"lan")) lan = 1;
        else if (!_wcsicmp(argv[i], L"console")) console = 1;
        else if (!_wcsicmp(argv[i], L"shortcut")) shortcut = 1;
        else if (!_wcsicmp(argv[i], L"nobrowser")) browser = 0;
        else if (!_wcsicmp(argv[i], L"cpu")) mode = L"cpu";
        else if (!_wcsicmp(argv[i], L"gpu")) mode = L"gpu";
        else if (!_wcsicmp(argv[i], L"auto")) mode = L"auto";
    }
    paths_t p;
    memset(&p, 0, sizeof p);
    locate(&p);
    const setting_t *settings = !wcscmp(mode, L"cpu") ? MODE_CPU : !wcscmp(mode, L"gpu") ? MODE_GPU : MODE_AUTO;
    /* app mode needs a browser that has --app; LAN mode prints the password in the console */
    const wchar_t *why = NULL;
    int app = !console && !lan && browser;
    if (app && !p.have_browser) { app = 0; why = L"Microsoft Edge / Chrome not found: console mode, the UI opens in the default browser."; }

    if (check) {
        get_console(0);
        out(L"built_from=%hs\nroot=%ls\nmode=%ls\nlan=%d\nbrowser=%d\nport=%d\nui=%ls\n", SOURCE_SHA1, p.root, mode, lan, browser, p.port,
            app ? L"app" : L"console");
        out(L"python=%ls\npython_found=%d\napp_dir=%ls\nscript_found=%d\nurl=%ls\n",
            p.have_venv ? p.python : L"python", p.have_venv, p.app_dir, p.have_app, p.url);
        out(L"window_browser=%ls\nwindow_profile=%ls\nloading_page_found=%d\nserver_log=%ls\n", p.browser, p.profile, p.have_loading, p.log);
        apply(settings, 1);
        if (lan) apply(LAN, 1);
        return 0;
    }
    if (shortcut) return make_shortcuts(&p);
    if (!p.have_app) {
        message(MB_ICONERROR, L"找不到 %ls\n\n请把 MangaTranslate.exe 留在项目文件夹里（和 start_web_app.bat 同一层）。", p.script);
        return 2;
    }
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    int code = app ? run_app(&p, settings) : run_console(&p, mode, settings, lan, browser, why);
    WSACleanup();
    return code;
}
