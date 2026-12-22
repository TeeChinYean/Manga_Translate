/* MangaTranslate.exe - starts the web app, like start_web_app.bat.
 *
 *   MangaTranslate.exe [auto|cpu|gpu] [lan] [nobrowser]
 *   MangaTranslate.exe --check [...]      print what would be started and exit (used by the tests)
 *
 * It lives in the project folder and uses what is already there: .venv\Scripts\python.exe and
 * pdf_translate\main.py. It is a launcher, not a bundle: models, llama\ and the Python
 * environment stay in the folder (about 10 GB, too much for one .exe).
 *
 * Same steps as the .bat: settings for the mode, free the port from an earlier instance, start
 * the server in this console. One difference: the browser opens when the server answers, not
 * before it has started.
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
#include <objbase.h>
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

typedef struct { const wchar_t *name, *value; } setting_t;      /* value NULL = remove the variable */

/* MODE-TABLE-BEGIN  (kept equal to start_web_app.bat by test/test_launcher.py) */
static const setting_t MODE_CPU[] = {
    {L"CPU_ONLY", L"1"}, {L"LAMA_BACKEND", L"onnx"}, {L"EXTRACT_DEVICE", L"cpu"}, {L"MANGA_OCR_GPU_WORKER", L"0"}, {NULL, NULL}};
static const setting_t MODE_GPU[] = {
    {L"CPU_ONLY", NULL}, {L"LAMA_BACKEND", L"auto"}, {L"EXTRACT_DEVICE", L"cpu"}, {L"MANGA_OCR_GPU_WORKER", L"1"}, {NULL, NULL}};
static const setting_t MODE_AUTO[] = {{NULL, NULL}};
static const setting_t LAN[] = {{L"HOST", L"0.0.0.0"}, {NULL, NULL}};
/* MODE-TABLE-END */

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

static int exists(const wchar_t *path) {
    DWORD a = GetFileAttributesW(path);
    return a != INVALID_FILE_ATTRIBUTES;
}

static void apply(const setting_t *s, int check) {
    for (; s->name; s++) {
        if (check) out(L"env %ls=%ls\n", s->name, s->value ? s->value : L"(removed)");
        else SetEnvironmentVariableW(s->name, s->value);
    }
}

static int port_number(void) {
    wchar_t buf[16];
    DWORD n = GetEnvironmentVariableW(L"PORT", buf, 16);
    int port = (n > 0 && n < 16) ? _wtoi(buf) : 0;
    return (port > 0 && port < 65536) ? port : 8000;
}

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
static void free_port(int port) {
    ULONG size = 0;
    if (GetExtendedTcpTable(NULL, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) != ERROR_INSUFFICIENT_BUFFER) return;
    MIB_TCPTABLE_OWNER_PID *table = (MIB_TCPTABLE_OWNER_PID *)malloc(size);
    if (!table) return;
    if (GetExtendedTcpTable(table, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_LISTENER, 0) == NO_ERROR) {
        for (DWORD i = 0; i < table->dwNumEntries; i++) {
            DWORD pid = table->table[i].dwOwningPid;
            if (ntohs((u_short)table->table[i].dwLocalPort) != port || pid == 0 || pid == GetCurrentProcessId()) continue;
            HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, pid);
            if (!h) { out(L"Port %d is used by PID %lu and it could not be ended.\n", port, pid); continue; }
            out(L"Releasing previously occupied Port %d PID %lu\n", port, pid);
            TerminateProcess(h, 1);
            WaitForSingleObject(h, 5000);
            CloseHandle(h);
        }
    }
    free(table);
}

typedef struct { int port; HANDLE child; wchar_t url[64]; } browser_t;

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

int wmain(int argc, wchar_t **argv) {
    const wchar_t *mode = L"auto";
    int lan = 0, browser = 1, check = 0;
    for (int i = 1; i < argc; i++) {
        if (!_wcsicmp(argv[i], L"--check")) check = 1;
        else if (!_wcsicmp(argv[i], L"lan")) lan = 1;
        else if (!_wcsicmp(argv[i], L"nobrowser")) browser = 0;
        else if (!_wcsicmp(argv[i], L"cpu")) mode = L"cpu";
        else if (!_wcsicmp(argv[i], L"gpu")) mode = L"gpu";
        else if (!_wcsicmp(argv[i], L"auto")) mode = L"auto";
        else out(L"Unknown option ignored: %ls\n", argv[i]);
    }
    SetConsoleOutputCP(CP_UTF8);

    wchar_t root[MAX_PATH * 2], python[MAX_PATH * 2], app_dir[MAX_PATH * 2], script[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(NULL, root, MAX_PATH * 2 - 1);
    root[n] = 0;
    wchar_t *slash = wcsrchr(root, L'\\');
    if (slash) *slash = 0;
    _snwprintf(python, MAX_PATH * 2, L"%ls\\.venv\\Scripts\\python.exe", root);
    _snwprintf(app_dir, MAX_PATH * 2, L"%ls\\pdf_translate", root);
    _snwprintf(script, MAX_PATH * 2, L"%ls\\main.py", app_dir);
    int have_venv = exists(python), have_app = exists(script);
    int port = port_number();
    const setting_t *settings = !wcscmp(mode, L"cpu") ? MODE_CPU : !wcscmp(mode, L"gpu") ? MODE_GPU : MODE_AUTO;

    if (check) {
        out(L"built_from=%hs\nroot=%ls\nmode=%ls\nlan=%d\nbrowser=%d\nport=%d\n", SOURCE_SHA1, root, mode, lan, browser, port);
        out(L"python=%ls\npython_found=%d\napp_dir=%ls\nscript_found=%d\nurl=http://127.0.0.1:%d\n",
            have_venv ? python : L"python", have_venv, app_dir, have_app, port);
        apply(settings, 1);
        if (lan) apply(LAN, 1);
        return 0;
    }

    SetConsoleTitleW(L"PDF Manga Translation System");
    out(L"========================================================\n");
    out(L"   PDF Manga Translation Service (Port %d)\n", port);
    out(L"========================================================\n\n");
    if (!have_app) {
        out(L"[!] %ls not found.\n    Keep MangaTranslate.exe in the project folder, next to start_web_app.bat.\n", script);
        wait_for_key();
        return 2;
    }
    if (!have_venv) out(L"[!] .venv not found - run setup_env.ps1 first. Using system python.\n");

    apply(settings, 0);
    if (!wcscmp(mode, L"cpu")) out(L"Mode: CPU only - no GPU is used; Qwen runs on the CPU, slow.\n");
    else if (!wcscmp(mode, L"gpu")) out(L"Mode: GPU - LaMa may use the GPU; OCR stays on the CPU because it stalls the LLM on a 4 GB card.\n");
    else out(L"Mode: auto - the GPU is used only when one is detected.\n");
    if (lan) {
        apply(LAN, 0);
        out(L"LAN mode: open http://<this PC's IP>:%d on another device. The login password is printed below.\n", port);
        _wsystem(L"ipconfig | findstr /c:\"IPv4\"");
    }
    out(L"\n");

    WSADATA wsa;
    int sockets = WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    free_port(port);

    wchar_t command[MAX_PATH * 3];
    _snwprintf(command, MAX_PATH * 3, L"\"%ls\" main.py", have_venv ? python : L"python");
    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};
    si.cb = sizeof si;
    SetConsoleCtrlHandler(on_console_event, TRUE);
    out(L"Starting FastAPI backend server\n");
    if (!CreateProcessW(NULL, command, NULL, NULL, TRUE, 0, NULL, app_dir, &si, &pi)) {
        out(L"[!] The server could not be started (error %lu): %ls\n", GetLastError(), command);
        wait_for_key();
        return 3;
    }
    browser_t b;
    b.port = port;
    b.child = pi.hProcess;
    _snwprintf(b.url, 64, L"http://127.0.0.1:%d", port);
    HANDLE opener = NULL;
    if (browser && sockets) {
        out(L"The browser opens at %ls when the server is ready.\n", b.url);
        opener = CreateThread(NULL, 0, open_browser_when_ready, &b, 0, NULL);
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (opener) { WaitForSingleObject(opener, 6000); CloseHandle(opener); }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (sockets) WSACleanup();
    out(L"\nThe server ended (exit code %lu).\n", code);
    wait_for_key();
    return (int)code;
}
