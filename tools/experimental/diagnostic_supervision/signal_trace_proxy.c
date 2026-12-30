/* Optional Linux torchrun-only diagnostic tracer. No syscall/rank tracing. */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int event_fd = -1;
static pid_t target = -1;

static bool emit(const char *fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    int len = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (len < 0 || (size_t)len >= sizeof(line)) return false;
    size_t done = 0;
    while (done < (size_t)len) {
        ssize_t n = write(event_fd, line + done, (size_t)len - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return fsync(event_fd) == 0;
}
static long long clock_ns(clockid_t clock_id) {
    struct timespec ts;
    if (clock_gettime(clock_id, &ts) != 0) return -1;
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static pid_t wait_nointr(pid_t pid, int *status) {
    pid_t result;
    do { result = waitpid(pid, status, 0); } while (result == -1 && errno == EINTR);
    return result;
}
static void kill_reap(void) {
    if (target <= 0) return;
    if (kill(target, SIGKILL) == -1 && errno != ESRCH) perror("kill tracee");
    int status;
    while (wait_nointr(target, &status) == target && WIFSTOPPED(status)) {
        if (ptrace(PTRACE_CONT, target, NULL, (void *)(long)SIGKILL) == -1 && errno != ESRCH) break;
    }
}
static int parse_fd(const char *text) {
    char *end = NULL;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || !end || *end || value < 3 || value > 1048576) return -1;
    return (int)value;
}
int main(int argc, char **argv) {
    if (argc < 5 || strcmp(argv[3], "--")) {
        fprintf(stderr, "usage: signal_trace_proxy CONTROL_FD EVENTS_FD -- COMMAND [ARGS...]\n");
        return 125;
    }
    int control_fd = parse_fd(argv[1]);
    event_fd = parse_fd(argv[2]);
    if (control_fd < 0 || event_fd < 0 || control_fd == event_fd) return 125;
    const char *guard_text = getenv("QWEN_FLASH_SIGNAL_GUARD_PID");
    if (!guard_text || !*guard_text) return 125;
    char *guard_end = NULL;
    errno = 0;
    long guard_pid = strtol(guard_text, &guard_end, 10);
    if (errno || !guard_end || *guard_end || guard_pid <= 1 || guard_pid > INT_MAX || getppid() != guard_pid) return 125;
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != guard_pid) return 125;
    /* The guard blocks TERM/INT during Popen. The proxy must not inherit that mask. */
    sigset_t unblocked;
    sigemptyset(&unblocked);
    sigaddset(&unblocked, SIGTERM);
    sigaddset(&unblocked, SIGINT);
    if (sigprocmask(SIG_UNBLOCK, &unblocked, NULL) != 0 || signal(SIGCHLD, SIG_DFL) == SIG_ERR) return 125;
    target = fork();
    if (target < 0) { perror("fork tracee"); return 125; }
    if (target == 0) {
        pid_t parent = getppid();
        close(control_fd);
        close(event_fd);
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) _exit(126);
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) == -1) _exit(126);
        if (raise(SIGSTOP) != 0) _exit(126);
        execvp(argv[4], &argv[4]);
        _exit(127);
    }
    int status = 0;
    pid_t initial = wait_nointr(target, &status);
    if (initial != target || !WIFSTOPPED(status) || WSTOPSIG(status) != SIGSTOP) {
        /* A reaped child PID must never be signalled after it can be reused. */
        if ((initial == target && (WIFEXITED(status) || WIFSIGNALED(status))) || (initial == -1 && errno == ECHILD)) target = -1;
        fprintf(stderr, "tracee failed before identity handshake\n"); kill_reap(); return 125;
    }
    if (ptrace(PTRACE_SETOPTIONS, target, NULL, (void *)(long)(PTRACE_O_EXITKILL | PTRACE_O_TRACEEXEC)) == -1) {
        perror("ptrace options"); kill_reap(); return 125;
    }
    long long mono = clock_ns(CLOCK_MONOTONIC), wall = clock_ns(CLOCK_REALTIME);
    if (mono < 0 || wall < 0 || !emit("{\"type\":\"start\",\"proxy_pid\":%ld,\"target_pid\":%ld,\"mono_ns\":%lld,\"wall_ns\":%lld}\n",
              (long)getpid(), (long)target, mono, wall)) {
        fprintf(stderr, "signal event log failed\n"); kill_reap(); return 125;
    }
    char hello[64];
    int n = snprintf(hello, sizeof(hello), "PID %ld\n", (long)target);
    if (n <= 0 || (size_t)n >= sizeof(hello) || write(control_fd, hello, (size_t)n) != n) {
        fprintf(stderr, "identity handshake failed\n"); kill_reap(); return 125;
    }
    char ack[3];
    size_t used = 0;
    while (used < sizeof(ack)) {
        ssize_t got = read(control_fd, ack + used, sizeof(ack) - used);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { fprintf(stderr, "identity acknowledgement missing\n"); kill_reap(); return 125; }
        used += (size_t)got;
    }
    close(control_fd);
    if (memcmp(ack, "GO\n", 3)) { fprintf(stderr, "identity rejected\n"); kill_reap(); return 125; }
    if (ptrace(PTRACE_CONT, target, NULL, NULL) == -1) { perror("start tracee"); kill_reap(); return 125; }
    for (;;) {
        if (wait_nointr(target, &status) != target) {
            if (errno == ECHILD) target = -1;
            perror("wait tracee"); kill_reap(); return 125;
        }
        if (WIFEXITED(status) || WIFSIGNALED(status)) {
            int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            mono = clock_ns(CLOCK_MONOTONIC); wall = clock_ns(CLOCK_REALTIME);
            if (mono < 0 || wall < 0 || !emit("{\"type\":\"exit\",\"target_pid\":%ld,\"exit_code\":%d,\"signaled\":%s,\"mono_ns\":%lld,\"wall_ns\":%lld}\n",
                      (long)target, exit_code, WIFSIGNALED(status) ? "true" : "false", mono, wall)) return 125;
            return exit_code;
        }
        if (!WIFSTOPPED(status)) { fprintf(stderr, "unexpected tracee wait state\n"); kill_reap(); return 125; }
        unsigned event = (unsigned)status >> 16;
        if (event == PTRACE_EVENT_EXEC) {
            if (ptrace(PTRACE_CONT, target, NULL, NULL) == -1) { perror("continue exec"); kill_reap(); return 125; }
            continue;
        }
        if (event) { fprintf(stderr, "unexpected ptrace event\n"); kill_reap(); return 125; }
        siginfo_t info;
        memset(&info, 0, sizeof(info));
        if (ptrace(PTRACE_GETSIGINFO, target, NULL, &info) == -1) {
            perror("signal info or unsupported group stop"); kill_reap(); return 125;
        }
        int signo = WSTOPSIG(status);
        if (info.si_signo != signo) { fprintf(stderr, "signal identity mismatch\n"); kill_reap(); return 125; }
        bool sender_known = (info.si_code == SI_USER || info.si_code == SI_QUEUE || info.si_code == SI_TKILL) && info.si_pid > 0;
        mono = clock_ns(CLOCK_MONOTONIC); wall = clock_ns(CLOCK_REALTIME);
        if (mono < 0 || wall < 0 || !emit("{\"type\":\"signal\",\"target_pid\":%ld,\"signal\":%d,\"si_code\":%d,\"sender_known\":%s,\"sender_pid\":%ld,\"sender_uid\":%lu,\"mono_ns\":%lld,\"wall_ns\":%lld}\n",
                  (long)target, signo, info.si_code, sender_known ? "true" : "false",
                  sender_known ? (long)info.si_pid : 0L, sender_known ? (unsigned long)info.si_uid : 0UL, mono, wall)) {
            fprintf(stderr, "signal event log failed\n"); kill_reap(); return 125;
        }
        if (ptrace(PTRACE_CONT, target, NULL, (void *)(long)signo) == -1) {
            perror("forward signal"); kill_reap(); return 125;
        }
    }
}
