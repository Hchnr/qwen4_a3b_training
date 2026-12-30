/* Optional Linux torchrun-only diagnostic tracer. No syscall/rank tracing. */
#define _GNU_SOURCE
#include <errno.h>
#include <dlfcn.h>
#include <fcntl.h>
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
    char line[4096];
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
/* A /proc snapshot is best-effort, never proof that a reused numeric PID is the sender. */
struct sender_stat { char state; long ppid, pgrp; unsigned long long starttime; };
struct sender_snapshot {
    const char *status, *ns_status;
    char comm[64], pid_ns[64], tracer_pid_ns[64];
    struct sender_stat stat;
    bool ns_match;
};
static const char *proc_error(int error) {
    if (error == ENOENT || error == ESRCH) return "gone";
    if (error == EACCES || error == EPERM) return "permission";
    return "unknown";
}
static int read_proc_file(const char *path, char *buf, size_t size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    ssize_t n;
    do { n = read(fd, buf, size - 1); } while (n < 0 && errno == EINTR);
    int saved = errno;
    close(fd);
    if (n <= 0 || (size_t)n >= size - 1) { errno = n < 0 ? saved : EIO; return -1; }
    buf[n] = 0;
    return 0;
}
static bool parse_sender_stat(char *buf, struct sender_stat *out) {
    char *end = strrchr(buf, ')');
    if (!end || end[1] != ' ') return false;
    char *save = NULL, *field = strtok_r(end + 2, " ", &save), *tail = NULL;
    for (int i = 0; i <= 19; i++) {
        if (!field) return false;
        errno = 0;
        if (i == 0) { if (strlen(field) != 1) return false; out->state = field[0]; }
        if (i == 1 || i == 2) {
            long v = strtol(field, &tail, 10);
            if (errno || *tail || v < 0) return false;
            if (i == 1) out->ppid = v; else out->pgrp = v;
        }
        if (i == 19) {
            out->starttime = strtoull(field, &tail, 10);
            if (errno || *tail || !out->starttime) return false;
        }
        field = strtok_r(NULL, " ", &save);
    }
    return true;
}
static bool same_sender_stat(const struct sender_stat *a, const struct sender_stat *b) {
    return a->ppid == b->ppid && a->pgrp == b->pgrp && a->starttime == b->starttime;
}
static int proc_link(const char *path, char *out, size_t size) {
    ssize_t n = readlink(path, out, size - 1);
    if (n < 0) return -1;
    if ((size_t)n >= size - 1) { errno = EIO; return -1; }
    out[n] = 0;
    return 0;
}
/* Test builds may inject a change between the two observations. */
#ifdef SIGNAL_TRACE_TESTING
extern void signal_trace_test_after_first_stat(pid_t);
#endif
static struct sender_snapshot sender_snapshot(const char *procroot, pid_t sender) {
    struct sender_snapshot out = {.status="unknown", .ns_status="unknown"};
    char path[PATH_MAX], buf[4096]; struct sender_stat first = {0}, second = {0};
    if (sender <= 0) { out.status="not_visible"; return out; }
    if (snprintf(path, sizeof(path), "%s/%ld/stat", procroot, (long)sender) >= (int)sizeof(path)) return out;
    if (read_proc_file(path, buf, sizeof(buf)) < 0) { out.status=proc_error(errno); return out; }
    if (!parse_sender_stat(buf, &first)) return out;
#ifdef SIGNAL_TRACE_TESTING
    signal_trace_test_after_first_stat(sender);
#endif
    if (snprintf(path, sizeof(path), "%s/%ld/comm", procroot, (long)sender) >= (int)sizeof(path)) return out;
    if (read_proc_file(path, out.comm, sizeof(out.comm)) < 0) { out.status=proc_error(errno); return out; }
    out.comm[strcspn(out.comm, "\n")] = 0;
    if (snprintf(path, sizeof(path), "%s/%ld/ns/pid", procroot, (long)sender) >= (int)sizeof(path)) return out;
    if (proc_link(path, out.pid_ns, sizeof(out.pid_ns)) < 0) out.ns_status=proc_error(errno);
    else if (snprintf(path, sizeof(path), "%s/self/ns/pid", procroot) >= (int)sizeof(path)) return out;
    else if (proc_link(path, out.tracer_pid_ns, sizeof(out.tracer_pid_ns)) < 0) out.ns_status=proc_error(errno);
    else { out.ns_status="ok"; out.ns_match=!strcmp(out.pid_ns,out.tracer_pid_ns); }
    if (snprintf(path, sizeof(path), "%s/%ld/stat", procroot, (long)sender) >= (int)sizeof(path)) return out;
    if (read_proc_file(path, buf, sizeof(buf)) < 0) { out.status=proc_error(errno); return out; }
    if (!parse_sender_stat(buf, &second)) return out;
    if (!same_sender_stat(&first, &second)) { out.status="changed"; return out; }
    out.stat=second; out.status="ok";
    return out;
}
/* Read only the indicated process' raw cmdline and never emit its contents. */
static const char *cmdline_sha256(const char *procroot, pid_t pid, char digest[65]) {
    const size_t limit = 8U * 1024U * 1024U;
    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/%ld/cmdline", procroot, (long)pid) >= (int)sizeof(path)) return "unknown";
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return proc_error(errno);
    unsigned char *data = malloc(limit + 1U);
    if (!data) { close(fd); return "unknown"; }
    size_t used=0; const char *status="unknown";
    for (;;) {
        ssize_t n=read(fd,data+used,limit+1U-used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { status=proc_error(errno); break; }
        if (n == 0) {
            if (!used) { status="empty"; break; }
            void *lib=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
            if (!lib) { status="unavailable"; break; }
            unsigned char *(*sha256_fn)(const unsigned char *,size_t,unsigned char *) = NULL;
            *(void **)(&sha256_fn)=dlsym(lib,"SHA256");
            unsigned char hash[32];
            if (!sha256_fn || !sha256_fn(data,used,hash)) status="unavailable";
            else {
                for (size_t i=0;i<sizeof(hash);i++) snprintf(digest+2*i,3,"%02x",hash[i]);
                status="ok";
            }
            explicit_bzero(hash,sizeof(hash)); dlclose(lib);
            break;
        }
        used+=(size_t)n;
        if (used>limit) { status="too_large"; break; }
    }
    close(fd); explicit_bzero(data,limit+1U); free(data);
    return status;
}
struct term_context {
    struct sender_snapshot parent, grandparent;
    long parent_pid, grandparent_pid;
    const char *cmdline_status;
    char cmdline_digest[65];
};
static void clear_unavailable_snapshot(struct sender_snapshot *s) {
    if (strcmp(s->status,"ok")) {
        s->comm[0]=0; s->pid_ns[0]=0; s->tracer_pid_ns[0]=0;
        s->ns_status="not_available"; s->ns_match=false;
        s->stat=(struct sender_stat){0};
    }
}
static struct term_context capture_term_context(const char *procroot, pid_t sender,
                                                 struct sender_snapshot *snapshot) {
    struct term_context out = {.parent={.status="not_visible",.ns_status="not_available"},
        .grandparent={.status="not_visible",.ns_status="not_available"},.cmdline_status="not_visible"};
    if (strcmp(snapshot->status,"ok")) return out;
    out.cmdline_status=cmdline_sha256(procroot,sender,out.cmdline_digest);
    out.parent_pid=snapshot->stat.ppid;
    if (out.parent_pid>0) {
        out.parent=sender_snapshot(procroot,(pid_t)out.parent_pid);
        if (!strcmp(out.parent.status,"ok")) {
            out.grandparent_pid=out.parent.stat.ppid;
            if (out.grandparent_pid>0) out.grandparent=sender_snapshot(procroot,(pid_t)out.grandparent_pid);
            struct sender_snapshot again=sender_snapshot(procroot,(pid_t)out.parent_pid);
            if (strcmp(again.status,"ok") || !same_sender_stat(&out.parent.stat,&again.stat)) {
                out.parent.status=strcmp(again.status,"ok") ? again.status : "changed";
                out.grandparent=(struct sender_snapshot){.status="unverified",.ns_status="not_available"};
                out.grandparent_pid=0;
            }
        } else {
            out.grandparent=(struct sender_snapshot){.status="unverified",.ns_status="not_available"};
        }
    }
    struct sender_snapshot again=sender_snapshot(procroot,sender);
    if (strcmp(again.status,"ok") || !same_sender_stat(&snapshot->stat,&again.stat)) {
        snapshot->status=strcmp(again.status,"ok") ? again.status : "changed";
        out.cmdline_status="unverified"; out.cmdline_digest[0]=0;
        out.parent=(struct sender_snapshot){.status="unverified",.ns_status="not_available"};
        out.grandparent=(struct sender_snapshot){.status="unverified",.ns_status="not_available"};
        out.parent_pid=0; out.grandparent_pid=0;
    }
    clear_unavailable_snapshot(&out.parent); clear_unavailable_snapshot(&out.grandparent);
    return out;
}
static bool json_string(const char *in, char *out, size_t size) {
    size_t j=0;
    for (const unsigned char *p=(const unsigned char *)in; *p; p++) {
        if (*p == '"' || *p == '\\') {
            if (j+2 >= size) return false;
            out[j++]='\\'; out[j++]=(char)*p;
        } else if (*p < 0x20 || *p >= 0x7f) {
            if (j+6 >= size) return false;
            int n=snprintf(out+j,size-j,"\\u%04x",(unsigned)*p);
            if (n != 6) return false;
            j+=6;
        } else { if (j+1 >= size) return false; out[j++]=(char)*p; }
    }
    out[j]=0; return true;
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
    sigaddset(&unblocked, SIGHUP);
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
        /* Deliver first: a slow /proc read or fsync must not hold the tracee in signal-stop. */
        if (ptrace(PTRACE_CONT, target, NULL, (void *)(long)signo) == -1) {
            perror("forward signal"); kill_reap(); return 125;
        }
        struct sender_snapshot snapshot = {.status="not_requested", .ns_status="not_requested"};
        struct term_context context = {.parent={.status="not_requested",.ns_status="not_available"},
            .grandparent={.status="not_requested",.ns_status="not_available"},.cmdline_status="not_requested"};
        if (signo == SIGTERM) {
            snapshot = sender_snapshot("/proc", sender_known ? info.si_pid : 0);
            context = capture_term_context("/proc", sender_known ? info.si_pid : 0, &snapshot);
        }
        clear_unavailable_snapshot(&snapshot);
        char comm[384], sender_ns[384], tracer_ns[384], sender_state[8];
        char parent_comm[384], parent_ns[384], grandparent_comm[384], grandparent_ns[384];
        char sender_state_raw[2] = {snapshot.stat.state, 0};
        bool escaped = json_string(sender_state_raw, sender_state, sizeof(sender_state)) &&
                       json_string(snapshot.comm, comm, sizeof(comm)) &&
                       json_string(snapshot.pid_ns, sender_ns, sizeof(sender_ns)) &&
                       json_string(snapshot.tracer_pid_ns, tracer_ns, sizeof(tracer_ns)) &&
                       json_string(context.parent.comm, parent_comm, sizeof(parent_comm)) &&
                       json_string(context.parent.pid_ns, parent_ns, sizeof(parent_ns)) &&
                       json_string(context.grandparent.comm, grandparent_comm, sizeof(grandparent_comm)) &&
                       json_string(context.grandparent.pid_ns, grandparent_ns, sizeof(grandparent_ns));
        if (mono < 0 || wall < 0 || !escaped || !emit("{\"type\":\"signal\",\"target_pid\":%ld,\"signal\":%d,\"si_code\":%d,\"sender_known\":%s,\"sender_pid\":%ld,\"sender_uid\":%lu,\"mono_ns\":%lld,\"wall_ns\":%lld,\"sender_proc_status\":\"%s\",\"sender_proc_identity_proven\":false,\"sender_comm\":\"%s\",\"sender_state\":\"%s\",\"sender_ppid\":%ld,\"sender_pgid\":%ld,\"sender_starttime_ticks\":%llu,\"sender_pid_ns_status\":\"%s\",\"sender_pid_ns\":\"%s\",\"tracer_pid_ns\":\"%s\",\"sender_ns_matches_tracer\":%s,\"sender_cmdline_sha256_status\":\"%s\",\"sender_cmdline_sha256\":\"%s\",\"sender_parent\":{\"pid\":%ld,\"proc_status\":\"%s\",\"comm\":\"%s\",\"starttime_ticks\":%llu,\"pid_ns_status\":\"%s\",\"pid_ns\":\"%s\"},\"sender_grandparent\":{\"pid\":%ld,\"proc_status\":\"%s\",\"comm\":\"%s\",\"starttime_ticks\":%llu,\"pid_ns_status\":\"%s\",\"pid_ns\":\"%s\"}}\n",
                  (long)target, signo, info.si_code, sender_known ? "true" : "false",
                  sender_known ? (long)info.si_pid : 0L, sender_known ? (unsigned long)info.si_uid : 0UL, mono, wall,
                  snapshot.status, comm, sender_state, snapshot.stat.ppid, snapshot.stat.pgrp,
                  snapshot.stat.starttime, snapshot.ns_status, sender_ns, tracer_ns, snapshot.ns_match ? "true" : "false",
                  context.cmdline_status, context.cmdline_digest,
                  context.parent_pid, context.parent.status, parent_comm, context.parent.stat.starttime,
                  context.parent.ns_status, parent_ns, context.grandparent_pid, context.grandparent.status,
                  grandparent_comm, context.grandparent.stat.starttime, context.grandparent.ns_status, grandparent_ns)) {
            fprintf(stderr, "signal event log failed\n"); kill_reap(); return 125;
        }
    }
}
