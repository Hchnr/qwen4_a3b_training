/* Standalone, CPU-only signal provenance probe. Not a production tracer.
 * It traces only its own child, forwards the original signal, and fails closed.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

static pid_t wait_nointr(pid_t pid, int *status) {
    pid_t got;
    do { got = waitpid(pid, status, 0); } while (got == -1 && errno == EINTR);
    return got;
}

static void kill_reap(pid_t pid) {
    int status;
    if (pid <= 0) return;
    if (kill(pid, SIGKILL) == -1 && errno != ESRCH) perror("kill child");
    if (wait_nointr(pid, &status) == -1 && errno != ECHILD) perror("reap child");
}

int main(int argc, char **argv) {
    int signo = SIGTERM;
    bool sender_is_parent = false, bad_expectation = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--sigint")) signo = SIGINT;
        else if (!strcmp(argv[i], "--parent-sender")) sender_is_parent = true;
        else if (!strcmp(argv[i], "--inject-bad-expectation")) bad_expectation = true;
        else { fprintf(stderr, "invalid argument\n"); return 2; }
    }
    pid_t tracee = fork();
    if (tracee < 0) { perror("fork tracee"); return 2; }
    if (tracee == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) == -1) _exit(77);
        if (raise(SIGSTOP) != 0) _exit(78);
        for (;;) pause();
    }
    int status = 0;
    if (wait_nointr(tracee, &status) != tracee) { perror("wait start"); kill_reap(tracee); return 2; }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 77) {
        fprintf(stderr, "PTRACE_TRACEME unavailable; no signal evidence collected\n");
        return 77;
    }
    if (!WIFSTOPPED(status) || WSTOPSIG(status) != SIGSTOP) {
        fprintf(stderr, "unexpected tracee start\n"); kill_reap(tracee); return 2;
    }
    if (ptrace(PTRACE_CONT, tracee, NULL, NULL) == -1) {
        perror("continue tracee"); kill_reap(tracee); return 2;
    }
    pid_t sender = getpid();
    if (sender_is_parent) {
        if (kill(tracee, signo) == -1) { perror("send"); kill_reap(tracee); return 2; }
    } else {
        sender = fork();
        if (sender < 0) { perror("fork sender"); kill_reap(tracee); return 2; }
        if (sender == 0) _exit(kill(tracee, signo) == 0 ? 0 : 79);
    }
    if (wait_nointr(tracee, &status) != tracee || !WIFSTOPPED(status) || WSTOPSIG(status) != signo) {
        fprintf(stderr, "signal delivery stop missing\n"); kill_reap(tracee);
        if (!sender_is_parent) (void)wait_nointr(sender, &status);
        return 2;
    }
    siginfo_t info;
    memset(&info, 0, sizeof(info));
    if (ptrace(PTRACE_GETSIGINFO, tracee, NULL, &info) == -1) {
        perror("get signal info"); kill_reap(tracee);
        if (!sender_is_parent) (void)wait_nointr(sender, &status);
        return 2;
    }
    pid_t expected = bad_expectation ? sender + 1 : sender;
    bool matched = info.si_signo == signo && info.si_pid == expected && info.si_uid == getuid();
    /* Pass the same signal to the tracee even when provenance validation fails. */
    if (ptrace(PTRACE_CONT, tracee, NULL, (void *)(long)signo) == -1) {
        perror("forward signal"); kill_reap(tracee);
        if (!sender_is_parent) (void)wait_nointr(sender, &status);
        return 2;
    }
    bool forwarded = wait_nointr(tracee, &status) == tracee && WIFSIGNALED(status) && WTERMSIG(status) == signo;
    int sender_status = 0;
    bool sender_ok = sender_is_parent || (wait_nointr(sender, &sender_status) == sender && WIFEXITED(sender_status) && WEXITSTATUS(sender_status) == 0);
    printf("{\"status\":\"%s\",\"signo\":%d,\"si_code\":%d,\"sender_pid\":%ld,\"expected_pid\":%ld,\"sender_uid\":%lu,\"matched\":%s,\"forwarded\":%s}\n",
           matched && forwarded && sender_ok ? "PASS" : "FAIL", info.si_signo, info.si_code,
           (long)info.si_pid, (long)expected, (unsigned long)info.si_uid,
           matched ? "true" : "false", forwarded ? "true" : "false");
    return matched && forwarded && sender_ok ? 0 : 1;
}
