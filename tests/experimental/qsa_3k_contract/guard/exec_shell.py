"""Undo parent's launch mask before exec of the diagnostic shell."""
import os,signal,sys
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT,signal.SIGHUP})
os.execvp(sys.argv[1],sys.argv[1:])
