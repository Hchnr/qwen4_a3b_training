import os,signal,sys
# Undo the guard's launch mask before executing torchrun.
signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGTERM,signal.SIGINT})
os.execv(sys.executable,[sys.executable,'-m','torch.distributed.run',*sys.argv[1:]])
