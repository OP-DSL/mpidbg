#!/usr/bin/env bash
# Configure and start a one-node Slurm cluster (munge + slurmctld + slurmd) on a Debian/Ubuntu CI runner.
# Run as root after `apt-get install slurm-wlm munge`. No accounting, no cgroups: enough for srun/sbatch/squeue.
set -euxo pipefail

HOST="$(hostname -s)"
# Slurm is told the node has more CPUs than the runner really does (tests start up to 16 tasks; oversubscribing a
# couple of cores is fine), which needs `config_overrides` so the node is not drained for the mismatch.
CPUS=16
MEM="$(awk '/MemTotal/ {print int($2/1024*0.8)}' /proc/meminfo)"

mkdir -p /etc/slurm /var/spool/slurmd /var/spool/slurmctld /var/log/slurm
chown slurm: /var/spool/slurmd /var/spool/slurmctld /var/log/slurm 2>/dev/null || true

cat > /etc/slurm/slurm.conf <<CONF
ClusterName=ci
SlurmctldHost=${HOST}
MpiDefault=none
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
ReturnToService=2
SwitchType=switch/none
SlurmctldPidFile=/run/slurmctld.pid
SlurmdPidFile=/run/slurmd.pid
SlurmdSpoolDir=/var/spool/slurmd
StateSaveLocation=/var/spool/slurmctld
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
SchedulerType=sched/backfill
SlurmdParameters=config_overrides
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
AccountingStorageType=accounting_storage/none
JobCompType=jobcomp/none
NodeName=${HOST} CPUs=${CPUS} RealMemory=${MEM} State=UNKNOWN
PartitionName=cpu Nodes=${HOST} Default=YES MaxTime=INFINITE State=UP
CONF
# Debian/Ubuntu 24.04 packages run the daemons as the `slurm` user; a conf without SlurmUser means root and munge
# credentials then fail ("Unexpected uid (64030) != Slurm uid (0)", srun: "Header lengths are longer than data received").
if id slurm >/dev/null 2>&1; then echo "SlurmUser=slurm" >> /etc/slurm/slurm.conf; fi
chmod 644 /etc/slurm/slurm.conf

# munge needs a key and a running daemon before the Slurm daemons start
[ -f /etc/munge/munge.key ] || /usr/sbin/mungekey --create 2>/dev/null || dd if=/dev/urandom of=/etc/munge/munge.key bs=1 count=1024
chown munge: /etc/munge/munge.key && chmod 400 /etc/munge/munge.key
systemctl restart munge
systemctl restart slurmctld
systemctl restart slurmd

# wait until the node is idle
for _ in $(seq 1 30); do
  if sinfo -h -o '%t' | grep -qE 'idle|mix'; then break; fi
  scontrol update nodename="${HOST}" state=resume 2>/dev/null || true
  sleep 1
done
sinfo
srun -N1 -n1 hostname
