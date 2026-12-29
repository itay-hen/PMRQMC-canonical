#!/bin/sh
# Single-host Open MPI 5 launcher. Build the executable with the matching
# mpicxx. Usage: ./run_local_mpi.sh -n 2 ./mbarpt_mpi.bin
# Keep rank traffic off external interfaces across network changes. In
# particular, FI_TCP_IFACE does not control MPICH's OFI sockets provider.
# Multi-host jobs should continue using the cluster's native launcher.
set -eu
if [ "$#" -lt 3 ] || [ "$1" != "-n" ]; then
    echo "Usage: $0 -n ranks program [args...]" >&2
    exit 2
fi
ranks=$2
case $ranks in
    ''|0*|*[!0-9]*) echo "Expected a positive rank count" >&2; exit 2 ;;
esac
shift 2
launcher=${OPENMPI_EXEC:-mpiexec}
case $("$launcher" --version 2>&1) in
    *"Open MPI) 5."*|*"Open MPI 5."*) ;;
    *) echo "Use Open MPI 5 mpiexec and compile with its mpicxx" >&2; exit 2 ;;
esac
export PMR_LOCAL_OPENMPI=1
exec "$launcher" --host "localhost:$ranks" --mca pml ob1 --mca btl self,sm -n "$ranks" "$@"
