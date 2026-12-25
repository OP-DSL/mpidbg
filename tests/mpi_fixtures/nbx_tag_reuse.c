/*
 * WI-062: a message of the next round matched in this one, because every round of a sparse exchange uses one tag.
 *
 * Two ranks run the nonblocking-consensus pattern for two rounds: post a synchronous send, receive whatever arrives
 * (MPI_Iprobe + MPI_Recv) until the send completes, enter an MPI_Ibarrier, keep receiving until it completes. Rank 0
 * keeps receiving but is slow to look at the first barrier request, so it does not notice that the barrier has finished; rank 1 sees it, starts round 2 and sends with the same tag,
 * and rank 0, still polling in round 1, receives that message as a round-1 message.
 *
 *   nbx_tag_reuse            the bug: one tag for all rounds
 *   nbx_tag_reuse --fixed    a tag per round: correct
 *   nbx_tag_reuse --split    legal split-phase code: rank 1 sends after the barrier finished, rank 0 receives before
 *                            it has noticed (one message, one epoch)
 */
#define _DEFAULT_SOURCE
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define TAG 77

static int exchange_round(int rank, int round, int fixed, int slow) {
    int peer = 1 - rank, tag = fixed ? TAG + round : TAG;
    int out = 100 * rank + round, wrong = 0;
    MPI_Request send, barrier = MPI_REQUEST_NULL;
    MPI_Issend(&out, 1, MPI_INT, peer, tag, MPI_COMM_WORLD, &send); /* SITE:send */
    int sent = 0, in_barrier = 0, done = 0;
    double entered = 0.0;
    while (!done) {
        int flag = 0;
        MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, tag, MPI_COMM_WORLD, &flag, &st);
        if (flag) {
            int in;
            MPI_Recv(&in, 1, MPI_INT, st.MPI_SOURCE, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE); /* SITE:recv */
            if (in % 100 != round) wrong = 1; /* a message of another round */
        }
        if (!in_barrier) {
            if (!sent) MPI_Test(&send, &sent, MPI_STATUS_IGNORE);
            if (sent) {
                MPI_Ibarrier(MPI_COMM_WORLD, &barrier);
                in_barrier = 1;
                entered = MPI_Wtime();
            }
        } else if (!slow || MPI_Wtime() - entered > 0.3) {
            /* the slow rank keeps receiving (and so keeps MPI progressing) but does not look at the barrier for a while */
            MPI_Test(&barrier, &done, MPI_STATUS_IGNORE);
        }
        usleep(1000);
    }
    return wrong;
}

int main(int argc, char **argv) {
    int fixed = 0, split = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fixed") == 0) fixed = 1;
        if (strcmp(argv[i], "--split") == 0) split = 1;
    }
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        if (rank == 0) fprintf(stderr, "needs exactly 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    int wrong = 0;
    if (split) {
        /* rank 1 finishes the barrier and then sends; rank 0 receives before it has waited for the barrier */
        MPI_Request barrier;
        int v = 42;
        MPI_Ibarrier(MPI_COMM_WORLD, &barrier);
        if (rank == 1) {
            MPI_Wait(&barrier, MPI_STATUS_IGNORE);
            MPI_Send(&v, 1, MPI_INT, 0, TAG, MPI_COMM_WORLD);
        } else {
            MPI_Recv(&v, 1, MPI_INT, 1, TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Wait(&barrier, MPI_STATUS_IGNORE);
        }
    } else {
        for (int round = 1; round <= 2; round++) wrong |= exchange_round(rank, round, fixed, rank == 0 && round == 1);
    }
    int any = 0;
    MPI_Allreduce(&wrong, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0) printf(any ? "MISMATCH: a message of another round was received\n" : "OK\n");
    MPI_Finalize();
    return any ? 1 : 0;
}
